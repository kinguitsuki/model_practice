"""RAGパイプラインのユニットテスト。

LLM・外部APIに依存しないため、APIキーなしで実行できる。
実行方法: python -m pytest tests/test_rag.py -v
"""
import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

# プロジェクトルートをパスに追加
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent


# ── Chunker テスト ─────────────────────────────────────────────────────────

class TestRecursiveTextChunker:
    from rag.chunker import RecursiveTextChunker

    def test_short_text_not_split(self):
        from rag.chunker import RecursiveTextChunker
        from rag.document_loader import Document

        chunker = RecursiveTextChunker(chunk_size=512, chunk_overlap=64)
        doc = Document(content="短いテキスト", metadata={"source": "test"})
        chunks = chunker.split([doc])

        assert len(chunks) == 1
        assert chunks[0].content == "短いテキスト"

    def test_long_text_split(self):
        from rag.chunker import RecursiveTextChunker
        from rag.document_loader import Document

        chunker = RecursiveTextChunker(chunk_size=100, chunk_overlap=10)
        long_text = "あ" * 300  # 300文字
        doc = Document(content=long_text, metadata={"source": "test"})
        chunks = chunker.split([doc])

        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.content) <= 100

    def test_paragraph_split_preference(self):
        """段落区切り (\n\n) を優先して分割することを確認。"""
        from rag.chunker import RecursiveTextChunker
        from rag.document_loader import Document

        text = "段落1の内容です。\n\n段落2の内容です。\n\n段落3の内容です。"
        chunker = RecursiveTextChunker(chunk_size=15, chunk_overlap=5)
        doc = Document(content=text, metadata={"source": "test"})
        chunks = chunker.split([doc])

        # 各段落が分離されているはず
        assert len(chunks) >= 2

    def test_chunk_id_increments(self):
        from rag.chunker import RecursiveTextChunker
        from rag.document_loader import Document

        chunker = RecursiveTextChunker(chunk_size=50, chunk_overlap=5)
        docs = [
            Document(content="A" * 100, metadata={"source": "a.txt"}),
            Document(content="B" * 100, metadata={"source": "b.txt"}),
        ]
        chunks = chunker.split(docs)
        ids = [c.chunk_id for c in chunks]
        assert ids == list(range(len(chunks)))


class TestChunkerLimits:
    def _split(self, text, size, overlap):
        from rag.chunker import RecursiveTextChunker
        from rag.document_loader import Document

        chunks = RecursiveTextChunker(size, overlap).split([Document(content=text)])
        return [c.content for c in chunks]

    @pytest.mark.parametrize("size, overlap", [(100, 0), (100, 10), (100, 99), (512, 64)])
    @pytest.mark.parametrize("text", [
        "短い段落。\n\n" + "あ" * 5000,
        "あ" * 5000 + "\n\n短い段落。",
        "。".join(f"文{i}" + "あ" * 90 for i in range(30)),
        "見出し\n" + "a" * 700 + " " + "b" * 700 + "\n\n終わり",
    ])
    def test_never_exceeds_chunk_size(self, text, size, overlap):
        chunks = self._split(text, size, overlap)
        assert max(map(len, chunks)) <= size
        for ch in set(text) - set("\n。 "):  # 文字が失われていない
            assert sum(c.count(ch) for c in chunks) >= text.count(ch)

    def test_zero_overlap_does_not_duplicate(self):
        text = "。".join(f"文{i:02d}" + "あ" * 20 for i in range(30))
        chunks = self._split(text, 100, 0)
        assert sum(c.count("あ") for c in chunks) == text.count("あ")

    def test_overlap_is_carried_over(self):
        text = "\n".join(f"{i:04d}" for i in range(200))
        chunks = self._split(text, 50, 10)
        for prev, cur in zip(chunks, chunks[1:]):
            assert cur.split("\n")[0] in prev

    def test_no_chunk_is_only_overlap(self):
        chunks = self._split("あ" * 185, 100, 10)
        assert [len(c) for c in chunks] == [100, 95]

    @pytest.mark.parametrize("size, overlap", [(100, 100), (100, 150), (100, -1), (0, 0)])
    def test_invalid_overlap_is_rejected(self, size, overlap):
        from config.settings import Settings
        from rag.chunker import RecursiveTextChunker

        with pytest.raises(ValueError):
            RecursiveTextChunker(size, overlap)
        with pytest.raises(ValueError):
            Settings(chunk_size=size, chunk_overlap=overlap)


# ── DocumentLoader テスト ──────────────────────────────────────────────────

class TestDocumentLoader:
    def test_load_text_file(self, tmp_path):
        from rag.document_loader import DocumentLoader

        f = tmp_path / "test.txt"
        f.write_text("テストコンテンツ", encoding="utf-8")

        loader = DocumentLoader()
        docs = loader.load(str(f))

        assert len(docs) == 1
        assert docs[0].content == "テストコンテンツ"
        assert docs[0].metadata["type"] == "text"

    def test_load_md_file(self, tmp_path):
        from rag.document_loader import DocumentLoader

        f = tmp_path / "test.md"
        f.write_text("# タイトル\n\n内容", encoding="utf-8")

        loader = DocumentLoader()
        docs = loader.load(str(f))

        assert len(docs) == 1
        assert "タイトル" in docs[0].content

    def test_load_directory(self, tmp_path):
        from rag.document_loader import DocumentLoader

        (tmp_path / "a.txt").write_text("ファイルA", encoding="utf-8")
        (tmp_path / "b.md").write_text("ファイルB", encoding="utf-8")
        (tmp_path / "c.jpg").write_text("無視される", encoding="utf-8")

        loader = DocumentLoader()
        docs = loader.load(str(tmp_path))

        assert len(docs) == 2  # .jpg は除外される

    def test_unsupported_format_raises(self, tmp_path):
        from rag.document_loader import DocumentLoader

        f = tmp_path / "test.xyz"
        f.write_text("内容", encoding="utf-8")

        loader = DocumentLoader()
        with pytest.raises(ValueError, match="未対応の形式"):
            loader.load(str(f))


# ── FAISSVectorStore テスト ────────────────────────────────────────────────

class TestFAISSVectorStore:
    def test_add_and_search(self):
        from rag.chunker import Chunk
        from rag.vector_store import FAISSVectorStore

        dim = 64
        store = FAISSVectorStore(dimension=dim)

        chunks = [
            Chunk(content=f"チャンク {i}", metadata={}, chunk_id=i)
            for i in range(5)
        ]
        embeddings = np.random.rand(5, dim).astype("float32")
        # 正規化（コサイン類似度のため）
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

        store.add(chunks, embeddings)
        assert store.size == 5

        query = np.random.rand(dim).astype("float32")
        query /= np.linalg.norm(query)
        results = store.search(query, top_k=3)

        assert len(results) == 3
        for chunk, score in results:
            assert isinstance(score, float)
            assert -1.0 <= score <= 1.1  # コサイン類似度の範囲

    def test_save_and_load(self, tmp_path):
        from rag.chunker import Chunk
        from rag.vector_store import FAISSVectorStore

        dim = 32
        store = FAISSVectorStore(dimension=dim)
        chunks = [Chunk(content="保存テスト", metadata={"source": "x"}, chunk_id=0)]
        embeddings = np.ones((1, dim), dtype="float32")
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
        store.add(chunks, embeddings)

        store.save(str(tmp_path))
        loaded = FAISSVectorStore.load(str(tmp_path))

        assert loaded.size == 1
        assert loaded._chunks[0].content == "保存テスト"


# ── CalculatorTool テスト ──────────────────────────────────────────────────

class TestCalculatorTool:
    def test_basic_arithmetic(self):
        from agent.tools.calculator import CalculatorTool

        calc = CalculatorTool()
        assert calc.run("2 + 3").output == "5"
        assert calc.run("10 - 4").output == "6"
        assert calc.run("3 * 4").output == "12"
        assert calc.run("10 / 4").output == "2.5"

    def test_power(self):
        from agent.tools.calculator import CalculatorTool

        calc = CalculatorTool()
        assert calc.run("2 ** 10").output == "1024"

    def test_math_functions(self):
        from agent.tools.calculator import CalculatorTool

        calc = CalculatorTool()
        result = calc.run("sqrt(16)")
        assert result.success
        assert float(result.output) == pytest.approx(4.0)

    def test_invalid_expression(self):
        from agent.tools.calculator import CalculatorTool

        calc = CalculatorTool()
        result = calc.run("import os")
        assert not result.success

    def test_zero_division(self):
        from agent.tools.calculator import CalculatorTool

        calc = CalculatorTool()
        result = calc.run("1 / 0")
        assert not result.success
        assert "0 除算" in result.error

    @pytest.mark.parametrize("expr", [
        "9**9**9", "factorial(10**7)", "2**100000", "perm(10**7)", "comb(10**7, 5*10**6)",
        "(10**3000) * (10**3000)", "'a' * 10**9", "(-8) ** 0.5", "log(100, base=10)", "1+" * 600 + "1",
    ])
    def test_expensive_or_invalid_expression_is_rejected(self, expr):
        """別プロセスで実行し、計算が終わらない実装なら時間切れで失敗させる。"""
        code = (
            "import sys; from agent.tools.calculator import CalculatorTool;"
            "r = CalculatorTool().run(sys.argv[1]); print(r.success)"
        )
        r = subprocess.run(
            [sys.executable, "-c", code, expr], cwd=ROOT, timeout=10, capture_output=True, text=True
        )
        assert r.stdout.strip() == "False", r.stderr

    def test_reasonable_large_values_still_work(self):
        from agent.tools.calculator import CalculatorTool

        calc = CalculatorTool()
        assert calc.run("factorial(20)").output == "2432902008176640000"
        assert calc.run("2 ** 1000").output == str(2**1000)
        assert calc.run("comb(52, 5)").output == "2598960"
        assert calc.run("perm(5)").output == "120"
        assert calc.run("2 ** -1").output == "0.5"


# ── 保存形式・パイプライン・検索のテスト(faiss と埋め込みモデルは代役を使う) ──────

class FakeIndexFlatIP:
    def __init__(self, d):
        self.d, self._v = d, np.empty((0, d), dtype="float32")

    ntotal = property(lambda self: len(self._v))

    def add(self, v):
        self._v = np.vstack([self._v, v])

    def search(self, q, k):
        scores = q @ self._v.T
        idx = np.argsort(-scores, axis=1)[:, :k]
        return np.take_along_axis(scores, idx, axis=1), idx


@pytest.fixture
def fake_faiss(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", SimpleNamespace(IndexFlatIP=FakeIndexFlatIP))


class FakeEmbedder:
    """文字の出現数をベクトルにするだけの、決定的な埋め込み。"""

    def embed_documents(self, texts):
        v = np.array([[t.count(c) + 0.01 for c in "あいうえ"] for t in texts], dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def embed_query(self, query):
        return self.embed_documents([query])[0]


class TestIndexPersistence:
    def _saved(self, path, model="model-a"):
        from rag.chunker import Chunk
        from rag.vector_store import FAISSVectorStore

        store = FAISSVectorStore(dimension=2, embedding_model=model)
        store.add(
            [Chunk("日本語の本文", {"source": "a.md"}, 0), Chunk("二つ目", {}, 1)],
            np.eye(2, dtype="float32"),
        )
        store.save(path)
        return store

    def test_roundtrip_without_pickle(self, fake_faiss, tmp_path):
        from rag.vector_store import FAISSVectorStore

        store = self._saved(tmp_path)
        assert not list(tmp_path.glob("*.pkl"))
        loaded = FAISSVectorStore.load(tmp_path, expected_model="model-a")
        q = np.array([0.2, 0.9], dtype="float32")
        assert loaded.search(q, 2) == store.search(q, 2)

    def test_other_embedding_model_is_rejected(self, fake_faiss, tmp_path):
        from rag.vector_store import FAISSVectorStore, IndexFormatError

        self._saved(tmp_path)
        with pytest.raises(IndexFormatError, match="model-b"):
            FAISSVectorStore.load(tmp_path, expected_model="model-b")

    def test_count_mismatch_is_rejected(self, fake_faiss, tmp_path):
        from rag.vector_store import FAISSVectorStore, IndexFormatError

        self._saved(tmp_path)
        chunks = json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))
        (tmp_path / "chunks.json").write_text(json.dumps(chunks[:1]), encoding="utf-8")
        with pytest.raises(IndexFormatError, match="件数"):
            FAISSVectorStore.load(tmp_path)

    def test_legacy_pickle_is_never_opened(self, fake_faiss, tmp_path):
        from rag.vector_store import FAISSVectorStore, IndexFormatError

        class Evil:
            def __reduce__(self):
                return (Path.touch, (tmp_path / "executed",))

        (tmp_path / "index.faiss").write_bytes(b"x")
        (tmp_path / "chunks.pkl").write_bytes(pickle.dumps(Evil()))
        assert FAISSVectorStore.exists(tmp_path)
        with pytest.raises(IndexFormatError, match="build-index"):
            FAISSVectorStore.load(tmp_path)
        assert not (tmp_path / "executed").exists()


class TestPipeline:
    @pytest.fixture
    def pipeline(self, fake_faiss, tmp_path, monkeypatch):
        from config.settings import settings
        from rag.pipeline import RAGPipeline

        monkeypatch.setattr(settings, "vector_store_path", str(tmp_path / "store"))
        p = RAGPipeline()
        p._embedder = FakeEmbedder()
        return p

    @pytest.fixture
    def docs(self, tmp_path):
        d = tmp_path / "docs"
        d.mkdir()
        return d

    def test_only_empty_files_is_an_explicit_error(self, pipeline, docs):
        from rag.pipeline import EmptyCorpusError

        (docs / "empty.md").write_text("  \n", encoding="utf-8")
        with pytest.raises(EmptyCorpusError, match="スキップ 1 件"):
            pipeline.build_index(docs)
        with pytest.raises(EmptyCorpusError):
            pipeline.build_index(docs / "empty.md")

    def test_cp932_only_is_an_explicit_error(self, pipeline, docs):
        from rag.pipeline import EmptyCorpusError

        (docs / "sjis.txt").write_bytes("日本語のメモ".encode("cp932"))
        with pytest.raises(EmptyCorpusError, match="UTF-8"):
            pipeline.build_index(docs)
        with pytest.raises(ValueError, match="CP932"):
            pipeline.build_index(docs / "sjis.txt")

    def test_skipped_files_are_reported(self, pipeline, docs, capsys):
        (docs / "ok.md").write_text("ああ", encoding="utf-8")
        (docs / "sjis.txt").write_bytes("日本語のメモ".encode("cp932"))
        (docs / "empty.txt").write_text("", encoding="utf-8")
        assert pipeline.build_index(docs) == 1
        assert {p.name for p, _ in pipeline.skipped_files} == {"sjis.txt", "empty.txt"}
        assert "スキップしたファイル 2 件" in capsys.readouterr().out

    def test_build_then_load_and_retrieve(self, pipeline, docs):
        (docs / "a.md").write_text("あああ", encoding="utf-8")
        (docs / "b.md").write_text("いいい", encoding="utf-8")
        pipeline.build_index(docs)
        pipeline.load_index()
        assert "b.md" in pipeline.retrieve("いい", top_k=1)


class TestTopKValidation:
    def _retriever(self):
        from rag.chunker import Chunk
        from rag.retriever import HybridRetriever

        class Store:
            def search(self, _vec, top_k):
                return [(Chunk(f"c{i}"), 1.0 - i / 100) for i in range(top_k)]

        class Embedder:
            def embed_query(self, _query):
                return None

        return HybridRetriever(Store(), Embedder())

    @pytest.mark.parametrize("bad", [0, -1, 2.5, "3", True])
    def test_invalid_top_k_is_rejected(self, bad):
        with pytest.raises(ValueError, match="top_k"):
            self._retriever().retrieve("質問", top_k=bad)

    def test_omitted_top_k_uses_settings(self, monkeypatch):
        from config.settings import settings

        monkeypatch.setattr(settings, "top_k", 3)
        assert len(self._retriever().retrieve("質問")) == 3
        assert len(self._retriever().retrieve("質問", top_k=1)) == 1


class TestKeywordRerank:
    def _rerank(self, query, *docs):
        from rag.chunker import Chunk
        from rag.retriever import HybridRetriever

        r = HybridRetriever(None, None)
        return r, r._keyword_rerank(query, [(Chunk(t), s) for t, s in docs])

    def test_japanese_query_without_spaces_matches(self):
        _, ranked = self._rerank("勾配降下法とは？", ("天気は晴れ", 0.80), ("勾配降下法で学習する", 0.79))
        assert ranked[0][0].content == "勾配降下法で学習する"

    def test_bonus_is_bounded(self):
        """長い質問でも、加点が類似度の大きな差を覆さない。"""
        q = "線形回帰の学習率を大きくしすぎると損失が発散するのはなぜですか"
        _, ranked = self._rerank(q, (q, 0.5), ("無関係", 0.7))
        assert ranked[0][0].content == "無関係"

    def test_score_is_not_labelled_as_similarity(self):
        r, ranked = self._rerank("検索", ("検索の説明", 0.9))
        assert "スコア(類似度+語の一致): 1.000" in r.format_context(ranked)
