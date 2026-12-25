import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .chunker import Chunk

_FORMAT_VERSION = 1


class IndexFormatError(RuntimeError):
    """保存済みインデックスが壊れている・古い・別の埋め込みモデルで作られている。"""


class FAISSVectorStore:
    """FAISS を使ったインメモリ・ベクトルストア。

    IndexFlatIP (内積) + 正規化ベクトル = コサイン類似度検索。

    save() は次の 3 ファイルを書く。どれも読み込み時にコードを実行しない形式
    (pickle は、細工されたファイルを開くだけで任意のコードが動くため使わない):
        vectors.npy : ベクトル。IndexFlatIP は加工せず持つだけなので、読み込み時に作り直せる
        chunks.json : チャンクの本文とメタデータ
        meta.json   : 埋め込みモデル名・件数・次元数(読み込み時の照合用)
    """

    def __init__(self, dimension: int, embedding_model: str = "") -> None:
        import faiss  # 使う時に読み込む
        self.dimension = dimension
        self.embedding_model = embedding_model
        # 内積インデックス。ベクトルを L2 正規化済みなら cosine sim と等価。
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: List[Chunk] = []
        self._vectors: List[np.ndarray] = []

    # ── 書き込み ──────────────────────────────────────────────

    def add(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks と embeddings の件数が一致しません")
        vectors = np.ascontiguousarray(embeddings, dtype="float32")
        self._index.add(vectors)
        self._vectors.append(vectors)
        self._chunks.extend(chunks)

    # ── 検索 ─────────────────────────────────────────────────

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        query = query_embedding.astype("float32").reshape(1, -1)
        scores, indices = self._index.search(query, top_k)

        results: List[Tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # -1 は「見つからず」を意味する
                results.append((self._chunks[idx], float(score)))
        return results

    @property
    def size(self) -> int:
        return self._index.ntotal

    # ── 永続化 ───────────────────────────────────────────────

    @staticmethod
    def exists(dir_path: str | Path) -> bool:
        """保存済みインデックスがあるか。旧形式(index.faiss + chunks.pkl)も「ある」とみなし、
        load() で作り直しを案内する(黙って別の文書で作り直さないため)。"""
        dir_path = Path(dir_path)
        return any((dir_path / name).exists() for name in ("meta.json", "index.faiss"))

    def save(self, dir_path: str | Path) -> None:
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        vectors = (
            np.vstack(self._vectors)
            if self._vectors
            else np.empty((0, self.dimension), dtype="float32")
        )
        meta = {
            "format_version": _FORMAT_VERSION,
            "embedding_model": self.embedding_model,
            "dimension": self.dimension,
            "count": len(self._chunks),
        }
        # meta.json は最後に書く。途中で止まっても、壊れた組を正常と誤認しない
        (dir_path / "meta.json").unlink(missing_ok=True)
        np.save(dir_path / "vectors.npy", vectors, allow_pickle=False)
        _write_json(dir_path / "chunks.json", [asdict(c) for c in self._chunks])
        _write_json(dir_path / "meta.json", meta)

    @classmethod
    def load(
        cls, dir_path: str | Path, expected_model: str | None = None
    ) -> "FAISSVectorStore":
        """保存済みインデックスを読み込む。

        expected_model を渡すと、別の埋め込みモデルで作ったインデックスを拒否する
        (次元が同じだとエラーにならず、検索結果だけが無意味になるため)。
        """
        dir_path = Path(dir_path)
        rebuild = " `python main.py --mode build-index` で作り直してください。"
        if not (dir_path / "meta.json").exists():
            raise IndexFormatError(f"{dir_path} のインデックスは旧形式か、保存が未完了です。" + rebuild)
        try:
            meta = json.loads((dir_path / "meta.json").read_text(encoding="utf-8"))
            chunks = [
                Chunk(**c)
                for c in json.loads((dir_path / "chunks.json").read_text(encoding="utf-8"))
            ]
            vectors = np.load(dir_path / "vectors.npy", allow_pickle=False)
            version, model = meta["format_version"], meta["embedding_model"]
            dimension, count = meta["dimension"], meta["count"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise IndexFormatError(f"{dir_path} のインデックスを読み込めません: {exc}。" + rebuild) from exc

        if version != _FORMAT_VERSION:
            raise IndexFormatError(f"インデックスの形式が違います (version={version})。" + rebuild)
        if expected_model is not None and model != expected_model:
            raise IndexFormatError(
                f"インデックスは別の埋め込みモデルで作られています (作成時: {model}, 現在: {expected_model})。"
                + rebuild
            )
        if vectors.shape != (count, dimension) or len(chunks) != count:
            raise IndexFormatError(
                f"インデックスの件数が一致しません (記録: {count}, ベクトル: {vectors.shape},"
                f" チャンク: {len(chunks)})。" + rebuild
            )

        store = cls(dimension=dimension, embedding_model=model)
        if count:
            store.add(chunks, vectors)
        return store


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
