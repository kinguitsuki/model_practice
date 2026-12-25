"""RAG の「検索」部分を、外部モデル無しで測るための部品。numpy だけで動く。

意図: 埋め込みモデル(multilingual-e5)を使う本番の検索を置き換えるのではなく、
      「チャンク幅」「検索方式」で検索精度がどう動くかを、誰の環境でも再現できる形で調べる。
注意: ここでの "dense" は **文字 n-gram の TF-IDF**(語彙一致ベースの疎ベクトル)で、
      意味を理解する埋め込みモデルではない。e5 などとの比較は別の実験が必要(未実施)。
"""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rag.chunker import RecursiveTextChunker  # noqa: E402
from rag.document_loader import DocumentLoader  # noqa: E402

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


def load_chunks(chunk_size: int, overlap_ratio: float = 0.125):
    """knowledge_base/ を本番と同じ分割器でチャンクにする。"""
    docs = DocumentLoader().load(KB_DIR)
    chunker = RecursiveTextChunker(chunk_size=chunk_size, chunk_overlap=int(chunk_size * overlap_ratio))
    return chunker.split(docs)


_ASCII = re.compile(r"[A-Za-z0-9_]+")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """英数字は単語、日本語は文字 bigram(形態素解析器なしで日本語に対応する定番の簡易法)。"""
    toks = [w.lower() for w in _ASCII.findall(text)]
    for seg in _CJK.findall(text):
        toks += [seg] if len(seg) == 1 else [seg[i : i + 2] for i in range(len(seg) - 1)]
    return toks


class BM25:
    """BM25 (Robertson & Zaragoza, 2009)。k1=1.5, b=0.75。"""

    def __init__(self, docs: list[str], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=float)
        self.avg = self.len.mean() if len(docs) else 0.0
        df = Counter(t for c in self.tf for t in c)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for t in set(tokenize(query)):
            if t not in self.idf:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t, 0)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


class CharNgramTfidf:
    """文字 1〜3-gram の TF-IDF(sublinear tf, L2 正規化)。コサイン類似度で検索する。"""

    def __init__(self, docs: list[str], n_range=(1, 3)):
        self.n_range = n_range
        grams = [self._grams(d) for d in docs]
        df = Counter(g for c in grams for g in c)
        self.vocab = {g: i for i, g in enumerate(sorted(df))}
        N = len(docs)
        self.idf = np.array([math.log((1 + N) / (1 + df[g])) + 1 for g in sorted(df)])
        self.matrix = np.vstack([self._vec(c) for c in grams]) if docs else np.zeros((0, len(self.vocab)))

    def _grams(self, text: str) -> Counter:
        t = re.sub(r"\s+", " ", text.lower())
        return Counter(t[i : i + n] for n in range(self.n_range[0], self.n_range[1] + 1) for i in range(len(t) - n + 1))

    def _vec(self, counts: Counter) -> np.ndarray:
        v = np.zeros(len(self.vocab))
        for g, c in counts.items():
            j = self.vocab.get(g)
            if j is not None:
                v[j] = (1 + math.log(c)) * self.idf[j]
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_query(self, q: str) -> np.ndarray:
        return self._vec(self._grams(q))

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ self.embed_query(query)


def rank_of(scores: np.ndarray) -> list[int]:
    """スコアの高い順にチャンク番号を並べる(同点は番号順)。"""
    return list(np.lexsort((np.arange(len(scores)), -scores)))


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion (Cormack et al., SIGIR 2009)。score = Σ 1/(k + rank)。"""
    sc: dict[int, float] = {}
    for r in rankings:
        for pos, i in enumerate(r, start=1):
            sc[i] = sc.get(i, 0.0) + 1.0 / (k + pos)
    return sorted(sc, key=lambda i: (-sc[i], i))


def repo_style_rerank(query: str, chunks, base: np.ndarray, bonus=0.02) -> np.ndarray:
    """rag/retriever.py の _keyword_rerank と同じ式(類似度 + 一致語数×0.02)を再現する。"""
    q = set(query.lower().split())
    return base + np.array([len(q & set(c.content.lower().split())) * bonus for c in chunks])


METHODS = ["BM25", "文字n-gram TF-IDF", "RRF(両者の融合)", "TF-IDF+語一致(本体の式)"]


def search_all(query: str, chunks, bm25: BM25, tfidf: CharNgramTfidf) -> dict[str, list[int]]:
    b = bm25.scores(query)
    t = tfidf.scores(query)
    return {
        METHODS[0]: rank_of(b),
        METHODS[1]: rank_of(t),
        METHODS[2]: rrf([rank_of(b), rank_of(t)]),
        METHODS[3]: rank_of(repo_style_rerank(query, chunks, t)),
    }


def gold_chunks(chunks, phrase: str) -> set[int]:
    """正解 = 答えの句をそのまま含むチャンク。"""
    return {i for i, c in enumerate(chunks) if phrase in c.content}


def random_baseline(n: int, g: int, k: int) -> tuple[float, float]:
    """でたらめに並べたときの hit@k と MRR の期待値(正解 g 個 / 全 n 個)。
    チャンクを大きくすると n が減り、何もしなくても当たりやすくなる。その分を差し引いて見るための基準。"""
    if g <= 0 or n <= 0:
        return 0.0, 0.0
    # 最初の正解が p 番目に来る確率 = C(n-p, g-1)/C(n, g) の類(逐次の積で計算)
    probs, rem = [], 1.0
    for p in range(1, n - g + 2):
        q = g / (n - p + 1)
        probs.append(rem * q)
        rem *= 1 - q
    hit = sum(probs[:k])
    mrr = sum(pr / (p) for p, pr in enumerate(probs, 1))
    return hit, mrr


def evaluate(qa, chunk_size: int, ks=(1, 3, 5)):
    """方式ごとに hit@k・MRR を返す。答えの句がチャンク境界で切れた質問は 'lost' として数える。"""
    chunks = load_chunks(chunk_size)
    texts = [c.content for c in chunks]
    bm25, tfidf = BM25(texts), CharNgramTfidf(texts)
    res = {m: {"hit": {k: 0 for k in ks}, "rr": 0.0} for m in METHODS}
    lost = 0
    for q, phrase in qa:
        gold = gold_chunks(chunks, phrase)
        if not gold:
            lost += 1
        for m, ranking in search_all(q, chunks, bm25, tfidf).items():
            pos = next((p for p, i in enumerate(ranking, 1) if i in gold), None)
            for k in ks:
                res[m]["hit"][k] += int(pos is not None and pos <= k)
            res[m]["rr"] += 1.0 / pos if pos else 0.0
    n = len(qa)
    rb = {f"hit@{k}": 0.0 for k in ks}
    rb["MRR"] = 0.0
    for q, phrase in qa:
        g = len(gold_chunks(chunks, phrase))
        for k in ks:
            rb[f"hit@{k}"] += random_baseline(len(chunks), g, k)[0] / n
        rb["MRR"] += random_baseline(len(chunks), g, 1)[1] / n
    avg_chars = float(np.mean([len(t) for t in texts]))
    for m in METHODS:
        res[m] = {**{f"hit@{k}": res[m]["hit"][k] / n for k in ks}, "MRR": res[m]["rr"] / n}
    res["ランダム(基準)"] = rb
    return {"n_chunks": len(chunks), "lost": lost / n, "avg_chars": avg_chars, "methods": res}
