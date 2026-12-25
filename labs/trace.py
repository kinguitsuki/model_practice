"""本体(agent/・rag/・interfaces/)を偽の LLM・偽の埋め込みで実際に走らせ、途中経過を記録する。

意図: ReAct ループ・RAG・API のセッション管理が「中で何をしているか」を、API キーも
      埋め込みモデルも無しで、誰でも同じ手順で見られるようにする(図は make_impl_figures.py)。
差し替えるもの(それ以外は本体のコードがそのまま動く):
    LLM        → RuleLLM      : 観察を正規表現で読んで次の行動を決める規則。知能は無い
    埋め込み    → TfidfEmbedder: 文字 n-gram の TF-IDF(labs/retrieval.py)。意味は理解しない
    FAISS      → NumpyStore   : 総当たりの内積。IndexFlatIP と同じ計算を numpy で行う
注意: 見えるのは「仕組みの動き」だけ。本番(Claude + multilingual-e5)の回答や検索の品質は分からない。

実行: python -m labs.trace   (数値を表示する。必要: numpy pandas pydantic-settings fastapi httpx)
"""
from __future__ import annotations

import contextlib
import io
import re
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rag.keyword as keyword  # noqa: E402
import rag.pipeline as pipeline_module  # noqa: E402
from agent.core.agent import ReActAgent  # noqa: E402
from agent.core.memory import ConversationMemory  # noqa: E402
from agent.tools import CalculatorTool, MLInferenceTool, RAGSearchTool  # noqa: E402
from config.settings import Settings, settings  # noqa: E402
from labs import retrieval as R  # noqa: E402
from labs.eval_set import QA  # noqa: E402
from llm.base import BaseLLM, LLMResponse  # noqa: E402
from rag.retriever import HybridRetriever  # noqa: E402

FIXED = ("chunk_size", "chunk_overlap", "top_k", "max_iterations", "memory_window", "max_sessions")


@contextlib.contextmanager
def default_settings(**override):
    """手元の .env に左右されないよう、設定を既定値に固定する(override で一部だけ変える)。"""
    values = {name: Settings.model_fields[name].default for name in FIXED} | override
    before = {name: getattr(settings, name) for name in values}
    try:
        for name, value in values.items():
            setattr(settings, name, value)
        yield
    finally:
        for name, value in before.items():
            setattr(settings, name, value)


# ── 差し替え部品 ──────────────────────────────────────────────────────────

class TfidfEmbedder:
    """EmbeddingModel の代役。語彙は、最初に渡された文書(チャンク)から作る。"""

    def embed_documents(self, texts):
        self._model = R.CharNgramTfidf(texts)
        return self._model.matrix

    def embed_query(self, query):
        return self._model.embed_query(query)


class NumpyStore:
    """FAISSVectorStore の代役。全件と内積を取り、高い順に返す。save() は何も書かない。"""

    def __init__(self, dimension: int = 0, embedding_model: str = ""):
        self._chunks, self._matrix = [], None

    def add(self, chunks, embeddings):
        self._chunks, self._matrix = list(chunks), embeddings

    def save(self, _path):
        pass

    def search(self, query_embedding, top_k=5):
        scores = self._matrix @ query_embedding
        return [(self._chunks[i], float(scores[i])) for i in R.rank_of(scores)[:top_k]]


def build_pipeline():
    """本体の RAGPipeline.build_index() を、代役の埋め込みとストアで走らせる。"""
    pipeline = pipeline_module.RAGPipeline()
    pipeline._embedder = TfidfEmbedder()
    with patch.object(pipeline_module, "FAISSVectorStore", NumpyStore), \
            contextlib.redirect_stdout(io.StringIO()):
        pipeline.build_index(R.KB_DIR)
    return pipeline


def make_retriever(chunk_size: int, overlap_ratio: float = 0.125) -> HybridRetriever:
    """本体の HybridRetriever を、指定したチャンク幅・重なりの索引で作る。"""
    chunks = R.load_chunks(chunk_size, overlap_ratio)
    embedder, store = TfidfEmbedder(), NumpyStore()
    store.add(chunks, embedder.embed_documents([c.content for c in chunks]))
    return HybridRetriever(store, embedder)


class RecordingLLM(BaseLLM):
    """渡された messages を記録し、reply(スクラッチパッド, 何回目か) の文字列を返す。

    honor_stop=True なら、本物の API と同じく stop_sequences の手前で出力を打ち切る。
    """

    def __init__(self, reply, honor_stop=True, stop_reasons=()):
        self._reply, self._honor_stop = reply, honor_stop
        self._stop_reasons = dict(enumerate(stop_reasons))
        self.calls: list[list[dict]] = []

    def generate(self, prompt, system=None):
        return self.chat([{"role": "user", "content": prompt}], system)

    def chat(self, messages, system=None, stop_sequences=None):
        n = len(self.calls)
        self.calls.append([dict(m) for m in messages])
        text = self._reply(messages[-1]["content"], n)
        for stop in (stop_sequences or []) if self._honor_stop else []:
            text = text.split(stop)[0]
        return LLMResponse(text, 0, 0, "fake", self._stop_reasons.get(n, "end_turn"))


# ── 1. ReAct ループ ───────────────────────────────────────────────────────

QUESTION = "広告費 50 万円なら売上はいくら? それは広告費の何倍? 誤差の指標 MAE が使いやすい理由も教えて。"


def rule_reply(scratchpad: str, _n: int) -> str:
    """観察を読んで次の一手を決める規則。前の観察の値を使うので、観察が渡らなければ失敗する。"""
    sales = re.search(r"予測売上: ([\d.]+)", scratchpad)
    if not sales:
        return "Thought: まず売上を予測する。\nAction: ml_inference\nAction Input: 50"
    ratio = re.search(r"Action: calculator\n.*\nObservation: ([\d.]+)", scratchpad)
    if not ratio:
        return (f"Thought: 予測は {sales[1]} 万円。広告費で割る。\n"
                f"Action: calculator\nAction Input: {sales[1]} / 50")
    if "【参考資料 1】" not in scratchpad:
        return "Thought: 次に MAE の利点を調べる。\nAction: rag_search\nAction Input: MAE が使いやすい理由は?"
    reason = "外れ値に鈍感" if "外れ値に鈍感" in scratchpad else "(資料に見つからない)"
    return (f"Thought: 材料がそろった。\nFinal Answer: 予測売上は {sales[1]} 万円で、"
            f"広告費の約 {float(ratio[1]):.2f} 倍です。MAE は{reason}なので使いやすい指標です。")


SEGMENTS = ("question", "thought", "action", "observation")


def segment_lengths(scratchpads: list[str]) -> list[dict[str, int]]:
    """各呼び出しのスクラッチパッドを、質問・思考・行動・観察の文字数に分ける(改行などは前の区分に含む)。"""
    total = dict.fromkeys(SEGMENTS, 0) | {"question": len(scratchpads[0])}
    rows = [dict(total)]
    for prev, cur in zip(scratchpads, scratchpads[1:]):
        assert cur.startswith(prev), "スクラッチパッドは追記だけのはず"
        added = cur[len(prev):]
        a, o = added.index("Action:"), added.index("\nObservation:")
        for name, n in (("thought", a), ("action", o - a), ("observation", len(added) - o)):
            total[name] += n
        rows.append(dict(total))
    return rows


def trace_react() -> dict:
    """本物の ReActAgent と本物の道具 3 つで 1 問を解き、呼び出しごとのスクラッチパッドを返す。"""
    with default_settings():
        llm = RecordingLLM(rule_reply)
        tools = [RAGSearchTool(build_pipeline()), CalculatorTool(), MLInferenceTool()]
        agent = ReActAgent(llm, tools, ConversationMemory(), verbose=False)
        with contextlib.redirect_stdout(io.StringIO()):
            answer = agent.run(QUESTION)
    pads = [c[-1]["content"] for c in llm.calls]
    steps = []
    for prev, cur in zip(pads, pads[1:]):
        step, obs = cur[len(prev):].strip().split("\nObservation: ", 1)
        steps.append((step, obs))
    return {"answer": answer, "pads": pads, "steps": steps, "lengths": segment_lengths(pads),
            "final": rule_reply(pads[-1], 0)}


ACT = "Thought: 計算する。\nAction: {}\nAction Input: {}"
CASES = {
    # 名前: (LLM の出力の列, RecordingLLM の追加引数)。最後の出力は、足りなければ繰り返す
    "unknown_tool": ([ACT.format("web_search", "x"), "Final Answer: 終了"], {}),
    "tool_error": ([ACT.format("calculator", "1 / 0"), "Final Answer: 終了"], {}),
    "fabricated_stop": ([ACT.format("calculator", "6 * 7") + "\nObservation: 99\nFinal Answer: 99",
                         "Final Answer: 終了"], {}),
    "fabricated_no_stop": ([ACT.format("calculator", "6 * 7") + "\nObservation: 99\nFinal Answer: 99",
                            "Final Answer: 終了"], {"honor_stop": False}),
    "truncated_action": ([ACT.format("calculator", "6 * 7"), "Final Answer: 終了"],
                         {"stop_reasons": ["max_tokens"]}),
    "no_format": (["42 です。"], {}),
    "never_ends": ([ACT.format("calculator", "1 + 1")], {}),
}


def trace_cases() -> dict[str, dict]:
    """想定外の出力をした LLM に、ループがどう応じるか。最初の観察・呼び出し回数・回答を返す。"""
    out = {}
    with default_settings():
        for name, (replies, kw) in CASES.items():
            llm = RecordingLLM(lambda _s, n, r=replies: r[min(n, len(r) - 1)], **kw)
            answer = ReActAgent(llm, [CalculatorTool()], verbose=False).run("質問")
            second = llm.calls[1][-1]["content"] if len(llm.calls) > 1 else ""
            obs = second.split("\nObservation: ", 1)[1] if second else None
            out[name] = {"calls": len(llm.calls), "observation": obs, "answer": answer}
    return out


# ── 2. RAG ────────────────────────────────────────────────────────────────

FLOW_QUERY = "MAE が使いやすい理由は?"


def trace_rag_flow() -> dict:
    """1 問について、各段の実際の件数と大きさを数える。"""
    with default_settings():
        p = build_pipeline()
        docs = p._loader.load(R.KB_DIR)
        store, retriever = p._store, p._retriever
        k = settings.top_k
        candidates = store.search(p._embedder.embed_query(FLOW_QUERY), top_k=k * 2)
        results = retriever.retrieve(FLOW_QUERY)
        context = p.retrieve(FLOW_QUERY)
    return {
        "docs": len(docs), "doc_chars": sum(len(d.content) for d in docs),
        "chunks": len(store._chunks), "max_chars": max(len(c.content) for c in store._chunks),
        "dim": store._matrix.shape[1], "candidates": len(candidates), "top_k": len(results),
        "context_chars": len(context),
        "scores": [(c.chunk_id, s, s + keyword.keyword_bonus(FLOW_QUERY, c.content))
                   for c, s in candidates],
        "order": [c.chunk_id for c, _ in results],
    }


def gold_rank(retriever: HybridRetriever, query: str, phrase: str, top_k: int | None = None):
    """正解の句を含むチャンクが最初に出る順位。無ければ None。top_k 省略時は全チャンクを並べる。"""
    results = retriever.retrieve(query, top_k=top_k or len(retriever._store._chunks))
    return next((i for i, (c, _) in enumerate(results, 1) if phrase in c.content), None)


def mrr(retriever: HybridRetriever) -> float:
    ranks = [gold_rank(retriever, q, phrase) for q, phrase in QA]
    return sum(1 / r for r in ranks if r) / len(QA)


SIZES = (100, 200, 300, 512, 800)
OVERLAPS = (0.0, 0.125, 0.25, 0.5)


def sweep_chunks() -> dict[tuple[int, float], dict]:
    """チャンク幅 × 重なりの割合。検索は本体の HybridRetriever(加点 0.1)。"""
    out = {}
    for size in SIZES:
        for ratio in OVERLAPS:
            r = make_retriever(size, ratio)
            chunks = r._store._chunks
            golds = [len(R.gold_chunks(chunks, phrase)) for _, phrase in QA]
            out[size, ratio] = {
                "mrr": mrr(r), "chunks": len(chunks), "lost": sum(g == 0 for g in golds),
                "random": float(np.mean([R.random_baseline(len(chunks), g, 1)[1] for g in golds])),
                "chars": sum(len(c.content) for c in chunks),
            }
    return out


TOP_KS = tuple(range(1, 9))


def sweep_top_k(size: int) -> list[dict]:
    """top_k ごとの hit@k と、LLM に渡す文脈の平均文字数。候補は本体と同じ top_k×2 件。"""
    r = make_retriever(size)
    chunks = r._store._chunks
    rows = []
    for k in TOP_KS:
        contexts = [r.format_context(r.retrieve(q, top_k=k)) for q, _ in QA]
        rows.append({
            "k": k,
            "hit": sum(gold_rank(r, q, p, k) is not None for q, p in QA) / len(QA),
            "random": float(np.mean([R.random_baseline(len(chunks), len(R.gold_chunks(chunks, p)), k)[0]
                                     for _, p in QA])),
            "context": float(np.mean([len(c) for c in contexts])),
        })
    return rows


WEIGHTS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def with_weight(weight: float):
    """加点の上限 rag.keyword.MAX_KEYWORD_BONUS を一時的に変える(0 なら加点なし)。"""
    return patch.object(keyword, "MAX_KEYWORD_BONUS", weight)


def boost_ranks(size: int) -> list[tuple[str, int, int]]:
    """質問ごとの正解チャンクの順位: (質問, 加点なし, 本体の加点 0.1)。"""
    r = make_retriever(size)
    out = []
    for q, phrase in QA:
        with with_weight(0.0):
            before = gold_rank(r, q, phrase)
        out.append((q, before, gold_rank(r, q, phrase)))
    return out


def sweep_weight(size: int) -> list[float]:
    r = make_retriever(size)
    out = []
    for w in WEIGHTS:
        with with_weight(w):
            out.append(mrr(r))
    return out


# ── 3. API のセッション管理 ────────────────────────────────────────────────

@contextlib.contextmanager
def _api_client(max_sessions: int, reply):
    """本物の FastAPI アプリに、偽の LLM を持つ本物の ReActAgent をつなぐ。"""
    from fastapi.testclient import TestClient

    from interfaces import api

    def build_agent(verbose=False, rag=None):
        return ReActAgent(RecordingLLM(reply), [CalculatorTool()], verbose=False)

    with default_settings(max_sessions=max_sessions), \
            patch.object(api, "_sessions", type(api._sessions)()), \
            patch.object(api, "_rag", object()), \
            patch.object(api, "build_agent", build_agent), TestClient(api.app) as client:
        def chat(session_id, message="こんにちは"):
            r = client.post("/chat", json={"message": message, "session_id": session_id})
            assert r.status_code == 200, r.text
        yield api, client, chat


LRU_REQUESTS = ("A", "B", "C", "A", "D", "B")


def trace_lru(max_sessions: int = 3) -> list[dict]:
    """要求のたびに、保持中のセッション(左が最も古い)と捨てられたもの、記憶しているターン数を記録する。"""
    rows, before = [], []
    with _api_client(max_sessions, lambda s, n: "Final Answer: はい") as (api, _, chat):
        for sid in LRU_REQUESTS:
            chat(sid)
            now = list(api._sessions)
            rows.append({"request": sid, "order": now, "evicted": [s for s in before if s not in now],
                         "turns": {s: api._sessions[s].agent._memory.turn_count for s in now}})
            before = now
    return rows


LOCK_REQUESTS = (("A", "A-1"), ("A", "A-2"), ("B", "B-1"), ("C", "C-1"))


def trace_locks(work: float = 0.4, gap: float = 0.03) -> dict:
    """4 件を gap 秒おきに送り、LLM が動いていた区間を測る。LLM は work 秒眠るだけ。時刻は実測で毎回少し変わる。"""
    spans, sent, done = {}, {}, {}
    t0 = 0.0

    def reply(scratchpad, _n):
        start = time.perf_counter() - t0
        time.sleep(work)
        spans[scratchpad] = (start, time.perf_counter() - t0)
        return "Final Answer: はい"

    with _api_client(3, reply) as (_, client, chat):
        def send(sid, name):
            sent[name] = time.perf_counter() - t0
            chat(sid, name)
            done[name] = time.perf_counter() - t0

        client.get("/health")  # 初回だけ遅い準備を、測る前に済ませる
        t0 = time.perf_counter()
        threads = [threading.Thread(target=send, args=a) for a in LOCK_REQUESTS]
        for t in threads:
            t.start()
            time.sleep(gap)
        h0 = time.perf_counter() - t0
        assert client.get("/health").status_code == 200
        health = (h0, time.perf_counter() - t0)
        for t in threads:
            t.join(30)
    return {"spans": spans, "sent": sent, "done": done, "health": health, "work": work}


# ── 表示 ──────────────────────────────────────────────────────────────────

def main():
    t = trace_react()
    print("■ ReAct: 呼び出しごとのスクラッチパッドの文字数")
    for i, row in enumerate(t["lengths"], 1):
        print(f"  {i} 回目", row, "計", sum(row.values()))
    for step, obs in t["steps"]:
        print("  --", step.replace("\n", " / "), "=>", obs[:60].replace("\n", " "), f"({len(obs)} 字)")
    print("  回答:", t["answer"])
    print("■ ReAct: 想定外の出力")
    for name, c in trace_cases().items():
        print(f"  {name}: {c}")
    print("■ RAG の流れ", trace_rag_flow())
    print("■ チャンク幅 × 重なり")
    for key, v in sweep_chunks().items():
        print(" ", key, {k: round(x, 3) for k, x in v.items()})
    for size in (200, 512):
        print(f"■ top_k (chunk_size={size})")
        for row in sweep_top_k(size):
            print(" ", {k: round(x, 3) for k, x in row.items()})
    print("■ 加点の上限", WEIGHTS)
    for size in (200, 300, 512):
        ranks = boost_ranks(size)
        print(f"  {size}: MRR", [round(x, 3) for x in sweep_weight(size)],
              "上がった", sum(a < b for _, b, a in ranks), "下がった", sum(a > b for _, b, a in ranks))
        print("    ", [(q[:16], b, a) for q, b, a in ranks if a != b])
    print("■ LRU")
    for row in trace_lru():
        print(" ", row)
    print("■ ロック", trace_locks())


if __name__ == "__main__":
    main()
