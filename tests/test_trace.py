"""labs/trace.py(実装まとめの図の元データ)のテスト。API キーも埋め込みモデルも使わない。

文書に載せた数値と、本体の動きが変わったら気付けるようにする。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

pytest.importorskip("pydantic_settings")

from config.settings import settings
from labs import retrieval as R
from labs import trace as T
from labs.eval_set import QA


def test_react_trace_uses_each_observation():
    t = T.trace_react()
    assert len(t["pads"]) == 4
    assert [s.split("Action: ")[1].split("\n")[0] for s, _ in t["steps"]] == [
        "ml_inference", "calculator", "rag_search"]
    assert "128.6 / 50" in t["steps"][1][0]  # 1 回目の観察の値が、2 回目の入力になる
    assert "128.6 万円" in t["answer"] and "2.57 倍" in t["answer"] and "外れ値に鈍感" in t["answer"]
    for pad, row in zip(t["pads"], t["lengths"]):
        assert sum(row.values()) == len(pad)


def test_unexpected_outputs_are_handled():
    c = T.trace_cases()
    assert "存在しません" in c["unknown_tool"]["observation"]
    assert "0 除算" in c["tool_error"]["observation"]
    # stop_sequences が効いても効かなくても、捏造した 99 ではなく本当の計算結果が残る
    assert c["fabricated_stop"]["observation"] == c["fabricated_no_stop"]["observation"] == "42"
    assert "実行していません" in c["truncated_action"]["observation"]
    assert c["no_format"] == {"calls": 1, "observation": None, "answer": "42 です。"}
    assert c["never_ends"]["calls"] == 10 and "最大試行回数" in c["never_ends"]["answer"]


@pytest.mark.parametrize("size", [100, 200, 300, 512, 800])
def test_same_numbers_as_experiment_report(size):
    """本体の HybridRetriever 経由の MRR が、実験 2-1(labs/retrieval.py)の値と一致する。"""
    report = R.evaluate(QA, size)["methods"]
    retriever = T.make_retriever(size)
    assert T.mrr(retriever) == pytest.approx(report["TF-IDF+語一致(本体の式)"]["MRR"])
    with T.with_weight(0.0):
        assert T.mrr(retriever) == pytest.approx(report["文字n-gram TF-IDF"]["MRR"])


def test_rag_flow_counts():
    f = T.trace_rag_flow()
    assert (f["docs"], f["chunks"], f["candidates"], f["top_k"]) == (3, 15, 10, 5)
    by_total = sorted(f["scores"], key=lambda s: -s[2])
    assert f["order"] == [i for i, _, _ in by_total[:5]]


def test_settings_are_restored(monkeypatch):
    monkeypatch.setattr(settings, "top_k", 3)
    with T.default_settings(max_sessions=2):
        assert (settings.top_k, settings.max_sessions) == (5, 2)
    assert settings.top_k == 3


def test_api_traces():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    lru = T.trace_lru()
    assert [r["order"] for r in lru[-2:]] == [["C", "A", "D"], ["A", "D", "B"]]
    assert [r["evicted"] for r in lru] == [[], [], [], [], ["B"], ["C"]]
    assert lru[-1]["turns"]["B"] == 1  # 一度捨てられたので、履歴は残っていない

    spans = T.trace_locks()["spans"]
    first, second = sorted([spans["A-1"], spans["A-2"]])
    assert second[0] >= first[1]                       # 同じセッションは重ならない
    assert spans["B-1"][0] < first[1] and spans["C-1"][0] < first[1]  # 別のセッションは待たない
