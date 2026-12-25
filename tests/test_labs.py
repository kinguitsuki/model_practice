"""labs/(実験室)のテスト。numpy / pandas だけで動く。

「図の元になる数字が、理論どおりか」を確かめる: 発散の境目・厳密解・BM25・RRF・基準線など。
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from labs import linreg as L
from labs import retrieval as R
from labs.eval_set import QA


@pytest.fixture(scope="module")
def xy():
    d = pd.read_csv(Path(__file__).parent.parent / "data" / "sales_data.csv")
    return d.ad_budget.values, d.sales.values


# ── 線形回帰 ──
def test_gradient_matches_numerical(xy):
    x, y = xy
    w, b, h = 1.3, 4.0, 1e-6
    num = [(L.mse(w + h, b, x, y) - L.mse(w - h, b, x, y)) / (2 * h),
           (L.mse(w, b + h, x, y) - L.mse(w, b - h, x, y)) / (2 * h)]
    assert np.allclose(L.grad(w, b, x, y), num, rtol=1e-5)


def test_closed_form_is_the_minimum(xy):
    x, y = xy
    w, b = L.closed_form(x, y)
    assert np.allclose(L.grad(w, b, x, y), 0, atol=1e-6)
    assert L.mse(w, b, x, y) < L.mse(w + 0.01, b, x, y)


def test_gd_converges_below_critical_lr_and_diverges_above(xy):
    x, y = xy
    lc = L.critical_lr(x)
    assert L.gd(x, y, lc * 0.9, 2000).loss[-1] < L.gd(x, y, lc * 0.9, 2000).loss[0]
    assert L.gd(x, y, lc * 1.05, 400).loss[-1] > 1e10  # 境目を少し超えると爆発する


def test_standardization_fixes_conditioning(xy):
    x, _ = xy
    assert L.condition_number(x) > 1000
    assert L.condition_number(L.standardize(x)[0]) == pytest.approx(1.0, abs=1e-9)


def test_unstandardize_roundtrip(xy):
    x, y = xy
    xs, mu, sd = L.standardize(x)
    w_s, b_s = L.closed_form(xs, y)
    w, b = L.unstandardize_params(w_s, b_s, mu, sd)
    assert (w, b) == pytest.approx(L.closed_form(x, y), rel=1e-9)


def test_adam_beats_plain_gd_on_ill_conditioned_problem(xy):
    x, y = xy
    wo, bo = L.closed_form(x, y)
    d = lambda t: np.hypot(t.final[0] - wo, t.final[1] - bo)  # noqa: E731
    assert d(L.adam(x, y, 0.5, 3000)) < 0.01 * d(L.gd(x, y, L.critical_lr(x) * 0.9, 3000))


def test_learning_curve_gap_shrinks_with_more_data(xy):
    x, y = xy
    tr, va = L.learning_curve(x, y, [5, 60])
    assert (va[0] - tr[0]) > (va[1] - tr[1])


def test_polynomial_overfits_small_data(xy):
    x, y = xy
    tr, va = L.poly_overfit(x, y, [1, 9])
    assert tr[1] < tr[0] and va[1] > 10 * va[0]


# ── 検索 ──
def test_tokenize_mixes_ascii_words_and_japanese_bigrams():
    assert R.tokenize("FAISS で検索") == ["faiss", "で検", "検索"]
    assert R.tokenize("検索拡張") == ["検索", "索拡", "拡張"]


def test_bm25_ranks_exact_term_first():
    docs = ["猫が好き", "犬と散歩", "IndexFlatIP は内積の索引"]
    assert R.rank_of(R.BM25(docs).scores("IndexFlatIP"))[0] == 2


def test_tfidf_finds_overlapping_text():
    docs = ["勾配降下法で学習する", "ベクトル検索を行う", "天気は晴れ"]
    assert R.rank_of(R.CharNgramTfidf(docs).scores("勾配降下"))[0] == 0


def test_rrf_prefers_items_ranked_high_by_both():
    assert R.rrf([[0, 1, 2], [1, 0, 2]])[:2] == [0, 1]
    assert R.rrf([[2, 0, 1], [2, 1, 0]])[0] == 2


def test_random_baseline_matches_closed_form_and_bounds():
    assert R.random_baseline(6, 1, 1)[0] == pytest.approx(1 / 6)
    assert R.random_baseline(10, 1, 3)[0] == pytest.approx(0.3)
    assert R.random_baseline(10, 10, 1)[0] == pytest.approx(1.0)


def test_every_gold_phrase_exists_in_knowledge_base():
    chunks = R.load_chunks(512)
    for q, phrase in QA:
        assert R.gold_chunks(chunks, phrase), f"正解の句が見つからない: {phrase}"


def test_retrieval_beats_random_by_wide_margin():
    r = R.evaluate(QA, 512)["methods"]
    for m in R.METHODS:
        assert r[m]["MRR"] > r["ランダム(基準)"]["MRR"] + 0.4


@pytest.mark.parametrize("size", [100, 200, 300, 512, 800, 1500])
def test_chunks_respect_the_size_being_compared(size):
    """上限を超えるチャンクが混ざると、チャンク幅の比較そのものが成り立たない。"""
    assert max(len(c.content) for c in R.load_chunks(size)) <= size


def test_labs_need_only_numpy_and_pandas():
    code = (
        "import sys\n"
        "for m in ('pydantic', 'pydantic_settings', 'faiss', 'anthropic', 'sentence_transformers'):\n"
        "    sys.modules[m] = None\n"  # import すると ImportError になる
        "import labs.linreg, labs.retrieval\n"
        "labs.retrieval.load_chunks(512)\n"
    )
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_momentum_velocity_is_an_accumulation_not_an_average(xy):
    """v = β·v + g。1 歩目の更新量は GD と同じ(指数移動平均なら 0.1 倍になる)。"""
    x, y = xy
    assert np.allclose(L.momentum(x, y, 1e-5, 1).path[1], L.gd(x, y, 1e-5, 1).path[1])
