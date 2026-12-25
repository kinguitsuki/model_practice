"""ml_inference ツール(自作の単回帰)と src/ のテスト。LLM・faiss・埋め込みモデルは不要。"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.tools.ml_inference import MLInferenceTool


def test_prediction_is_close_to_true_line():
    # data/sales_data.csv の真の式は 売上 = 5 + 2.5 × 広告費 + ノイズ。
    # 広告費 50 のとき真の値は 130。学習が収束途中でも ±10 には収まる。
    result = MLInferenceTool().run("50")
    assert result.success
    predicted = float(result.output.split("予測売上:")[1].split("万円")[0])
    assert 120 <= predicted <= 140


def test_rejects_non_numeric_input():
    result = MLInferenceTool().run("abc")
    assert not result.success


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "-1", "1e999"])
def test_rejects_non_finite_and_negative(bad):
    result = MLInferenceTool().run(bad)
    assert not result.success
    assert result.output == ""


ROOT = Path(__file__).resolve().parent.parent


def _run_in(cwd, code):
    return subprocess.run(
        [sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg", "PYTHONPATH": str(ROOT / "src")},
    )


def test_data_is_found_from_any_directory(tmp_path):
    r = _run_in(tmp_path, "from data_loader import load_data; X, y = load_data(); print(X.shape)")
    assert r.stdout.strip() == "(100, 1)", r.stderr


@pytest.mark.parametrize("module", ["train", "evaluate", "visualize"])
def test_importing_scripts_does_not_train(module):
    if module != "train":
        pytest.importorskip({"evaluate": "sklearn", "visualize": "matplotlib"}[module])
    r = _run_in(ROOT, f"import {module}")
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
