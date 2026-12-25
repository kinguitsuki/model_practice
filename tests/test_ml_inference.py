"""ml_inference ツール(自作の単回帰)のテスト。numpy / pandas だけで動く。"""
import sys
from pathlib import Path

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
