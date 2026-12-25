import ast
import math
import operator
from typing import Union

from .base import BaseTool, ToolResult

# 許可する演算子のホワイトリスト (任意コード実行を防ぐ)
_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

Number = Union[int, float]

# 計算量の上限。Python の整数は桁数に制限がなく、9**9**9 のような短い式で止まってしまう。
# 計算してからでは遅いので、整数が大きくなりうる演算は「実行前に」桁数を見積もって弾く。
_MAX_EXPR_CHARS = 1_000
_MAX_BITS = 10_000            # 整数の大きさ(約 3,000 桁。Python の文字列変換の上限 4,300 桁より小さい)
_MAX_FACTORIAL_ARG = 1_000    # 1000! は 2,568 桁


def _check_bits(bits: int) -> None:
    if bits > _MAX_BITS:
        raise ValueError(f"数が大きすぎます (上限: 約 {int(_MAX_BITS * math.log10(2)):,} 桁)")


def _safe_pow(base: Number, exp: Number) -> Number:
    if isinstance(base, int) and isinstance(exp, int) and exp > 0 and abs(base) > 1:
        _check_bits(base.bit_length() * exp)
    return base ** exp


def _safe_factorial(n: Number) -> int:
    if n > _MAX_FACTORIAL_ARG:
        raise ValueError(f"factorial の引数は {_MAX_FACTORIAL_ARG:,} までです")
    return math.factorial(n)


def _safe_perm(n: int, k: int | None = None) -> int:
    if k is None:
        return _safe_factorial(n)
    _check_bits(n.bit_length() * min(n, k))
    return math.perm(n, k)


def _safe_comb(n: int, k: int) -> int:
    _check_bits(n.bit_length() * min(k, n - k))
    return math.comb(n, k)


_SAFE_OPS[ast.Pow] = _safe_pow

_SAFE_MATH = {
    name: fn
    for name, fn in vars(math).items()
    if callable(fn) and not name.startswith("_")
}
_SAFE_MATH.update(factorial=_safe_factorial, perm=_safe_perm, comb=_safe_comb)


class CalculatorTool(BaseTool):
    """数式を安全に評価する計算ツール。

    eval() は使わず AST を手動でウォークするため、
    任意コード実行の脆弱性がない。計算が終わらなくなる式は上限で弾く。

    例: "2 + 3 * 4", "sqrt(2)", "10 ** 2 / 4", "log(100, 10)"
    """

    name = "calculator"
    description = (
        "数学的な計算を行います。"
        "例: '2 + 3 * 4'、'sqrt(16)'、'log(100, 10)'、'10 ** 2'"
    )

    def run(self, tool_input: str) -> ToolResult:
        try:
            result = self._safe_eval(tool_input.strip())
            return ToolResult(success=True, output=str(result))
        except ZeroDivisionError:
            return ToolResult(success=False, output="", error="0 除算エラー")
        except Exception as exc:
            return ToolResult(success=False, output="", error=f"計算エラー: {exc}")

    # ── プライベート ──────────────────────────────────────────

    def _safe_eval(self, expr: str) -> Number:
        if len(expr) > _MAX_EXPR_CHARS:
            raise ValueError(f"式が長すぎます (上限: {_MAX_EXPR_CHARS:,} 文字)")
        tree = ast.parse(expr, mode="eval")
        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.expr) -> Number:
        value = self._compute(node)
        # 途中の値も含めて、整数・小数以外(複素数など)と巨大な整数を弾く
        if not isinstance(value, (int, float)):
            raise ValueError(f"数値ではありません: {type(value).__name__}")
        if isinstance(value, int):
            _check_bits(value.bit_length())
        return value

    def _compute(self, node: ast.expr):
        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.BinOp):
            op_fn = _SAFE_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"未対応の演算子: {type(node.op).__name__}")
            return op_fn(self._eval_node(node.left), self._eval_node(node.right))

        if isinstance(node, ast.UnaryOp):
            op_fn = _SAFE_OPS.get(type(node.op))
            if op_fn is None:
                raise ValueError(f"未対応の単項演算子: {type(node.op).__name__}")
            return op_fn(self._eval_node(node.operand))

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("メソッド呼び出しは許可されていません")
            fn = _SAFE_MATH.get(node.func.id)
            if fn is None:
                raise ValueError(f"未対応の関数: {node.func.id}")
            if node.keywords:
                raise ValueError("キーワード引数は使えません")
            args = [self._eval_node(a) for a in node.args]
            return fn(*args)

        raise ValueError(f"未対応の式の種類: {type(node).__name__}")
