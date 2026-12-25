"""線形回帰(y = w·x + b)の最適化を調べるための部品。numpy だけで動く。

意図: src/model.py の勾配降下法が「なぜ学習率に敏感か」「なぜ収束が遅いか」を
      数式と実測の両方で確かめる。
ポイント:
  - MSE(w, b) のヘッセ行列は H = [[2·E[x²], 2·E[x]], [2·E[x], 2]]。
    勾配降下法は lr < 2/λ_max(H) のときだけ収束する(これが「発散の境目」)。
  - 条件数 κ = λ_max/λ_min が大きいと、谷が細長くなり、収束が遅い。
    x を標準化(平均0・分散1)すると κ が劇的に下がる。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ── 基本の量 ──────────────────────────────────────────────────────────────
def mse(w: float, b: float, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((w * x + b - y) ** 2))


def grad(w: float, b: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """MSE の勾配 [∂/∂w, ∂/∂b]。src/model.py と同じ式。"""
    r = w * x + b - y
    return np.array([2 * np.mean(r * x), 2 * np.mean(r)])


def hessian(x: np.ndarray) -> np.ndarray:
    """MSE のヘッセ行列。w, b に依存しない(MSE は二次関数のため)。"""
    return np.array([[2 * np.mean(x * x), 2 * np.mean(x)], [2 * np.mean(x), 2.0]])


def critical_lr(x: np.ndarray) -> float:
    """勾配降下法が収束する学習率の上限 2/λ_max。これを超えると発散する。"""
    return float(2.0 / np.linalg.eigvalsh(hessian(x)).max())


def condition_number(x: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(hessian(x))
    return float(ev.max() / ev.min())


def closed_form(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """正規方程式で厳密解 (w, b) を求める。勾配降下法の到達点の比較基準になる。"""
    A = np.column_stack([x, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(sol[0]), float(sol[1])


def standardize(x: np.ndarray) -> tuple[np.ndarray, float, float]:
    mu, sd = float(x.mean()), float(x.std())
    return (x - mu) / sd, mu, sd


def unstandardize_params(w_s: float, b_s: float, mu: float, sd: float) -> tuple[float, float]:
    """標準化した x で学習した (w_s, b_s) を、元の x の尺度の (w, b) に戻す。"""
    return w_s / sd, b_s - w_s * mu / sd


# ── 最適化(軌跡を全部記録する) ────────────────────────────────────────────
@dataclass
class Trace:
    name: str
    path: np.ndarray  # (steps+1, 2) の [w, b]
    loss: np.ndarray  # (steps+1,)

    @property
    def final(self) -> tuple[float, float]:
        return float(self.path[-1, 0]), float(self.path[-1, 1])


def _run(name, x, y, steps, update, w0=0.0, b0=0.0) -> Trace:
    p = np.array([w0, b0], dtype=float)
    path, loss = [p.copy()], [mse(p[0], p[1], x, y)]
    state: dict = {}
    for t in range(1, steps + 1):
        g = grad(p[0], p[1], x, y)
        p = p - update(g, t, state)
        path.append(p.copy())
        l = mse(p[0], p[1], x, y)
        loss.append(l if np.isfinite(l) else np.inf)
        if not np.isfinite(l) or l > 1e30:  # 発散したら打ち切る
            break
    return Trace(name, np.array(path), np.array(loss))


def gd(x, y, lr, steps, **kw) -> Trace:
    """素の勾配降下法。"""
    return _run(f"GD (lr={lr:g})", x, y, steps, lambda g, t, s: lr * g, **kw)


def momentum(x, y, lr, steps, beta=0.9, **kw) -> Trace:
    """Momentum: 速度 v = β·v + g (過去の勾配の減衰つき累積和)を使う。谷底方向に加速する。

    指数移動平均 v = β·v + (1-β)·g とは違い、(1-β) を掛けない。同じ向きの勾配が続くと
    v は g の 1/(1-β) 倍(β=0.9 で 10 倍)まで育つので、実効的な学習率もその分大きい。"""

    def upd(g, t, s):
        s["v"] = beta * s.get("v", 0.0) + g
        return lr * s["v"]

    return _run(f"Momentum (lr={lr:g}, β={beta})", x, y, steps, upd, **kw)


def adam(x, y, lr, steps, b1=0.9, b2=0.999, eps=1e-8, **kw) -> Trace:
    """Adam (Kingma & Ba, 2014; arXiv:1412.6980)。勾配の 1 次・2 次モーメントで
    パラメータごとに歩幅を自動調整する。バイアス補正つき。"""

    def upd(g, t, s):
        s["m"] = b1 * s.get("m", 0.0) + (1 - b1) * g
        s["v"] = b2 * s.get("v", 0.0) + (1 - b2) * g * g
        mh = s["m"] / (1 - b1**t)
        vh = s["v"] / (1 - b2**t)
        return lr * mh / (np.sqrt(vh) + eps)

    return _run(f"Adam (lr={lr:g})", x, y, steps, upd, **kw)


# ── 学習曲線・過学習 ──────────────────────────────────────────────────────
def learning_curve(x, y, sizes, n_repeat=30, val_frac=0.3, seed=0):
    """学習データ数 n を増やしたときの train / val の MSE(厳密解で学習)。"""
    rng = np.random.default_rng(seed)
    tr_m, va_m = [], []
    for n in sizes:
        trs, vas = [], []
        for _ in range(n_repeat):
            idx = rng.permutation(len(x))
            n_val = int(len(x) * val_frac)
            va, pool = idx[:n_val], idx[n_val:]
            tr = pool[:n]
            w, b = closed_form(x[tr], y[tr])
            trs.append(mse(w, b, x[tr], y[tr]))
            vas.append(mse(w, b, x[va], y[va]))
        tr_m.append(np.mean(trs))
        va_m.append(np.mean(vas))
    return np.array(tr_m), np.array(va_m)


def poly_overfit(x, y, degrees, n_train=15, n_repeat=50, val_frac=0.3, seed=0):
    """多項式の次数を上げたときの train / val MSE。少数データでは過学習する。"""
    rng = np.random.default_rng(seed)
    xs, _, _ = standardize(x)  # 高次で数値が壊れないよう標準化
    tr_m, va_m = [], []
    for d in degrees:
        trs, vas = [], []
        for _ in range(n_repeat):
            idx = rng.permutation(len(xs))
            n_val = int(len(xs) * val_frac)
            va, pool = idx[:n_val], idx[n_val:]
            tr = pool[:n_train]
            coef = np.polyfit(xs[tr], y[tr], d)
            trs.append(np.mean((np.polyval(coef, xs[tr]) - y[tr]) ** 2))
            vas.append(np.mean((np.polyval(coef, xs[va]) - y[va]) ** 2))
        tr_m.append(np.mean(trs))
        va_m.append(np.mean(vas))
    return np.array(tr_m), np.array(va_m)
