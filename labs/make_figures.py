"""実験結果を docs/img/*.png に描き出す。  実行: python -m labs.make_figures

意図: 数字の表だけでは掴みにくい「なぜそうなるか」を、図で見て理解する(学習用)。
色は色覚多様性に配慮した Okabe-Ito 配色。日本語フォントは環境にあるものを自動選択する。
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from labs import linreg as L  # noqa: E402
from labs import retrieval as R  # noqa: E402
from labs.eval_set import QA  # noqa: E402

OUT = ROOT / "docs" / "img"
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

for name in ["Yu Gothic", "Meiryo", "BIZ UDGothic", "Noto Sans CJK JP", "IPAexGothic", "TakaoGothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({"axes.unicode_minus": False, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("saved", name)


def data():
    d = pd.read_csv(ROOT / "data" / "sales_data.csv")
    return d.ad_budget.values, d.sales.values


# ───────── 線形回帰 ─────────
def fig_lr_sweep(x, y):
    lc = L.critical_lr(x)
    cases = [(1e-5, C[5]), (1e-4, C[0]), (lc * 0.95, C[2]), (lc * 1.05, C[1])]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for lr, col in cases:
        t = L.gd(x, y, lr, 300 if lr > lc else 5000)
        lab = f"lr={lr:.2e}" + ("  ← 発散" if lr > lc else "")
        ax.plot(np.arange(len(t.loss)) + 1, np.maximum(t.loss, 1e-3), color=col, label=lab, lw=2)
    ax.axhline(mse_opt(x, y), color="gray", ls="--", lw=1, label="厳密解の損失(下限)")
    ax.set_yscale("log"); ax.set_xscale("log"); ax.set_ylim(50, 1e12)
    ax.set_xlabel("更新回数(対数軸)"); ax.set_ylabel("MSE(対数軸)")
    ax.set_title(f"学習率と収束:  発散の境目は 2/λmax = {lc:.2e}")
    ax.legend(); save(fig, "linreg_lr_sweep.png")


def mse_opt(x, y):
    w, b = L.closed_form(x, y)
    return L.mse(w, b, x, y)


def fig_surface(x, y):
    """損失の等高線に、元の x と標準化した x の勾配降下の軌跡を重ねる。"""
    xs, mu, sd = L.standardize(x)
    w0, b0 = L.closed_form(x, y)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, xx, title in [(axes[0], x, f"元の広告費(条件数 κ={L.condition_number(x):,.0f})"),
                           (axes[1], xs, f"標準化した広告費(κ={L.condition_number(xs):.0f})")]:
        wopt, bopt = L.closed_form(xx, y)
        W = np.linspace(wopt - (3 if xx is x else 130), wopt + (3 if xx is x else 130), 200)
        B = np.linspace(bopt - (40 if xx is x else 110), bopt + (40 if xx is x else 110), 200)
        Z = np.array([[L.mse(w, b, xx, y) for w in W] for b in B])
        ax.contourf(W, B, np.log10(Z), levels=22, cmap="Blues_r", alpha=0.9)
        lc = L.critical_lr(xx)
        t = L.gd(xx, y, lc * 0.9, 60)
        ax.plot(t.path[:, 0], t.path[:, 1], "o-", color=C[1], ms=3, lw=1.2, label=f"勾配降下 60 回(lr=0.9×限界)")
        ax.plot(wopt, bopt, "*", color="gold", ms=16, mec="k", label="厳密解")
        ax.plot(0, 0, "ks", ms=6, label="開始点 (0,0)")
        ax.set_xlabel("w(傾き)"); ax.set_ylabel("b(切片)"); ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("損失の地形: 谷が細長い(左)と、同じ歩幅でも b がほとんど動かない", y=1.0)
    save(fig, "linreg_loss_surface.png")


def fig_optimizers(x, y):
    """条件が悪い(元の広告費)問題で、GD・Momentum・Adam・標準化+GD を比べる。"""
    wo, bo = L.closed_form(x, y)
    xs, mu, sd = L.standardize(x)
    steps = 3000
    lc = L.critical_lr(x)
    runs = [(L.gd(x, y, lc * 0.9, steps), C[0], x), (L.momentum(x, y, 2e-4, steps), C[2], x),
            (L.adam(x, y, 0.5, steps), C[1], x), (L.gd(xs, y, 0.3, steps), C[3], xs)]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for t, col, xx in runs:
        p = t.path
        if xx is xs:  # 標準化空間の (w,b) を元の尺度に戻して同じ土俵で比べる
            p = np.array([L.unstandardize_params(a, b, mu, sd) for a, b in p])
        d = np.maximum(np.sqrt(((p - [wo, bo]) ** 2).sum(1)), 1e-9)
        name = t.name + (" +標準化(x を平均0・分散1に)" if xx is xs else "")
        axes[0].plot(d, color=col, lw=2, label=name)
        axes[1].plot(p[:, 0], p[:, 1], color=col, lw=1.2, label=name)
    axes[0].set_yscale("log"); axes[0].set_xscale("symlog", linthresh=10); axes[0].set_xlim(0, steps); axes[0].set_xlabel("更新回数"); axes[0].set_ylabel("厳密解までの距離(対数軸)")
    axes[0].set_title("収束の速さ"); axes[0].legend(fontsize=8)
    axes[1].plot(wo, bo, "*", color="gold", ms=16, mec="k", label="厳密解")
    axes[1].set_xlim(-0.3, 5); axes[1].set_ylim(-3, 25)
    axes[1].set_xlabel("w"); axes[1].set_ylabel("b"); axes[1].set_title("パラメータ空間での軌跡(元の尺度)"); axes[1].legend(fontsize=8)
    fig.suptitle("条件の悪い問題(κ≈10,900)での最適化手法の比較: 3,000 回の更新")
    save(fig, "linreg_optimizers.png")


def fig_fit_residuals(x, y):
    w, b = L.closed_form(x, y)
    res = y - (w * x + b)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    xx = np.linspace(x.min(), x.max(), 100)
    axes[0].scatter(x, y, s=14, color=C[0], alpha=0.7, label="データ")
    axes[0].plot(xx, w * xx + b, color=C[1], lw=2, label=f"厳密解 y={w:.2f}x+{b:.2f}")
    axes[0].plot(xx, 2.5 * xx + 5, "k--", lw=1, label="真の式 y=2.5x+5")
    sd = res.std(); axes[0].fill_between(xx, w * xx + b - 2 * sd, w * xx + b + 2 * sd, color=C[1], alpha=0.12, label="±2σ")
    axes[0].set_xlabel("広告費"); axes[0].set_ylabel("売上"); axes[0].legend(fontsize=8); axes[0].set_title("あてはめ")
    axes[1].scatter(w * x + b, res, s=14, color=C[2]); axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xlabel("予測値"); axes[1].set_ylabel("残差"); axes[1].set_title("残差プロット(形が出なければ良い)")
    axes[2].hist(res, bins=18, color=C[3], alpha=0.85, density=True)
    g = np.linspace(res.min(), res.max(), 100)
    axes[2].plot(g, np.exp(-(g - res.mean()) ** 2 / (2 * sd**2)) / (sd * np.sqrt(2 * np.pi)), color="k", lw=1.5, label="正規分布")
    axes[2].set_xlabel("残差"); axes[2].set_title(f"残差の分布 (σ={sd:.1f}, 作った値は 10)"); axes[2].legend(fontsize=8)
    save(fig, "linreg_fit_residuals.png")


def fig_learning_curves(x, y):
    sizes = [3, 5, 8, 12, 20, 30, 50, 70]
    tr, va = L.learning_curve(x, y, sizes)
    deg = list(range(1, 10))
    ptr, pva = L.poly_overfit(x, y, deg)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(sizes, tr, "o-", color=C[0], label="学習データでの誤差")
    axes[0].plot(sizes, va, "o-", color=C[1], label="検証データでの誤差")
    axes[0].axhline(mse_opt(x, y), color="gray", ls="--", lw=1, label=f"全データ厳密解の MSE ≈ {mse_opt(x, y):.0f}(このデータの実際のノイズ)")
    axes[0].set_xlabel("学習データ数"); axes[0].set_ylabel("MSE"); axes[0].set_title("学習曲線: データを増やすと両者がノイズの水準に近づく"); axes[0].legend(fontsize=8)
    axes[1].plot(deg, ptr, "o-", color=C[0], label="学習データ(15 件)")
    axes[1].plot(deg, pva, "o-", color=C[1], label="検証データ")
    axes[1].set_yscale("log"); axes[1].set_xlabel("多項式の次数"); axes[1].set_ylabel("MSE(対数軸)")
    axes[1].set_title("過学習: 次数を上げると学習誤差だけ下がる"); axes[1].legend(fontsize=8)
    save(fig, "linreg_learning_curves.png")


# ───────── RAG ─────────
SIZES = [100, 200, 300, 512, 800, 1500]


def fig_chunk_sweep():
    res = {s: R.evaluate(QA, s) for s in SIZES}
    methods = R.METHODS + ["ランダム(基準)"]
    cols = dict(zip(methods, [C[0], C[2], C[1], C[3], "gray"]))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, key in zip(axes[:2], ["hit@1", "MRR"]):
        for m in methods:
            ax.plot(SIZES, [res[s]["methods"][m][key] for s in SIZES], "o-" if m != "ランダム(基準)" else "--",
                    color=cols[m], label=m, lw=2 if m != "ランダム(基準)" else 1.3)
        ax.set_xscale("log"); ax.set_xticks(SIZES); ax.set_xticklabels(SIZES)
        ax.set_xlabel("チャンクの最大文字数"); ax.set_ylabel(key); ax.set_ylim(0, 1.03)
        ax.set_title(f"{key}(18 問)")
    axes[0].legend(fontsize=8, loc="lower right")
    ax = axes[2]
    ax.plot([res[s]["avg_chars"] for s in SIZES], [res[s]["methods"]["BM25"]["hit@3"] for s in SIZES], "o-", color=C[0], label="BM25 hit@3")
    ax.plot([res[s]["avg_chars"] for s in SIZES], [res[s]["methods"]["ランダム(基準)"]["hit@3"] for s in SIZES], "--", color="gray", label="ランダム hit@3")
    for s in SIZES:
        ax.annotate(f"{res[s]['n_chunks']}個", (res[s]["avg_chars"], res[s]["methods"]["BM25"]["hit@3"]), textcoords="offset points", xytext=(4, -12), fontsize=8)
    ax.set_xlabel("1 チャンクの平均文字数(= LLM に渡す量の目安)"); ax.set_ylabel("hit@3"); ax.set_ylim(0, 1.05)
    ax.set_title("大きいチャンクは当たりやすいが、運でも当たる"); ax.legend(fontsize=8)
    fig.suptitle("チャンク幅 × 検索方式(文書 3 件・質問 18 問の小さな評価)")
    save(fig, "rag_chunk_sweep.png")
    return res


def fig_embedding_map():
    chunks = R.load_chunks(200)
    texts = [c.content for c in chunks]
    t = R.CharNgramTfidf(texts)
    qv = np.vstack([t.embed_query(q) for q, _ in QA])
    mu = t.matrix.mean(0)  # チャンクだけで主成分を決め、質問は同じ座標に射影する
    U, S, Vt = np.linalg.svd(t.matrix - mu, full_matrices=False)
    P = np.vstack([t.matrix, qv]) @ Vt[:2].T - mu @ Vt[:2].T
    n = len(chunks)
    srcs = sorted({Path(c.metadata["source"]).stem for c in chunks})
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for s, col in zip(srcs, [C[0], C[1], C[2]]):
        idx = [i for i, c in enumerate(chunks) if Path(c.metadata["source"]).stem == s]
        ax.scatter(P[idx, 0], P[idx, 1], s=45, color=col, alpha=0.8, label=f"文書: {s}")
    ax.scatter(P[n:, 0], P[n:, 1], marker="*", s=150, color="gold", edgecolors="k", linewidths=0.6, label="質問")
    for i, (q, ph) in enumerate(QA):
        g = sorted(R.gold_chunks(chunks, ph))
        if g:
            ax.plot([P[n + i, 0], P[g[0], 0]], [P[n + i, 1], P[g[0], 1]], color="gray", lw=0.6, alpha=0.6)
    ax.set_xlabel("第 1 主成分"); ax.set_ylabel("第 2 主成分")
    ax.set_title("チャンクと質問の 2 次元地図(文字 n-gram TF-IDF を SVD で圧縮)\n灰色の線 = 質問と正解チャンク(短い質問は座標が偏りやすく、距離は当たり外れの目安にしかならない)", fontsize=10)
    ax.legend(fontsize=8); save(fig, "rag_embedding_map.png")


def fig_heatmap():
    chunks = R.load_chunks(300)
    texts = [c.content for c in chunks]
    t = R.CharNgramTfidf(texts)
    S = np.vstack([t.scores(q) for q, _ in QA])
    fig, ax = plt.subplots(figsize=(11, 6.5))
    im = ax.imshow(S, aspect="auto", cmap="viridis")
    for i, (q, ph) in enumerate(QA):
        for j in R.gold_chunks(chunks, ph):
            ax.plot(j, i, "s", mfc="none", mec="white", ms=9, mew=1.6)
        top = int(np.argmax(S[i]))
        ax.plot(top, i, "x", color="red", ms=7)
    ax.set_yticks(range(len(QA))); ax.set_yticklabels([q[:22] for q, _ in QA], fontsize=7)
    ax.set_xticks(range(len(chunks))); ax.set_xticklabels([f"{Path(c.metadata['source']).stem[:3]}{i}" for i, c in enumerate(chunks)], fontsize=7, rotation=90)
    ax.grid(False); fig.colorbar(im, label="コサイン類似度")
    ax.set_title("質問 × チャンクの類似度(□=正解チャンク、×=1 位に選ばれたチャンク。□と×が重なれば当たり)", fontsize=10)
    save(fig, "rag_similarity_heatmap.png")


def fig_method_bars(res):
    s = 512
    ms = R.METHODS + ["ランダム(基準)"]
    keys = ["hit@1", "hit@3", "hit@5", "MRR"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.16
    for i, m in enumerate(ms):
        v = [res[s]["methods"][m][k] for k in keys]
        ax.bar(np.arange(4) + (i - 2) * w, v, w, label=m, color=[C[0], C[2], C[1], C[3], "lightgray"][i])
    ax.set_xticks(range(4)); ax.set_xticklabels(keys); ax.set_ylim(0, 1.05)
    ax.set_title(f"検索方式の比較(本体の既定値 chunk_size=512・チャンク {res[s]['n_chunks']} 個)")
    ax.legend(fontsize=8, ncol=2, loc="lower right"); save(fig, "rag_method_bars.png")


def main():
    x, y = data()
    fig_lr_sweep(x, y); fig_surface(x, y); fig_optimizers(x, y)
    fig_fit_residuals(x, y); fig_learning_curves(x, y)
    res = fig_chunk_sweep(); fig_embedding_map(); fig_heatmap(); fig_method_bars(res)


if __name__ == "__main__":
    main()
