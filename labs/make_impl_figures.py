"""実装まとめ(docs/implementation_summary.md)の図を描く。  実行: python -m labs.make_impl_figures

意図: labs/trace.py が本体を実際に走らせて得た記録を、そのまま図にする(手で書いた数値は無い)。
同じ図を日本語版 impl_*.png と英語版 impl_*_en.png の 2 枚ずつ出す。
impl_api_sessions の下段だけは時刻の実測なので、実行のたびに数ミリ秒ずれる。
"""
from __future__ import annotations

import unicodedata

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from labs import trace as T
from labs.make_figures import C, save

BLUE, ORANGE, GREEN, PINK = C[0], C[1], C[2], C[3]
GRAY, INK, SUB = "#9a9a9a", "#222222", "#666666"
SEG_COLORS = {"question": GRAY, "thought": BLUE, "action": ORANGE, "observation": GREEN}

NOTE = {
    "ja": "偽の LLM・偽の埋め込み(文字 n-gram TF-IDF)で本体のコードを走らせた記録。仕組みの可視化であり、実際の Claude + e5 の品質評価ではない。",
    "en": "Recorded by running the real code with a fake LLM and fake embeddings (character n-gram TF-IDF). Shows the mechanism, not the quality of the real Claude + e5.",
}


def finish(fig, name, lang, note=None):
    fig.supxlabel(note or NOTE[lang], fontsize=8, color=SUB)
    save(fig, f"{name}{'' if lang == 'ja' else '_en'}.png")


def wrap(text: str, width: int, max_lines: int) -> str:
    """半角 1・全角 2 と数えて width で折り返す(日本語は空白が無いので、語の途中でも折る)。"""
    lines = []
    for line in text.split("\n"):
        lines.append("")
        used = 0
        for ch in line:
            w = 2 if unicodedata.east_asian_width(ch) in "FWA" else 1
            if used + w > width:
                lines.append("")
                used = 0
            lines[-1] += ch
            used += w
    return "\n".join(lines[:max_lines] + (["…"] if len(lines) > max_lines else []))


# ───────── 1. ReAct ─────────
def fig_react(t, lang):
    ja = lang == "ja"
    n = len(t["pads"])
    fig = plt.figure(figsize=(13, 8))
    grid = fig.add_gridspec(2, n, height_ratios=[1.45, 1])
    outputs = [s for s, _ in t["steps"]] + [t["final"]]
    for i in range(n):
        ax = fig.add_subplot(grid[0, i])
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{i + 1} 回目の LLM 呼び出し" if ja else f"LLM call {i + 1}", fontsize=11, loc="left")
        thought, _, rest = outputs[i].partition("\n")
        last = i == n - 1
        blocks = [("thought", thought), ("question" if last else "action", rest)]
        if not last:
            obs = t["steps"][i][1]
            blocks.append(("observation", f"Observation: {obs}" + (f"\n({len(obs):,} 字)" if ja else f"\n({len(obs):,} chars)")
                           if len(obs) < 100 else
                           "Observation: " + obs[:62].replace("\n", " ") + ("…\n(全 " if ja else "…\n(") +
                           (f"{len(obs):,} 字)" if ja else f"{len(obs):,} chars in total)")))
        for (kind, text), top, height in zip(blocks, (0.98, 0.72, 0.38), (0.22, 0.30, 0.38)):
            if last and kind == "question":
                height = 0.52
            ax.add_patch(Rectangle((0, top - height), 0.025, height, color=INK if last and kind == "question" else SEG_COLORS[kind]))
            ax.text(0.05, top - 0.01, wrap(text, 36, 9), va="top", fontsize=9, color=INK, linespacing=1.4)
    ax = fig.add_subplot(grid[1, :])
    names = {"question": "元の質問", "thought": "Thought", "action": "Action + Input", "observation": "Observation"} if ja else \
            {"question": "Original question", "thought": "Thought", "action": "Action + Input", "observation": "Observation"}
    left = np.zeros(n)
    for seg in T.SEGMENTS:
        v = np.array([row[seg] for row in t["lengths"]])
        ax.barh(range(n), v, left=left, height=0.55, color=SEG_COLORS[seg], edgecolor="white", linewidth=1.5, label=names[seg])
        left += v
    for i, total in enumerate(left):
        ax.text(total + 20, i, f"{int(total):,} 字" if ja else f"{int(total):,} chars", va="center", fontsize=10, color=INK)
    ax.set_yticks(range(n), [f"{i + 1} 回目" if ja else f"Call {i + 1}" for i in range(n)])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, left.max() * 1.1)
    ax.set_xlabel("その呼び出しで LLM に渡したスクラッチパッドの文字数" if ja else "Characters in the scratchpad sent to the LLM on that call")
    ax.set_title("スクラッチパッドは追記だけで伸びる。大半は rag_search の観察" if ja else
                 "The scratchpad only grows by appending; most of it is the rag_search observation", fontsize=11, loc="left")
    ax.legend(loc="center right", fontsize=9)
    q = T.QUESTION if ja else T.QUESTION + "\n(50 man-yen of ad spend: what sales, how many times the spend, and why is MAE easy to use?)"
    fig.suptitle(("質問: " if ja else "Question: ") + q, fontsize=11)
    finish(fig, "impl_react_scratchpad", lang)


# ───────── 2. RAG の流れ ─────────
def _box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec=color, lw=1.8))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=8.6, color=INK, weight="bold", linespacing=1.3)
    ax.text(x + w / 2, y + 0.16, body, ha="center", va="bottom", fontsize=8.6, color=SUB, linespacing=1.35)


def _arrow(ax, a, b):
    ax.annotate("", b, a, arrowprops={"arrowstyle": "-|>", "color": SUB, "lw": 1.3})


def fig_rag_flow(f, lang):
    ja = lang == "ja"
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(13.5, 9), height_ratios=[1.35, 1])
    ax.set(xlim=(-0.05, 15), ylim=(0, 5.2), xticks=[], yticks=[])
    ax.grid(False)
    ax.spines[:].set_visible(False)
    w, h = 2.7, 1.55
    top = [
        ("DocumentLoader\n.load()", f"{f['docs']} 文書\n{f['doc_chars']:,} 字" if ja else f"{f['docs']} documents\n{f['doc_chars']:,} chars"),
        ("RecursiveTextChunker\n.split()", f"{f['chunks']} チャンク\n最長 {f['max_chars']} 字" if ja else f"{f['chunks']} chunks\nlongest {f['max_chars']} chars"),
        ("EmbeddingModel\n.embed_documents()", f"{f['chunks']} × {f['dim']:,} 行列\n(代役の次元数)" if ja else f"{f['chunks']} × {f['dim']:,} matrix\n(stand-in's dimension)"),
        ("FAISSVectorStore\n.add() / .save()", "正規化ベクトルと本文\n(代役は保存しない)" if ja else "unit vectors + text\n(stand-in does not save)"),
    ]
    bottom = [
        ("EmbeddingModel\n.embed_query()", "質問 1 件\n→ ベクトル" if ja else "1 question\n→ vector"),
        ("FAISSVectorStore\n.search()", f"top_k×2 =\n{f['candidates']} 候補" if ja else f"top_k×2 =\n{f['candidates']} candidates"),
        ("HybridRetriever\n._keyword_rerank()", f"加点して並べ替え\n上位 {f['top_k']} 件" if ja else f"add bonus, sort\ntop {f['top_k']}"),
        ("HybridRetriever\n.format_context()", f"文脈テキスト\n{f['context_chars']:,} 字" if ja else f"context text\n{f['context_chars']:,} chars"),
        ("ReActAgent.run()\n→ BaseLLM.chat()", "Observation として追記\n→ 続きを生成" if ja else "appended as Observation\n→ LLM continues"),
    ]
    ax.text(0, 5.05, "索引づくり  RAGPipeline.build_index()" if ja else "Indexing  RAGPipeline.build_index()", fontsize=11, color=BLUE, weight="bold", va="center")
    ax.text(0, 2.05, "検索  RAGPipeline.retrieve()" if ja else "Retrieval  RAGPipeline.retrieve()", fontsize=11, color=ORANGE, weight="bold", va="center")
    ax.text(12.2, 2.05, "生成" if ja else "Generation", fontsize=11, color=GREEN, weight="bold", va="center")
    for i, (title, body) in enumerate(top):
        _box(ax, i * 3.05, 3.2, w, h, title, body, BLUE)
        if i:
            _arrow(ax, (i * 3.05 - 0.35, 3.97), (i * 3.05, 3.97))
    for i, (title, body) in enumerate(bottom):
        _box(ax, i * 3.05, 0.2, w, h, title, body, GREEN if i == 4 else ORANGE)
        if i:
            _arrow(ax, (i * 3.05 - 0.35, 0.97), (i * 3.05, 0.97))
    ax.plot([10.5, 10.5, 5.6, 5.6], [3.2, 2.55, 2.55, 1.95], color=SUB, lw=1.3)
    _arrow(ax, (5.6, 2.1), (5.6, 1.75))
    ax.text(8, 2.65, "索引を参照" if ja else "looks up the index", fontsize=8.6, color=SUB, ha="center")

    ids = [f"#{c}" for c, _, _ in f["scores"]]
    base = np.array([s for _, s, _ in f["scores"]])
    total = np.array([s for _, _, s in f["scores"]])
    x = np.arange(len(ids))
    bx.bar(x, base, 0.55, color=BLUE, label="類似度(代役の TF-IDF)" if ja else "similarity (stand-in TF-IDF)")
    bx.bar(x, total - base, 0.55, bottom=base, color=ORANGE, edgecolor="white", linewidth=1, label="語の一致の加点(最大 0.1)" if ja else "keyword bonus (at most 0.1)")
    bx.set_xticks(x, ids)
    bx.axvline(f["top_k"] - 0.5, color=SUB, lw=1)
    bx.text(f["top_k"] - 0.42, total.max() * 0.7, f"← 上位 {f['top_k']} 件だけを渡す" if ja else f"← only the top {f['top_k']} are passed on", fontsize=9, color=SUB)
    bx.grid(axis="x", visible=False)
    bx.set_xlabel("候補チャンクの番号(類似度の順)" if ja else "Candidate chunk ID (in order of similarity)")
    bx.set_ylabel("スコア" if ja else "Score")
    bx.set_title((f"候補 {len(ids)} 件のスコア: 質問「{T.FLOW_QUERY}」" if ja else
                  f'Scores of the {len(ids)} candidates for "{T.FLOW_QUERY}" (Why is MAE easy to use?)'), fontsize=11, loc="left")
    bx.legend(fontsize=9)
    finish(fig, "impl_rag_flow", lang)


# ───────── 3. パラメータ ─────────
def fig_params(chunk, topk, lang):
    ja = lang == "ja"
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), width_ratios=[1.15, 1, 1])
    ax = axes[0]
    M = np.array([[chunk[s, o]["mrr"] for s in T.SIZES] for o in T.OVERLAPS])
    im = ax.imshow(M, cmap="Blues", vmin=0.6, vmax=1.0, aspect="auto")
    for i, o in enumerate(T.OVERLAPS):
        for j, s in enumerate(T.SIZES):
            c = chunk[s, o]
            ax.text(j, i, f"{c['mrr']:.2f}\n({c['random']:.2f})", ha="center", va="center", fontsize=9,
                    color="white" if c["mrr"] > 0.84 else INK)
    ax.add_patch(Rectangle((T.SIZES.index(512) - 0.48, T.OVERLAPS.index(0.125) - 0.48), 0.96, 0.96, fill=False, ec=ORANGE, lw=2.5))
    ax.set_xticks(range(len(T.SIZES)), T.SIZES)
    ax.set_yticks(range(len(T.OVERLAPS)), [f"{o:.1%}" for o in T.OVERLAPS])
    ax.grid(False)
    ax.set_xlabel("chunk_size(字)" if ja else "chunk_size (characters)")
    ax.set_ylabel("chunk_overlap ÷ chunk_size")
    ax.set_title("MRR(括弧内はランダムの期待値。橙枠=既定値)" if ja else "MRR (random expectation in parentheses; orange = default)", fontsize=10)
    fig.colorbar(im, ax=ax, label="MRR")
    for size, color in ((200, BLUE), (512, ORANGE)):
        k = [r["k"] for r in topk[size]]
        axes[1].plot(k, [r["hit"] for r in topk[size]], "o-", lw=2, color=color, label=f"chunk_size={size}")
        axes[1].plot(k, [r["random"] for r in topk[size]], "--", lw=1.3, color=color, label=f"{size}: ランダム" if ja else f"{size}: random")
        axes[2].plot(k, [r["context"] for r in topk[size]], "o-", lw=2, color=color, label=f"chunk_size={size}")
    axes[1].set(ylim=(0, 1.04), xlabel="top_k", ylabel="hit@top_k")
    axes[1].set_title("top_k を増やしても、当たりはほぼ増えない" if ja else "A larger top_k hardly adds hits", fontsize=10)
    axes[2].set(ylim=(0, None), xlabel="top_k", ylabel="渡す文脈の平均文字数" if ja else "Mean characters of context passed on")
    axes[2].set_title("渡す量は top_k に比例して増える" if ja else "The amount passed on grows in proportion", fontsize=10)
    for a in axes[1:]:
        a.axvline(5, color=GRAY, lw=1)
        a.text(5.08, a.get_ylim()[1] * 0.03, "既定値 5" if ja else "default 5", fontsize=8, color=SUB)
        a.legend(fontsize=8, ncol=2 if a is axes[1] else 1, **({"loc": "center", "bbox_to_anchor": (0.5, 0.7)} if a is axes[1] else {"loc": "upper left"}))
    fig.suptitle("検索のパラメータを振る(文書 3 件・質問 18 問。1 問 = 5.6 ポイント)" if ja else
                 "Sweeping retrieval parameters (3 documents, 18 questions; one question = 5.6 points)")
    finish(fig, "impl_param_sweep", lang)


# ───────── 4. 語の一致の加点 ─────────
def fig_boost(ranks, weights, lang):
    ja = lang == "ja"
    sizes = list(ranks)
    fig, axes = plt.subplots(1, 4, figsize=(16, 6.2), width_ratios=[1, 1, 1, 1.5])
    qs = [q for q, _, _ in ranks[sizes[0]]]
    for ax, size in zip(axes, sizes):
        for i, (_, b, a) in enumerate(ranks[size]):
            if a != b:
                ax.annotate("", (a, i), (b, i), arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 2, "shrinkA": 5, "shrinkB": 0})
            ax.plot(b, i, "o", ms=9, mfc="white", mec=BLUE, mew=1.6, label=("加点なし" if ja else "no bonus") if i == 0 else None)
            ax.plot(a, i, "o", ms=5, color=ORANGE, label=("加点 0.1(本体)" if ja else "bonus 0.1 (this code)") if i == 0 else None)
        ax.set_yticks(range(len(qs)), [q[:20] + ("…" if len(q) > 20 else "") for q in qs] if ax is axes[0] else [], fontsize=8)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlim(0.8, 40)
        ax.set_xticks([1, 2, 5, 10, 30], [1, 2, 5, 10, 30])
        ax.minorticks_off()
        ax.set_xlabel("正解チャンクの順位(1 が最良)" if ja else "Rank of the correct chunk (1 = best)", fontsize=9)
        up, down = sum(a < b for _, b, a in ranks[size]), sum(a > b for _, b, a in ranks[size])
        ax.set_title(f"chunk_size={size}: " + (f"上昇 {up}・下降 {down}" if ja else f"{up} up, {down} down"), fontsize=10)
    axes[0].legend(fontsize=8, loc="lower right")
    ax = axes[3]
    x = np.arange(len(T.WEIGHTS))
    for (size, v), color in zip(weights.items(), (BLUE, GREEN, ORANGE)):
        ax.plot(x, v, "o-", lw=2, color=color, label=f"chunk_size={size}")
    ax.axvline(T.WEIGHTS.index(0.1), color=GRAY, lw=1)
    ax.text(T.WEIGHTS.index(0.1) + 0.08, 0.805, "既定値" if ja else "default", fontsize=8, color=SUB)
    ax.set_xticks(x, T.WEIGHTS)
    ax.set_ylim(0.8, 1.0)
    ax.set_xlabel("加点の上限 MAX_KEYWORD_BONUS(目盛りは等間隔ではない)" if ja else "Bonus cap MAX_KEYWORD_BONUS (ticks are not to scale)", fontsize=9)
    ax.set_ylabel("MRR(縦軸は 0.8 から)" if ja else "MRR (axis starts at 0.8)")
    ax.set_title("加点の強さを変えたときの MRR" if ja else "MRR as the bonus strength changes", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle("語の一致の加点の効果: この代役の埋め込みと 18 問では、順位はほとんど動かない" if ja else
                 "Effect of the keyword bonus: with this stand-in embedding and 18 questions, ranks hardly move")
    finish(fig, "impl_keyword_boost", lang)


# ───────── 5. API ─────────
def fig_api(lru, locks, lang):
    ja = lang == "ja"
    color = {"A": BLUE, "B": ORANGE, "C": GREEN, "D": PINK}
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(11.5, 8.2), height_ratios=[1, 1.05])
    for i, row in enumerate(lru):
        for j, sid in enumerate(row["order"]):
            ax.add_patch(Rectangle((i + 0.06, j + 0.06), 0.88, 0.88, color=color[sid]))
            ax.text(i + 0.5, j + 0.5, f"{sid}  ({row['turns'][sid]})", ha="center", va="center", color="white", fontsize=12, weight="bold")
        for sid in row["evicted"]:
            ax.text(i + 0.5, -0.25, f"× {sid} を破棄" if ja else f"× {sid} evicted", ha="center", va="center", fontsize=10, color=INK)
    n = len(lru)
    ax.set(xlim=(0, n), ylim=(-0.5, 3))
    ax.set_xticks(np.arange(n) + 0.5, [f"{i + 1}: {r['request']}" for i, r in enumerate(lru)])
    ax.set_yticks([0.5, 1.5, 2.5], ["最も古い", "", "最も新しい"] if ja else ["oldest", "", "newest"])
    ax.grid(False)
    ax.set_xlabel("要求の順番: 送ったセッション ID" if ja else "Request order: session ID sent")
    ax.set_title("LRU(max_sessions=3): 括弧内は覚えているターン数。6 で戻った B は、履歴が消えて 1 から" if ja else
                 "LRU (max_sessions=3): turns remembered in parentheses. B returns at 6 with its history gone", fontsize=11, loc="left")

    names = [name for _, name in T.LOCK_REQUESTS]
    for i, name in enumerate(names):
        s, e = locks["spans"][name]
        sent = locks["sent"][name]
        bx.barh(i, s - sent, left=sent, height=0.5, color="white", edgecolor=color[name[0]], hatch="///", linewidth=1)
        bx.barh(i, e - s, left=s, height=0.5, color=color[name[0]])
        if s - sent > 0.1:
            bx.text((sent + s) / 2, i, "session.lock 待ち" if ja else "waiting for session.lock", ha="center", va="center", fontsize=10,
                    color=INK, bbox={"fc": "white", "ec": "none", "pad": 2})
        bx.text((s + e) / 2, i, "agent.run()", ha="center", va="center", fontsize=10, color="white")
    h0, h1 = locks["health"]
    bx.plot((h0 + h1) / 2, len(names), "D", color=INK, ms=8)
    bx.text(h1 + 0.02, len(names), f"{(h1 - h0) * 1000:.0f} ms " + ("で応答" if ja else "to respond"), va="center", fontsize=10, color=INK)
    bx.set_yticks(range(len(names) + 1), [f"/chat {n}" for n in names] + ["/health"])
    bx.invert_yaxis()
    bx.grid(axis="y", visible=False)
    bx.set_xlim(0, None)
    bx.set_xlabel("最初の要求からの秒数(実測)" if ja else "Seconds since the first request (measured)")
    bx.set_title("ロック: 同じセッション(A)は順番待ち、別のセッション(B・C)は並行して進む" if ja else
                 "Locks: the same session (A) queues, other sessions (B, C) run in parallel", fontsize=11, loc="left")
    note = (f"本物の FastAPI アプリに偽の LLM({locks['work']} 秒眠るだけ)をつないで実測。" if ja else
            f"Measured on the real FastAPI app with a fake LLM (which only sleeps {locks['work']} s). ")
    finish(fig, "impl_api_sessions", lang, note + ("実際の応答時間ではない。" if ja else "Not real response times."))


def main():
    react, flow, chunk = T.trace_react(), T.trace_rag_flow(), T.sweep_chunks()
    topk = {s: T.sweep_top_k(s) for s in (200, 512)}
    ranks = {s: T.boost_ranks(s) for s in (200, 300, 512)}
    weights = {s: T.sweep_weight(s) for s in (200, 300, 512)}
    lru, locks = T.trace_lru(), T.trace_locks()
    for lang in ("ja", "en"):
        fig_react(react, lang)
        fig_rag_flow(flow, lang)
        fig_params(chunk, topk, lang)
        fig_boost(ranks, weights, lang)
        fig_api(lru, locks, lang)


if __name__ == "__main__":
    main()
