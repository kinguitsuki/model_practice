# model_practice — a from-scratch linear regression, RAG, and ReAct agent, plus measured experiments

> Japanese documentation is primary: [README.md](README.md). This page is an English summary.

A learning project built without frameworks: gradient-descent linear regression in NumPy → a RAG pipeline (recursive chunking, multilingual-e5 embeddings, FAISS, hybrid rerank) → a ReAct agent with tools (RAG search, calculator, the regression model) on Claude.

## What is new: `labs/` — measure it, then draw it

The lab does not just run the code; it checks it against theory and plots the result ([full report, Japanese](docs/実験レポート.md)).

### Linear regression: why is it so sensitive to the learning rate?

| Finding | Evidence |
|---|---|
| Gradient descent converges only if `lr < 2/λmax(H)`. For this dataset the limit is **3.24×10⁻⁴**; 0.95× converges, 1.05× diverges | ![lr sweep](docs/img/linreg_lr_sweep.png) |
| The loss valley is extremely narrow: condition number κ ≈ **10,900**. After 5,000 epochs at lr=1e-4, `b` is still 1.80 (exact: 7.15) — this is the "not converged yet" noted in the original README. Standardizing x gives κ = 1 | ![surface](docs/img/linreg_loss_surface.png) |
| On the ill-conditioned problem Adam (lr 0.5) matches the exact solution in ≈1,000 steps; plain GD is still far away after 3,000; standardized GD needs ≈30 steps — *fixing the input beats changing the optimizer* | ![optimizers](docs/img/linreg_optimizers.png) |
| Learning curves and over-fitting (15 samples, degree-9 polynomial: validation MSE ≈ 5×10⁶) | ![curves](docs/img/linreg_learning_curves.png) |

### RAG retrieval: chunk size × method (18 hand-written questions over 3 documents)

![chunk sweep](docs/img/rag_chunk_sweep.png)
![similarity heatmap](docs/img/rag_similarity_heatmap.png)

- Larger chunks raise hit@k and MRR — **but the corpus is tiny (11 KB), so fewer chunks make a random ranking look good too.** The random baseline (dashed) is plotted next to every curve; "bigger is better" is not a valid conclusion from this data.
- BM25, character-n-gram TF-IDF, RRF fusion, and the repository's own keyword-rerank formula differ by about one question out of 18 — **no ranking among them can be claimed.**
- ⚠️ The "dense" retriever here is a **character n-gram TF-IDF**, not a semantic embedding model; comparison with multilingual-e5 was **not** done, and no LLM answer-quality evaluation was done.

## Papers

[docs/papers.md](docs/papers.md): RAG (Lewis 2020), ReAct (Yao 2022), E5 (Wang 2022), Sentence-BERT, FAISS, BM25 (Robertson & Zaragoza 2009), RRF (Cormack et al. 2009), Lost in the Middle (Liu 2023), Adam (Kingma & Ba 2014), an LLM-agent survey. Bibliographic details were checked on arXiv / DOI pages (Google Scholar blocked automated access and was not circumvented); paper contents were not read in full.

## Tests

```bash
pip install -r requirements-dev.txt && pytest     # 41 tests; the 2 FAISS tests need faiss-cpu
```
`tests/test_labs.py` (15 tests) checks the numbers behind the figures against theory (numerical gradient, closed form, divergence threshold, conditioning, BM25/RRF, random-baseline formula).
