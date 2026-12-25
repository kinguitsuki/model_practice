🌐 **English** | [日本語](../実験レポート.md)

# Experiment Report — Understanding Linear-Regression Optimization and RAG Retrieval by "Measuring" Them

A record of checking the main code (`src/`, `rag/`) **with numbers and figures**. The code is in `labs/` and the figures are in `docs/img/`.

```bash
pip install -r requirements-dev.txt
python -m labs.make_figures     # regenerate docs/img/*.png
pytest tests/test_labs.py       # check that the numbers behind the figures match theory
```

---
## Part 1. Linear regression: why is it sensitive to the learning rate and slow to converge?

The data is `sales = 5 + 2.5×ad_spend + noise` (100 samples). The exact solution (normal equation) is **w = 2.454, b = 7.151**.

### 1-1 The divergence boundary can be computed

The MSE is a quadratic function, so the Hessian `H = [[2·E[x²], 2·E[x]], [2·E[x], 2]]` is determined,
and gradient descent converges only when **lr < 2/λmax(H)**. For this data the boundary is **3.24×10⁻⁴**.

![Learning rate and convergence](../img/linreg_lr_sweep.png)

- lr = 3.08e-4 (0.95× the boundary) converges, and 3.40e-4 (1.05×) blows up (confirmed in the tests).
- The recommended lr = 1e-4 in the main README is about one third of the boundary, on the safe side.

### 1-2 The cause of slow convergence is that "the valley is elongated"

The condition number κ = λmax/λmin is **about 10,900**. The loss valley is extremely elongated, so w fits quickly but b barely moves.
If you standardize the ad spend (mean 0, variance 1), κ = 1, and the same method converges in a few dozen iterations.

![Loss landscape](../img/linreg_loss_surface.png)

> Measured: after training with lr=1e-4 for 5,000 iterations, b is 1.80 (exact solution 7.15). **This is what the "before convergence" noted in the main README actually is.**

### 1-3 Momentum and Adam

![Comparison of optimizers](../img/linreg_optimizers.png)

Momentum updates with `v = β·v + g` (a decayed cumulative sum of past gradients). Unlike the exponential moving average `v = β·v + (1-β)·g`,
with β=0.9, v grows to at most 10 times g when gradients keep pointing in the same direction.

After 3,000 updates, the distance to the exact solution is about 4.3 for GD, about 0.23 for Momentum (lr=2e-4), and Adam (lr=0.5) matches it in about 1,000 iterations.
Standardization + GD matches in about 30 iterations (**an example where preparing the input works better than changing the method**).

### 1-4 Fit, residuals, learning curves, and over-fitting

![Fit and residuals](../img/linreg_fit_residuals.png)
![Learning curves and over-fitting](../img/linreg_learning_curves.png)

- If the shape of the residuals shows no bias, that is a rough sign that "a straight line is enough" (the rightmost panel overlays a normal distribution on the residual distribution; against the noise σ=10 used when generating the data, the measured σ is shown in the figure's title).
- As the training data grows, the gap between training error and validation error shrinks.
- Fitting a high-degree polynomial with only 15 samples lowers the training error but makes the **validation error worse by orders of magnitude**.
  The validation error at degree 9 **also varies greatly with the random seed**, so it cannot be summed up in a single value. Over the 50 seeds 0–49 (each an average of 50 runs),
  the median is 4.6×10⁷ and the range is 2.7×10⁵ to 2.2×10¹⁰ (the figure uses seed 0, which gives 5.5×10⁶). For degree 1, the median was 94 and the range 87–105.

---
## Part 2. RAG: how do chunk size and retrieval method change retrieval accuracy?

Evaluated on **18 questions** hand-written from the 3 documents in `knowledge_base/` (`labs/eval_set.py`).
A hit = a "chunk that contains the answer phrase verbatim" is in the top k results (hit@k); MRR is a metric that is higher the closer to rank 1 the hit is.

> ⚠️ **The "dense" retriever here is a character n-gram TF-IDF, not an embedding model that understands meaning (such as multilingual-e5).**
> The comparison against the production e5 + FAISS has not been done. Also, 18 questions is small, and a single question moves the result by 5.6 points.

### 2-1 Effect of chunk size (the biggest caveat: even random ranking gets hits)

![Chunk size × method](../img/rag_chunk_sweep.png)

| chunk_size | Number of chunks | BM25 MRR | TF-IDF MRR | Random MRR |
|---|---|---|---|---|
| 100 | 83 | 0.771 | 0.769 | 0.066 |
| 200 | 43 | 0.896 | 0.871 | 0.114 |
| 300 | 26 | 0.878 | 0.861 | 0.153 |
| 512 (main default) | 15 | 0.898 | 0.925 | 0.240 |
| 800 | 10 | 0.963 | 0.972 | 0.316 |

> The table in the first version was measured while a bug in the splitter let **chunks over the limit slip in** (up to 389 characters with chunk_size=100).
> The table and figure above were re-measured after fixing it so that every chunk fits within the limit.

At 100, the MRR was about 0.1 lower than at the other sizes. The difference between 200 and 300 (0.01–0.02 in MRR) cannot be called meaningful with 18 questions.
Going to 512 or larger raises the numbers, but **because the documents are small (11 KB in total), merely reducing the number of chunks makes hits more likely even if you do nothing** (the dotted line in the right-hand figure).
Larger chunks also increase the amount passed to the LLM. From this result, you cannot say that "bigger is better".

Results of sweeping the overlap, top_k, and bonus strength are in section 3 of the [Implementation Summary](implementation_summary.md).

### 2-2 Comparison of retrieval methods

![Comparison of methods](../img/rag_method_bars.png)

The differences between methods (BM25 / TF-IDF / RRF / the main code's formula) are 0.83–0.94 in hit@1 at chunk_size=512 (**two questions' worth out of 18**), and in this small evaluation **no ranking can be established**.
"The main code's formula" adds "the fraction of the question's tokens (words for alphanumeric text, character bigrams for Japanese) that appear in the chunk × 0.1" to the similarity.
The question that every method missed at rank 1 was "How many sales data records are there in total?" (the answer is "Number of samples: 100"). "Which RAG searches again when the quality of the retrieved context is poor?" was answered correctly only by the main code's formula, and "What does HyDE create before searching?" was missed by BM25 and RRF. This shows the limitation of lexical-match-based methods: they cannot retrieve when the vocabulary does not match.

### 2-3 Similarity between questions and chunks

![Similarity heatmap](../img/rag_similarity_heatmap.png)

□ marks the correct chunk and × marks the chunk selected at rank 1. If they overlap, it is a hit. In this figure (chunk_size=300), four rows were missed ("The paper that proposed ReAct…", "When R² is high…", "The sales data…", and "The Reflection pattern's…"), and there the × is in a different place.

![2D map](../img/rag_embedding_map.png)

You can see the chunks cluster by document (blue = agent, orange = linear regression, green = RAG).

---
## What has not been done (the honest scope)

- Retrieval evaluation with semantic embeddings (e5) and evaluation of answer quality by an LLM have not been done.
- The evaluation set is 18 questions and 3 documents. No statistical conclusions can be drawn.
- The linear regression deals only with synthetic data (noise N(0,10)).
