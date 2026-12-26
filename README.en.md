🌐 **English** | [日本語](README.md)

# model_practice — A from-scratch linear regression + RAG + ReAct agent

A project for learning everything from the basics of machine learning (a from-scratch linear regression)
through RAG (retrieval-augmented generation) and a ReAct agent,
**by implementing it yourself without relying on frameworks**.

```
Question ──▶ ReAct agent ──┬─▶ rag_search   … semantic search over the knowledge base (RAG)
          (repeat: think → pick  ├─▶ calculator   … calculation
           a tool → see the result) └─▶ ml_inference … predict sales with the from-scratch linear regression
                  │
                  └─▶ An LLM (Anthropic Claude) produces each step's decision and the final answer
```

## Structure

| Directory | Contents |
|---|---|
| `src/` | From-scratch linear regression (gradient descent, NumPy only). Training, evaluation, visualization |
| `rag/` | Document loading → recursive chunking → embeddings (multilingual-e5) → FAISS → hybrid search |
| `agent/` | ReAct loop, conversation memory, tools (RAG search, calculator, sales prediction) |
| `llm/` | Abstract LLM interface + a Claude implementation (can be swapped for another LLM) |
| `interfaces/` | CLI and REST API (FastAPI) |
| `knowledge_base/` | What RAG searches (sample documents) |
| `docs/` | Design documents and study guides (Japanese; English translations in [`docs/en/`](docs/en/)) |
| `tests/` | Tests with pytest |
| `labs/` | **The lab.** Measures and plots linear-regression optimization and RAG retrieval (→ [Experiment Report](docs/en/experiment-report.md)) |
| `notes/` | Study notes (the big picture of LLMs, a glossary). [Index](notes/en/README.md) |

## Usage

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in ANTHROPIC_API_KEY (the model name can be changed with CLAUDE_MODEL)

python main.py --mode build-index   # index knowledge_base/
python main.py                      # chat mode
python main.py --mode api           # REST API (http://127.0.0.1:8000, reachable only from this PC)
```

For detailed steps, see the [Setup Guide](docs/en/setup-guide.md).

## The from-scratch linear regression (`src/`)

A simple regression that predicts sales from ad spend. `data/sales_data.csv` is synthetic data (100 samples)
generated from `sales = 5 + 2.5 × ad_spend + noise`.

- When "ad spend 50" is fed to the trained model, the prediction was about 128.6 (130 with the true formula).
- Because the learning rate is small, the loss is still decreasing after 5,000 epochs (before convergence).
  It is left as is, as material for practicing adjusting the learning rate and the number of epochs.

## Seeing it in figures (from the Experiment Report)

| Linear regression: learning rate and the divergence boundary | Linear regression: loss landscape (the valley is elongated) |
|---|---|
| ![](docs/img/linreg_lr_sweep.png) | ![](docs/img/linreg_loss_surface.png) |

| RAG: chunk size × retrieval method | RAG: question × chunk similarity |
|---|---|
| ![](docs/img/rag_chunk_sweep.png) | ![](docs/img/rag_similarity_heatmap.png) |

What was learned (for details and limitations, see the [Experiment Report](docs/en/experiment-report.md)):

- The upper limit of the learning rate at which gradient descent converges is 2/λmax, which is 3.24×10⁻⁴ for this data. With the raw ad spend the condition number is about 10,900, and b does not converge even after 5,000 iterations. If standardized, it converges in a few dozen iterations.
- Shrinking chunks to 100 characters lowers the retrieval numbers (BM25 MRR 0.771, versus 0.898 at the default 512 characters), and enlarging them raises the numbers. However, **because the documents are small, hits become more likely even if you do nothing**. They must be read alongside the random baseline.
- The differences between retrieval methods (BM25, character n-gram TF-IDF, RRF) amount to one or two questions in the 18-question evaluation, and no ranking can be established. Evaluation with semantic embeddings (e5) has not been done.

For the correspondence with papers, see [Reference Papers](docs/en/papers.md).

## Seeing the inner workings (from the Implementation Summary)

| ReAct: the scratchpad growing with each call | API: session LRU and locks |
|---|---|
| ![](docs/img/impl_react_scratchpad_en.png) | ![](docs/img/impl_api_sessions_en.png) |

Recorded by running the main code with a fake LLM and fake embeddings (this does not evaluate answer or retrieval quality).
The RAG flow, parameter table, and known limitations are in the [Implementation Summary](docs/en/implementation_summary.md).

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

`tests/test_labs.py` checks that the numbers in the lab match theory (it needs only pytest, NumPy, and pandas).
The other tests also need pydantic-settings, and `tests/test_api.py` and the API part of `tests/test_trace.py` additionally need fastapi and httpx (they are skipped if these are missing).
Apart from the tests that use faiss (`TestFAISSVectorStore`), the tests run even without faiss, anthropic, or the embedding model
(heavy libraries are designed to be loaded only when used).

## Documentation

(Documents under `docs/en/` are English translations of the Japanese originals in `docs/`.)

| Document | Contents |
|---|---|
| [Implementation Summary](docs/en/implementation_summary.md) | Every component's inputs/outputs, parameters, measured figures, and known limitations on one page |
| [Setup Guide](docs/en/setup-guide.md) | Environment setup and startup |
| [Architecture Design Document](docs/en/architecture.md) | Overall structure and design decisions |
| [RAG Configuration and Data Registration Guide](docs/en/rag-guide.md) | How RAG works and how to register documents |
| [Logic Explained](docs/en/logic-explained.md) | Explanations of the main logic |
| [System Study Guide](docs/en/system-study-guide.md) | Code-level study material |
| [Experiment Report](docs/en/experiment-report.md) | A record of measuring and plotting optimization and retrieval |
| [Reference Papers](docs/en/papers.md) | Papers corresponding to each component (bibliographic details checked) |

## Limitations and what is not verified

**Not verified yet**

- **Answer quality with a real LLM**: the tests and experiments run with a fake LLM. Quality, cost, and speed with the Claude API have not been measured.
- **Retrieval accuracy with semantic embeddings (multilingual-e5)**: only BM25 and TF-IDF were measured. The evaluation has 3 documents and 18 questions, so no statistical conclusions can be drawn.
- **FAISS on the development machine**: on the Windows 11 PC used for development, the application control policy blocks the faiss DLL.
  The 2 tests in `TestFAISSVectorStore` therefore fail on that PC, and the end-to-end path through FAISS (build the index → ask a question) has not been checked.
  Those 2 tests run on GitHub Actions (Ubuntu), where faiss is installed.

**Implementation limits**

- Conversation memory keeps only the last `MEMORY_WINDOW` turns and discards older ones without summarizing them.
- The scratchpad that grows within one question has no character limit (the number of iterations is capped by `MAX_ITERATIONS`).
- API sessions exist only in memory and disappear on restart.

For the other limitations, see [section 7 of the Implementation Summary](docs/en/implementation_summary.md#7-known-limitations).

## Notes

- This is a project for learning. It is not intended for production use.
- The REST API has no authentication. By default it accepts connections only from your own PC (you can change this with `--host`, but do not expose it publicly).
- Write the API key in `.env` and do not include it in a public repository (already in `.gitignore`).
