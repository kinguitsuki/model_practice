🌐 **English** | [日本語](../implementation_summary.md)

# Implementation Summary — Running the Code and Drawing What Happens Inside

A one-page overview of this repository's implementation. It lists each component's role, inputs/outputs, and parameters,
alongside **figures recorded by actually running the main code**.

> Translator's note: the program's prompts, tool output, and evaluation questions are in Japanese, so they appear in Japanese inside the figures. "万円" (man-yen) means 10,000 yen.

> ⚠️ **The figures and measurements come from running the main code with a fake LLM and fake embeddings. They show how the mechanism behaves; they do not evaluate answer or retrieval quality.**
>
> | Production component | Stand-in here (`labs/trace.py`) | Limits of the stand-in |
> |---|---|---|
> | Claude (`ClaudeLLM`) | `RecordingLLM`: rules that read observations with regular expressions, or fixed text | No intelligence. Says nothing about how well tools are chosen |
> | multilingual-e5 (`EmbeddingModel`) | `TfidfEmbedder`: character n-gram TF-IDF | Does not understand meaning. Its score scale also differs from e5's |
> | FAISS (`FAISSVectorStore`) | `NumpyStore`: inner product with every vector | Saving and loading are not exercised |
>
> Everything else (`ReActAgent`, the three tools, `RAGPipeline`, the splitter, `HybridRetriever`, the FastAPI app) is the real code.

## 1. Modules

| Module | Main classes / functions | Input → output |
|---|---|---|
| `config/settings.py` | `Settings` | Environment variables and `.env` → settings. Error if the overlap is not smaller than the chunk size |
| `rag/document_loader.py` | `DocumentLoader.load()` | File or folder → list of `Document`. In a folder, unreadable files are skipped and kept in `skipped` |
| `rag/chunker.py` | `RecursiveTextChunker.split()` | `Document` → `Chunk` (never longer than `chunk_size` characters) |
| `rag/embedder.py` | `EmbeddingModel` | Text → normalized vector. Adds `query: ` / `passage: ` for E5 models |
| `rag/vector_store.py` | `FAISSVectorStore` | `add()` / `search()` / `save()` / `load()`. Exhaustive inner-product search |
| `rag/keyword.py` | `keyword_bonus()` | Question and text → a bonus from 0 to 0.1 |
| `rag/retriever.py` | `HybridRetriever` | Question → top `top_k` (`Chunk`, score) pairs, and the context text for the LLM |
| `rag/pipeline.py` | `RAGPipeline` | The facade connecting the parts above: `build_index()` and `retrieve()` |
| `llm/base.py`, `llm/claude.py` | `BaseLLM`, `ClaudeLLM` | messages → `LLMResponse` (text, token counts, `stop_reason`) |
| `agent/core/agent.py` | `ReActAgent.run()` | Question → final answer |
| `agent/core/memory.py` | `ConversationMemory` | Question/answer pairs → messages of the last `memory_window` turns |
| `agent/tools/` | `RAGSearchTool`, `CalculatorTool`, `MLInferenceTool` | Text → `ToolResult` (success, output, error) |
| `interfaces/api.py` | `/chat`, `/index/build`, `/session/{id}`, `/health` | HTTP → answer. Manages sessions and locks |
| `interfaces/cli.py` | `build_agent()`, `run_cli()` | Terminal input → answer |
| `src/` | `LinearRegression` | Ad spend → predicted sales (used by `ml_inference`) |

## 2. The ReAct loop (`agent/core/agent.py`)

The LLM does not remember earlier calls. The question, thoughts, actions, and observations are therefore **appended** to one string (the scratchpad), and all of it is sent every time.

![Record of the ReAct loop](../img/impl_react_scratchpad_en.png)

The top row shows each call's output and the tool result; the bottom shows how many characters were sent on that call.

| Call | Question | Thought | Action + Input | Observation | Total |
|---|---|---|---|---|---|
| 1 | 53 | 0 | 0 | 0 | 53 |
| 2 | 53 | 22 | 37 | 90 | 202 |
| 3 | 53 | 54 | 80 | 109 | 296 |
| 4 | 53 | 81 | 127 | 2,239 | 2,500 |

- The first observation, "128.6 man-yen", becomes the second input, "128.6 / 50". If observations were not passed on, these rules could not proceed.
- About 85% of the characters sent on call 4 are a single `rag_search` observation. The longer the loop runs, the more often the same context is resent.
- The system prompt and past conversation are not included in these counts.

### When the LLM produces unexpected output

A fake LLM returning fixed output was used to check how the loop responds (`trace_cases()`).

| LLM output | What the loop does | LLM calls |
|---|---|---|
| Names a non-existent tool, `web_search` | Writes "does not exist. Available: …" as the observation and continues | 2 |
| Asks to calculate `1 / 0` | Writes "Tool error: division by zero" as the observation and continues | 2 |
| Fabricates the observation `99` (stop sequence works) | Output is cut before the fabrication; the tool runs and `42` is written | 2 |
| Same (stop sequence does not work) | The fabricated part is discarded and `42` is written all the same | 2 |
| Hits the output limit in the middle of an Action | Does not run the tool; asks for a rewrite | 2 |
| Ignores the format: "42 です。" ("It is 42.") | Returns it as the final answer | 1 |
| Emits Actions forever | Stops after `max_iterations` (10) and returns a fixed message | 10 |

## 3. RAG (`rag/`)

![RAG flow](../img/impl_rag_flow_en.png)

With the defaults (`chunk_size=512`, `chunk_overlap=64`, `top_k=5`), the 3 documents (5,724 characters) became 15 chunks.
For the question shown, 10 candidates are fetched, a keyword bonus is added, and the top 5 (2,116 characters) are passed to the LLM.

**The bonus only reorders the candidates.** A chunk outside the top `top_k×2` by similarity cannot be recovered, even if every keyword matches.

### 3-1 Chunk size, overlap, and top_k

![Parameter sweep](../img/impl_param_sweep_en.png)

These rows use a 12.5% overlap (the default ratio). "No bonus" equals the TF-IDF column of [Experiment 2-1](experiment-report.md) (checked by a test).

| chunk_size | Chunks | MRR (no bonus) | MRR (this code, bonus 0.1) | Random MRR |
|---|---|---|---|---|
| 100 | 83 | 0.769 | 0.764 | 0.066 |
| 200 | 43 | 0.871 | 0.871 | 0.114 |
| 300 | 26 | 0.861 | 0.886 | 0.153 |
| 512 (default) | 15 | 0.925 | 0.952 | 0.240 |
| 800 | 10 | 0.972 | 0.963 | 0.316 |

- **Overlap**: from 0% to 50%, MRR differed by at most 0.05. With 18 questions, one question can move it by 0.056, so no effect can be claimed. Meanwhile, at 512 characters the text stored in the index grows about 1.9 times, from 5,699 characters at 0% to 10,819 at 50%.
- **top_k** (512 characters): hit@k is 0.944 for k=1–6 and 1.0 at k=7. The context passed on grows from a mean of 494 characters (k=1) to 2,365 (k=5) and 3,316 (k=7). Random ranking also hits 0.51 of the time at k=7.
- **Chunk size**: larger chunks give higher numbers, but the random expectation rises too. "Bigger is better" does not follow.

### 3-2 The keyword bonus

![Effect of the bonus](../img/impl_keyword_boost_en.png)

| chunk_size | Correct chunk moved up | Moved down | MRR (no bonus → 0.1) |
|---|---|---|---|
| 200 | 0 questions | 0 questions | 0.871 → 0.871 |
| 300 | 1 (rank 2 → 1) | 1 (rank 4 → 5) | 0.861 → 0.886 |
| 512 | 1 (rank 2 → 1) | 0 questions | 0.925 → 0.952 |

Only 0–2 of the 18 questions moved, so **the bonus can be called neither effective nor ineffective**. The stand-in TF-IDF itself looks at matching characters, so it overlaps with the bonus.
With e5, which looks at meaning, the effect may differ, and this result cannot be carried over (not verified).
At 512 characters, raising the cap to 1.0 lowered the MRR to 0.897.

## 4. API session management (`interfaces/api.py`)

![Session management](../img/impl_api_sessions_en.png)

- **LRU**: sessions live in an `OrderedDict` and move to the end on each use. Beyond `max_sessions`, the first one (least recently used) is dropped. Using a dropped ID again is not an error; it starts **a new conversation with no history**.
- **Locks**: the second request in the same session waited about 0.37 s for the first to finish (the fake LLM just sleeps 0.4 s). Other sessions and `/health` do not wait.

| Lock | Protects | Scope |
|---|---|---|
| `_sessions_lock` | The list of sessions and its order | One globally, held briefly |
| `_Session.lock` | One conversation's history | One per session, held until the answer is ready |
| `_rag_lock` | RAG initialization and index rebuilds | One globally |
| `EmbeddingModel._lock` | The embedding model (cannot be used concurrently) | One per model, during `encode()` |

A successful `/index/build` clears every session.

## 5. Parameters

"Measured" means there are numbers here or in the [Experiment Report](experiment-report.md); "not measured" means only behavior evident from the code is described.
Reasons for defaults are limited to those written in the repository.

| Name (upper case as an environment variable) | Default | Reason for the default | Effect of changing it |
|---|---|---|---|
| `chunk_size` | 512 characters | Overly long chunks mix in irrelevant content (`knowledge_base/rag_explained.md`). No measurement supports 512 specifically | **Measured**: at 100, MRR is about 0.1–0.2 lower. Larger chunks also pass on more text |
| `chunk_overlap` | 64 characters | Prevents context from being cut at boundaries (same file) | **Measured**: MRR differs by no more than one question's worth. The index grows |
| `top_k` | 5 | Not stated | **Measured**: characters passed on grow almost proportionally. The candidate count follows as `top_k×2` |
| `MAX_KEYWORD_BONUS` (constant) | 0.1 | Adding per match would outweigh similarity differences, so a capped ratio is used (`rag/keyword.py`) | **Measured**: little difference from 0.05 to 0.5. Worse at 1.0 with 512 characters |
| `embedding_model` | `intfloat/multilingual-e5-base` | Lightweight, with Japanese and multilingual support (`config/settings.py`) | The index must be rebuilt; an index from another model is rejected on load. Quality not measured |
| `max_iterations` | 10 | Prevents infinite loops | **Measured**: an LLM that never finishes is stopped after 10. If small, multi-step questions end early |
| `memory_window` | 10 turns | Limits token count (`agent/core/memory.py`) | A larger value sends a longer conversation every time. Not measured |
| `max_tokens` | 4096 | Not stated | If small, output is cut more often. A cut-off Action is not run |
| `claude_model` | `claude-sonnet-5-6` | Labeled "standard" in `.env.example` | Changes quality, cost, and speed. Not measured |
| `max_sessions` | 100 | Not stated | **Measured** (with 3): beyond it, history is lost starting from the least recently used |
| Calculator limits (constants) | 1,000-character expression, 10,000-bit integers, factorial of 1,000 | Prevents short expressions such as `9**9**9` from hanging | Beyond them, an error is raised before calculating |
| Linear regression `lr` / `epochs` | 1e-4 / 5,000 | About one third of the divergence boundary, 3.24×10⁻⁴ | **Measured**: Part 1 of the [Experiment Report](experiment-report.md) |

## 6. Design decisions

| Decision | Reason |
|---|---|
| No framework | To understand each stage by writing it ([Architecture](architecture.md)) |
| Append to the scratchpad, never overwrite | To keep the original question and past observations |
| Save history as a pair, after the answer | So that a failed LLM call does not leave an orphan question |
| Block fabricated observations twice: stop sequence, then discarding | So that only tool results are used even if the LLM ignores the stop sequence |
| The calculator runs only allowed operations, without `eval()` | To prevent arbitrary code execution |
| Store the index as `npy` and `json`, not pickle | So that opening a tampered file cannot run code |
| Import heavy libraries only when used | So that tests run without faiss, anthropic, or the embedding model |
| `/chat` is not `async` | So that a synchronous LLM call does not block the whole server |
| `/index/build` accepts only paths under the knowledge base | So that arbitrary server files cannot be read through the index |

## 7. Known limitations

**Scope of evaluation**

- Answer quality and retrieval accuracy with Claude and e5 have not been measured. The evaluation has only 3 documents and 18 questions, so no statistical conclusions can be drawn.
- The FAISS path (including save and load) is not exercised by the figures here. `tests/test_rag.py` has separate tests.

**Implementation** (confirmed by reading and running the code)

- `ConversationMemory` keeps only the last `memory_window` turns and discards anything older (with `max_window=2`, after 500 turns it both holds and sends 4 messages). Discarded turns are not summarized.
- `memory_window` limits only past conversation. There is no character limit on how far the scratchpad grows within one question.
- `top_k`, `max_iterations`, and `memory_window` accept only integers of 1 or more; anything else raises `ValueError` (including `retrieve(top_k=0)`). There is no upper bound, so overly large values are not stopped.
- Keyword matching counts only ASCII alphanumerics, kana, and kanji. "R²" becomes `r`, so it cannot be told apart from "R". The iteration mark "々" is also ignored.
- The calculator does not accept `^` or thousands separators (`1,000`). The error is returned to the LLM as an observation.
- Sessions exist only in memory and disappear on restart. The API has no authentication.
- The sales-prediction regression has not converged (b = 1.80; the exact solution is 7.15). Its prediction for an ad spend of 50 is 128.6.

## 8. Correspondence with papers

Bibliographic details and the scope of verification are in [Reference Papers](papers.md). The papers' experiments have not been reproduced.

| Paper | Implementation | What is covered here |
|---|---|---|
| ReAct (Yao et al., 2022) | `agent/core/agent.py` | The thought → action → observation loop, using a prompt and regular expressions |
| RAG (Lewis et al., 2020) | `rag/pipeline.py`, `agent/tools/rag_search.py` | Only passes retrieved text to the LLM as context. Neither retriever nor generator is trained |
| E5 (Wang et al., 2022) | `rag/embedder.py` | Uses a pretrained model. Only the `query:` / `passage:` prefixes are implemented |
| FAISS (Johnson et al., 2017) | `rag/vector_store.py` | Uses `IndexFlatIP` (exhaustive) on the CPU. No approximate search or GPU |
| BM25 (Robertson & Zaragoza, 2009), RRF (Cormack et al., 2009) | `labs/retrieval.py` | For comparison in the lab. Not used by the main retrieval |

The main code's "similarity + keyword match ratio × 0.1" is a simple homemade formula with no corresponding paper.

## 9. Reproducing

```bash
pip install -r requirements-dev.txt
python -m labs.trace               # print the measurements in this document
python -m labs.make_impl_figures   # redraw docs/img/impl_*.png (Japanese and English)
pytest tests/test_trace.py         # check the records and the match with Experiment 2-1
```

No API key, embedding model, or faiss is needed. Settings are fixed to their defaults while measuring, so your local `.env` has no influence.
Redrawing in the same environment produced identical images except for `impl_api_sessions*.png`; that figure uses measured times, which vary by a few milliseconds each run.
