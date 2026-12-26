🌐 **English** | [日本語](../ロジック説明書.md)

# Logic Explained

Detailed explanations of the algorithm and design decisions of each component.

---

## 1. RAG pipeline

### 1-1. Text splitting (RecursiveTextChunker)

**File**: [rag/chunker.py](../../rag/chunker.py)

#### Algorithm

```
Recursive text splitting

Input: the full text
Output: a list of chunks of 512 characters or fewer

Steps:
1. If the text is chunk_size (512) or shorter → return it as is
2. Look for a preferred split character: \n\n → \n → 。 → . → whitespace → ''
3. split() on the character found
4. When a chunk would exceed chunk_size, save it and carry over the overlap
   (if that would exceed the limit, the overlap is what gets shortened)
5. If a single piece is still too large, recurse with the next separator
```

#### Why recursive splitting instead of fixed-width

Fixed-width splitting (mechanically cutting by character count) cuts in the middle of paragraphs.
Recursive splitting prefers semantic units in the order "paragraph → sentence → word",
which improves the embedding model's accuracy.

#### What the overlap means

```
Chunk A: [...first half of the text...][last 64 characters]
Chunk B: [last 64 characters][...second half of the text...]
              ↑─ overlap ─↑
```

This is so that context across chunk boundaries is not lost.
Even if a sentence like "X is Y. Therefore Z ..." is split,
"is Y. Therefore Z ..." is contained in both chunks.

---

### 1-2. Embedding generation (EmbeddingModel)

**File**: [rag/embedder.py](../../rag/embedder.py)

#### Why the E5 model is used

`intfloat/multilingual-e5-base` is good in the following respects:
- **Multilingual**: handles mixed Japanese and English text
- **High-quality similarity**: semantically close documents get high scores
- **Appropriate size**: 768 dimensions, roughly 1GB (exact size not verified), so it runs locally

#### query / passage prefixes

The E5 model uses prefixes during training to distinguish the purpose:

```python
# Search query (short question)
"query: RAGとは何ですか？"

# Document chunk (long explanatory text)
"passage: RAGとはRetrieval-Augmented Generationの略で..."
```

This lets high similarity be computed even when the question and the answer differ in writing style (asymmetric search).

#### Computing cosine similarity

```python
# L2-normalize the vectors (make their length = 1)
normalize_embeddings=True

# After normalization, inner product = cosine similarity
# cos(θ) = A·B / (|A||B|) = A·B   (since |A|=|B|=1)
```

FAISS's `IndexFlatIP` searches by inner product, so feeding it normalized vectors
gives a cosine-similarity search.

---

### 1-3. Hybrid search (HybridRetriever)

**File**: [rag/retriever.py](../../rag/retriever.py)

#### Two-stage scoring

```
Step 1: Semantic search with FAISS → fetch top_k × 2 results
Step 2: Add to the score by keyword match → select the top top_k

Final score = cosine similarity + (fraction of the query's tokens contained in the chunk × 0.1)
```

Tokens are words for alphanumeric text and character bigrams for Japanese (「検索拡張」 → 検索, 索拡, 拡張) (`rag/keyword.py`).
Japanese is not separated by spaces, so splitting on whitespace would turn a whole sentence into one word that never matches.
Because one sentence yields many bigrams, the bonus is based on the fraction rather than the count, and is capped at 0.1.

#### Why semantic search alone is not enough

| Situation                                | Semantic only | Hybrid |
|------------------------------------------|---------------|-------------|
| For the question "What is FAISS", "Pinecone" ranks high | Scores high because it is semantically close | Demoted because the keyword does not match |
| Searching for the technical term "R² score" | Retrieves surrounding context | Promoted if the term matches as a token (note: `tokenize` turns "R²" into `r`, so it cannot be told apart from "R") |

---

## 2. ReAct agent

### 2-1. Main loop

**File**: [agent/core/agent.py](../../agent/core/agent.py)

#### Flow of one iteration

```
[1] Send the scratchpad (thoughts + observations so far) to the LLM
      ↓
[2] The LLM generates "Thought / Action / Action Input"
      ↓
[3] Parse Action and Action Input with regular expressions
      ↓ (there is no Action, or "Final Answer:" is written before it)
      → end the loop and return the answer
      ↓ (there is an Action)
[4] Discard any text written after the Action
      ↓
[5] Get the corresponding tool from the ToolRegistry and run it
      ↓
[6] Append the result to the scratchpad as "Observation: ..."
      ↓
[7] Return to 1
```

#### Structure of the scratchpad

```
The user's question

Thought: I need to search for RAG
Action: rag_search
Action Input: RAG 仕組み 概要
Observation: 【参考資料1】RAGとは...

Thought: I have enough information
Final Answer: RAG is ...
```

Each time, the LLM receives this entire scratchpad and generates the continuation.

#### What is passed to the LLM every time

```python
messages = history + [{"role": "user", "content": scratchpad}]
```

- `history`: the conversation up to the previous turn (pairs of question and final answer). It does not change during the loop
- `scratchpad`: this question + the thoughts, actions, and observations so far. It is **appended to, not overwritten**

The LLM does not remember previous calls, so if either is omitted, it has to write the continuation without knowing "the original question" or "the first observation".

#### Preventing fabricated Observations

The LLM sometimes writes everything through `Observation:` and `Final Answer:` in one go without waiting for the tool's result. This is prevented in two layers.

1. Pass `stop_sequences=["\nObservation:"]` so that generation stops when the LLM starts writing an Observation
2. If `Action` is written before `Final Answer`, always run the tool and discard the text written after it

---

### 2-2. Prompt design

#### Caching the system prompt

```python
# llm/claude.py
"system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
```

When the same system prompt is reused over multiple turns,
adding `cache_control: ephemeral` makes Anthropic keep a cache,
which can cut token cost by up to 90% (valid for about 5 minutes).

#### Regular-expression parsing

```python
# Action: tool name (the start of a line takes priority, to tell it apart from a mere mention in a sentence)
re.compile(r"^[ \t]*Action:", re.MULTILINE)

# Extract "Action Input:" (also handles input spanning multiple lines)
re.compile(
    r"Action Input:[ \t]*([\s\S]*?)(?=\n[ \t]*(?:Thought|Action|Final Answer|Observation):|$)"
)
```

`[\s\S]*?` is a minimal match of any characters including newlines.
It takes everything until the next ReAct keyword appears at the start of a line as the Action Input.

---

### 2-3. Safe execution of tools

**File**: [agent/tools/base.py](../../agent/tools/base.py)

```python
def safe_run(self, tool_input: str) -> ToolResult:
    try:
        return self.run(tool_input)
    except Exception as exc:
        return ToolResult(success=False, output="", error=str(exc))
```

Even if a tool raises an exception, `safe_run` catches it and converts it into a `ToolResult`.
The error can be passed to the LLM as an Observation
without the agent loop being interrupted by the exception.

---

### 2-4. The calculator's AST sandbox

**File**: [agent/tools/calculator.py](../../agent/tools/calculator.py)

**Why `eval()` is not used**

```python
# Dangerous: eval() can execute arbitrary code
eval("__import__('os').system('rm -rf /')")  # this gets executed

# Safe: walk the AST and evaluate only allowed operators
```

AST (abstract syntax tree) parsing allows only the four arithmetic operations and math functions,
using a whitelist approach. `import`, function definitions, and the like are rejected.

Some expressions are short but never finish computing, such as `9**9**9`. For powers, factorials, permutations, and combinations,
the number of digits is estimated **before computing**, and anything over about 3,000 digits is rejected.

---

## 3. Conversation memory

**File**: [agent/core/memory.py](../../agent/core/memory.py)

### Sliding window

```python
# Keep only the most recent max_window × 2 messages (the oldest are dropped)
self._history = deque(maxlen=window * 2)
```

The default is 10 turns (user × 10 + assistant × 10 = 20 messages).
Old turns are dropped as new ones are added, so the stored amount does not grow in a long conversation. The scratchpad within a single question has no length cap.

### How an agent can have long-term memory

This project implements only short-term memory,
but to give it long-term memory, use the RAG mechanism:

1. After a conversation, write the important information to `knowledge_base/`
2. Rebuild the index
3. In the next conversation, "past memory" can be referenced through RAG search

---

## 4. Configuration management

**File**: [config/settings.py](../../config/settings.py)

```python
class Settings(BaseSettings):
    anthropic_api_key: str = ""
    # ...

    model_config = SettingsConfigDict(env_file=".env")
```

`pydantic-settings` resolves settings with the priority **environment variables > `.env` > default values** (if the same item is in both, the environment variable wins).
Thanks to type annotations, a wrong setting such as `CHUNK_SIZE=abc` can be detected at startup.
`TOP_K`, `MAX_ITERATIONS`, and `MEMORY_WINDOW` accept only integers of 1 or more; `0` or a negative number is an error at startup.

---

## 5. How to extend the knowledge base

Documents in any supported format can be added.

```bash
# 1. Place the document
cp your_document.pdf knowledge_base/

# 2. Rebuild the index
python main.py --mode build-index

# 3. Ask a question
python main.py
# → "You: Tell me about the contents of your_document"
```

Supported formats:
- `.md` / `.txt` — text documents
- `.pdf` — PDF (parsed with pypdf)
- `.csv` — tabular data (stringified with pandas)
