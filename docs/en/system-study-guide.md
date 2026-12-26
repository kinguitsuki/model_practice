🌐 **English** | [日本語](../システム学習ガイド.md)

# System Study Guide — Fully Understanding the Internal Structure

This document is a study resource that explains, at the code level and in depth,
what this system does and how it works.

> Translator's notes: "万円" (man-yen) means 10,000 yen; ad spend and sales in the sample data are in these units (e.g., 50 man-yen = ¥500,000). Prompts and tool output in the actual program are in Japanese; in the transcripts below they are translated for readability, while code is left as in the original.

---

## Table of contents

1. [The whole system in one sentence](#1-the-whole-system-in-one-sentence)
2. [Order of data flow (overall flow)](#2-order-of-data-flow-overall-flow)
3. [RAG — How knowledge is retrieved](#3-rag--how-knowledge-is-retrieved)
   - 3-1. Document loading
   - 3-2. Text splitting (chunking)
   - 3-3. Embedding vectors
   - 3-4. FAISS vector DB
   - 3-5. Hybrid search
4. [The ReAct agent — How it thinks and acts](#4-the-react-agent--how-it-thinks-and-acts)
   - 4-1. What is ReAct
   - 4-2. Prompt design
   - 4-3. Detailed code walkthrough of the loop
   - 4-4. Text parsing
5. [Tools — the agent's "hands and feet"](#5-tools--the-agents-hands-and-feet)
6. [Conversation memory — How context is retained](#6-conversation-memory--how-context-is-retained)
7. [LLM layer — Communicating with Claude](#7-llm-layer--communicating-with-claude)
8. [Configuration management](#8-configuration-management)
9. [Dependency diagram of the components](#9-dependency-diagram-of-the-components)
10. [An actual execution trace (from question to answer)](#10-an-actual-execution-trace-from-question-to-answer)

---

## 1. The whole system in one sentence

> **"A system that receives the user's question, has an LLM think, uses external tools (knowledge search, calculation, ML inference) when needed, and finally returns an answer."**

Three major technologies are combined:

| Technology | Role | Responsible files |
|------|------|-------------|
| **RAG** | Pulls relevant knowledge from documents | Under `rag/` |
| **ReAct** | Solves problems in a "think → act → observe" loop | `agent/core/agent.py` |
| **Claude API** | The AI model that actually understands and generates language | `llm/claude.py` |

---

## 2. Order of data flow (overall flow)

### At startup (index build phase)

```
Documents in knowledge_base/
        ↓  DocumentLoader.load()
    Document objects
        ↓  RecursiveTextChunker.split()
    Chunk objects (split every 512 characters)
        ↓  EmbeddingModel.embed_documents()
    numpy array (each chunk converted to a 768-dimensional vector)
        ↓  FAISSVectorStore.add()
    FAISS index (a data structure for fast search)
        ↓  .save()
    Persisted to the vector_store/ directory
```

### At question time (inference phase)

```
The user's question string
        ↓  interfaces/cli.py → agent.run()
    Get the past conversation from ConversationMemory
        ↓  ReActAgent.run()  ← the ReAct loop starts here
    Send to the LLM with "please think"
        ↓  Claude generates Thought / Action / Action Input
    Parse the text → extract Action and Action Input
        ↓  tool.safe_run(action_input)
    Run the tool (e.g., rag_search → search with FAISS → get relevant text)
        ↓  Append to the scratchpad as an Observation
    Resend to the LLM (continue thinking)
        ↓  When "Final Answer:" arrives, end the loop
    Append the question and the final answer to ConversationMemory and return the answer
```

---

## 3. RAG — How knowledge is retrieved

RAG is a technique in which, "when asked, you first search for relevant documents
and then generate an answer while referring to their contents."

### 3-1. Document loading

**File**: [rag/document_loader.py](../../rag/document_loader.py)

```python
# The Document dataclass is a container for text
@dataclass
class Document:
    content: str    # Body text
    metadata: dict  # e.g. {"source": "file path", "type": "text"}
```

When you call `DocumentLoader.load()`, it switches the loading method by looking at the extension:

```python
dispatch = {
    ".txt": self._load_text,
    ".md":  self._load_text,    # Markdown is read the same way
    ".csv": self._load_csv,     # read with pandas and stringified
    ".pdf": self._load_pdf,     # extracted page by page with pypdf
}
```

If you pass a directory, it reads all files recursively with `rglob("*")`.

---

### 3-2. Text splitting (chunking)

**File**: [rag/chunker.py](../../rag/chunker.py)

Vectorizing a long document as is lowers accuracy,
so it is split into small units (chunks).

#### Why splitting is necessary

```
Problem: Turning a 10,000-character document into one vector yields an "average meaning"
     → specific paragraphs cannot be retrieved accurately

Solution: Split every 512 characters and vectorize each individually
     → you can search accurately for "this paragraph is about A, that paragraph is about B"
```

#### The recursive text-splitting algorithm

```python
_SEPARATORS = ["\n\n", "\n", "。", ".", "、", ",", " ", ""]
#              paragraph newline full stop period comma(JP) comma whitespace forced
```

It looks for a "good split point" in priority order:

```
Step 1: Try to split at "\n\n" (paragraph break)
Step 2: If it exceeds 512 characters → try "\n"
Step 3: If it still exceeds → try "。"
...
Step N: If nothing works → force a split by character count
```

#### What the overlap means

```
Chunk 1: [----body A----][←overlap 64 chars→]
Chunk 2:                 [←overlap 64 chars→][----body B----]
```

Even if the topic is cut at a chunk boundary, the adjacent chunk carries the context over.
Example: even if the text is cut at "X is very important, and", the next chunk contains "very important, because".

---

### 3-3. Embedding vectors

**File**: [rag/embedder.py](../../rag/embedder.py)

Converts text into "coordinates of meaning".

```
"RAGとは検索技術です"  →  [0.12, -0.34, 0.89, ...]  (768 numbers)
"検索拡張生成の仕組み" →  [0.11, -0.31, 0.92, ...]  (768 numbers)

↑ The meanings are close, so the numbers are close too!
```

(The first text means "RAG is a search technique"; the second, "the mechanism of retrieval-augmented generation".)

#### The secret of the E5 model's prefixes

```python
# Document chunk (long explanatory text)
"passage: RAGとはRetrieval-Augmented Generationの略で..."

# Search query (short question)
"query: RAGとは何ですか？"
```

The model was trained to maximize the similarity of "query: / passage: pairs".
By adding the prefixes, it matches with high accuracy even when the question and the answer differ in writing style.

#### L2 normalization (why it is done)

```python
vectors = self._model.encode(texts, normalize_embeddings=True)
```

This makes the "length" of every vector 1. As a result:

```
Inner product A·B = |A||B|cos(θ) = 1 × 1 × cos(θ) = cos(θ)
```

The inner product computation becomes cosine similarity as it is. FAISS's `IndexFlatIP` (inner-product search) can thus realize cosine search.

---

### 3-4. FAISS vector DB

**File**: [rag/vector_store.py](../../rag/vector_store.py)

An ultra-fast vector search library developed by Facebook.

```python
# IndexFlatIP = exhaustive search + similarity by inner product
self._index = faiss.IndexFlatIP(dimension)

# Add chunks (embeddings is a numpy array)
self._index.add(embeddings.astype("float32"))

# Search for the top 3 similar vectors
scores, indices = self._index.search(query_vec, top_k=3)
# scores:  [0.95, 0.88, 0.72]    ← cosine similarity
# indices: [12,   5,    31]      ← indices into the chunks list
```

#### Saving and loading

The vectors and the chunk data are saved separately:

```
vector_store/
├── vectors.npy  ← vectors (numpy format; IndexFlatIP is rebuilt on load)
├── chunks.json  ← chunk text and metadata
└── meta.json    ← embedding model name, count, and number of dimensions
```

On load, `meta.json` is checked, and an index built with a different embedding model or one whose counts do not match is rejected.
Pickle is not used, because merely opening a tampered file can execute arbitrary code.

---

### 3-5. Hybrid search

**File**: [rag/retriever.py](../../rag/retriever.py)

Semantic search alone has the problem that "the meaning is close but the keywords are off".

```python
def retrieve(self, query: str, top_k: int) -> List[Tuple[Chunk, float]]:
    # Step 1: Fetch extra from FAISS (top_k × 2 results)
    candidates = self._store.search(query_vec, top_k=top_k * 2)

    # Step 2: Add the keyword bonus and rerank
    reranked = self._keyword_rerank(query, candidates)

    # Step 3: Narrow down to the top top_k
    return reranked[:top_k]
```

Computing the keyword bonus:

```python
# rag/keyword.py — words for alphanumeric text, character bigrams for Japanese
query_tokens = set(tokenize("RAG 仕組み"))      # {"rag", "仕組", "組み"}
doc_tokens   = set(tokenize(chunk.content))     # {"rag", "とは", "仕組", "組み", ...}

ratio = len(query_tokens & doc_tokens) / len(query_tokens)  # match ratio → 3/3 = 1.0
bonus = 0.1 * ratio                                         # +0.1 (this is the cap)
```

Japanese is not separated by spaces, so with `split()` a whole sentence would become one word and never match.

---

## 4. The ReAct agent — How it thinks and acts

### 4-1. What is ReAct

**File**: [agent/core/agent.py](../../agent/core/agent.py)

ReAct = **Re**asoning + **Act**ing. It is a pattern from a paper proposed in 2022.

A normal LLM does one round trip: "question → answer".
ReAct does multiple round trips: "question → think → act → observe → think → ... → final answer".

```
Question: "What are the predicted sales for an ad spend of 50 man-yen, and what is double that value?"

[Without ReAct]
LLM: "It's probably around XX man-yen..."
     ← hallucination (an answer without grounds)

[With ReAct]
Thought: I can answer by predicting with the ML model and doubling with the calculator
Action: ml_inference
Action Input: 50
Observation: Ad spend 50 man-yen → predicted sales: 130.0 man-yen

Thought: I got the predicted value of 130 man-yen. Next I compute double.
Action: calculator
Action Input: 130 * 2
Observation: 260

Thought: I have all the information
Final Answer: The predicted sales for an ad spend of 50 man-yen are 130 man-yen, and double that is 260 man-yen
```

---

### 4-2. Prompt design

`_SYSTEM_PROMPT` is the "rulebook" of ReAct.

```python
_SYSTEM_PROMPT = """\
## Available tools
{tools}                        ← rag_search, calculator, ml_inference go here

## Output format (must be followed)
Thought: [analysis]
Action: [tool name]
Action Input: [input]
...
Final Answer: [answer]
"""
```

`{tools}` is actually expanded to the following:

```
- rag_search: Searches the knowledge base (internal documents, manuals, technical materials). ...
- calculator: Performs mathematical calculations. Example: '2 + 3 * 4'...
- ml_inference: Predicts sales from ad spend (man-yen). ...
```

The LLM reads this system prompt and decides by itself which tool to use and when.

---

### 4-3. Detailed code walkthrough of the loop

This follows the `run()` method in [agent/core/agent.py](../../agent/core/agent.py).

```python
def run(self, user_input: str) -> str:
    # ① Scratchpad = "this turn's thinking notepad"
    #    Initially it is the question itself
    scratchpad = user_input

    # ② Past conversation history (this question is added together with its answer, once the answer is ready)
    history = self._memory.get_messages()

    for iteration in range(1, self._max_iter + 1):

        # ③ Send to the LLM
        response = self._llm.chat(
            messages=history + [{"role": "user", "content": scratchpad}],
            system=system,
            stop_sequences=["\nObservation:"],
        )
        llm_text = response.content.strip()
```

**Point ①**: How the contents of `scratchpad` change

```
[1st iteration]
scratchpad = "What is the sales prediction for an ad spend of 50 man-yen?"

[2nd iteration (after tool use)]
scratchpad = """What is the sales prediction for an ad spend of 50 man-yen?
Thought: I'll predict with the ML model
Action: ml_inference
Action Input: 50
Observation: Ad spend 50 man-yen → predicted sales: 130.0 man-yen
"""
```

Each time, the LLM receives this entire "history of thought" and generates the continuation.

**Point ②**: `history` is passed every time

```
Every time: [past conversation] + [this question + the thoughts and observations so far]
```

The LLM does not remember previous calls. Both the past conversation and the current scratchpad are passed in full every time.

**Point ③**: Do not let the LLM write the Observation

```python
response = self._llm.chat(..., stop_sequences=["\nObservation:"])
```

If the LLM starts writing `Observation:` without waiting for the tool's result, generation is stopped there.
If it has still written on through `Final Answer:`, running the tool takes priority when `Action` comes first,
and the text after it is discarded (because it is an answer written without seeing the tool's result).

---

### 4-4. Text parsing

This is `_parse_action()` in [agent/core/agent.py](../../agent/core/agent.py).

It extracts "which tool to use, with what input" from the text the LLM output.

```python
# "Action: tool name" (the start of a line takes priority)
re.compile(r"^[ \t]*Action:", re.MULTILINE)

# "Action Input: input content" (supports multiple lines)
re.compile(
    r"Action Input:[ \t]*([\s\S]*?)(?=\n[ \t]*(?:Thought|Action|Final Answer|Observation):|$)"
)
```

`_parse_action()` returns (tool name, input, the text up to that point).
When there is no `Action`, or when `Final Answer:` comes before `Action`, it returns `None`, and the output is treated as the final answer.

Decoding the regular expressions:

| Pattern | Meaning |
|----------|------|
| `^[ \t]*Action:` | "Action:" at the start of a line (indentation allowed) |
| `[\s\S]*?` | Any characters including newlines (minimal match) |
| `(?=\n[ \t]*(?:Thought\|Action\|...):\|$)` | Up to just before the next ReAct keyword at the start of a line, or the end of the text |

A concrete example:

```
Input text:
"Thought: 計算します\nAction: calculator\nAction Input: 2 + 3\nObservation: ..."

Extraction result:
action       = "calculator"
action_input = "2 + 3"
```

(The Thought in the input text means "I'll calculate".)

---

## 5. Tools — the agent's "hands and feet"

### Base class (BaseTool)

**File**: [agent/tools/base.py](../../agent/tools/base.py)

```python
class BaseTool(ABC):
    name: str          # Identifier the agent reads in the prompt
    description: str   # Description the agent uses to decide "when to use it"

    @abstractmethod
    def run(self, tool_input: str) -> ToolResult:
        ...

    def safe_run(self, tool_input: str) -> ToolResult:
        try:
            return self.run(tool_input)
        except Exception as exc:
            return ToolResult(success=False, output="", error=str(exc))
            # ← catches the exception and returns the error information as an Observation
            # ← without this, an exception would stop the loop
```

Thanks to `safe_run()`, even if a tool fails:

```
Observation: Tool error: please enter a number (e.g. '50')
```

an Observation like this reaches the LLM, and the LLM can decide "I'll fix the input and retry".

---

### RAG search tool

**File**: [agent/tools/rag_search.py](../../agent/tools/rag_search.py)

```python
class RAGSearchTool(BaseTool):
    name = "rag_search"
    description = "ナレッジベース（社内ドキュメント・マニュアル・技術資料）を検索します。"
    # description: "Searches the knowledge base (internal documents, manuals, technical materials)."

    def run(self, tool_input: str) -> ToolResult:
        context = self._pipeline.retrieve(tool_input)  # ← calls RAGPipeline
        return ToolResult(success=True, output=context)
```

It is almost a thin wrapper around `RAGPipeline.retrieve()`.

---

### Calculator tool (AST sandbox)

**File**: [agent/tools/calculator.py](../../agent/tools/calculator.py)

`eval("input string")` is dangerous (arbitrary code can be executed), so it is not used.
Instead, it manually walks Python's AST (abstract syntax tree).

```python
# Plain eval is dangerous
eval("__import__('os').system('rm -rf /')")  # this gets executed!

# With AST parsing it is safe
tree = ast.parse("sqrt(16)", mode="eval")
# → only operators and functions in the allow list are executed
```

The allow-list (whitelist) approach:

```python
_SAFE_OPS = {
    ast.Add: operator.add,    # +
    ast.Sub: operator.sub,    # -
    ast.Mult: operator.mul,   # *
    ast.Div: operator.truediv, # /
    ast.Pow: _safe_pow,       # ** (with a digit limit)
    ...
}
_SAFE_MATH = {  # only functions from the math module
    "sqrt": math.sqrt,
    "log": math.log,
    ...
}
```

Everything else (`import`, `open`, class definitions, etc.) is rejected with a `ValueError`.
Expressions that never finish computing, such as `9**9**9`, are also rejected by estimating the number of digits before computing (the limit is about 3,000 digits).

---

### ML inference tool

**File**: [agent/tools/ml_inference.py](../../agent/tools/ml_inference.py)

```python
class MLInferenceTool(BaseTool):
    def _get_model(self):
        if self._model is None:  # train only the first time (cache)
            from src.data_loader import load_data
            from src.model import LinearRegression
            X, y = load_data()
            self._model = LinearRegression()
            self._model.fit(X, y, lr=0.0001, epochs=5000, verbose=False)
        return self._model
```

It uses the existing `src/model.py` as is.
This is where the agent system's new technology connects with the existing ML code.

---

## 6. Conversation memory — How context is retained

**File**: [agent/core/memory.py](../../agent/core/memory.py)

```python
class ConversationMemory:
    def __init__(self, max_window: int | None = None) -> None:
        ...
        # Keep only the most recent max_window × 2 messages (the oldest are dropped)
        self._history = deque(maxlen=window * 2)

    def get_messages(self) -> List[dict]:
        return [{"role": m.role, "content": m.content} for m in self._history]
```

Why `max_window * 2`:
- One user utterance + one assistant answer = 1 turn = 2 messages
- With `max_window = 10`, the most recent 10 turns = 20 messages are kept

An image of the sliding window:

```
turnA user     ← oldest first
turnA assistant
turnB user
turnB assistant
   ... (anything older than this is discarded)
turnI user     ← inside the window (most recent 10 turns)
turnI assistant
turnJ user     ← newest
turnJ assistant
```

---

## 7. LLM layer — Communicating with Claude

**File**: [llm/claude.py](../../llm/claude.py)

```python
def chat(self, messages: list[dict], system: Optional[str] = None) -> LLMResponse:
    kwargs = {
        "model": self._model,
        "max_tokens": settings.max_tokens,
        "messages": messages,
    }
    if system:
        # ← prompt caching (important!)
        kwargs["system"] = [{
            "type": "text",
            "text": system,
            "cache_control": {"type": "ephemeral"}
        }]

    response = self._client.messages.create(**kwargs)
```

#### What is prompt caching

ReAct's system prompt is sent to the API with the same content many times within one conversation.
When you add `cache_control: ephemeral`, Anthropic's servers
**cache the same system prompt**.

```
Normal:   [system 1500 tokens] + [user 200 tokens] = billed 1700 tokens × 10 times
Cached:   [system 1500 tokens (first time only)] + [user 200 tokens] × 10 times
          ≈ 90% cost reduction
```

#### Why BaseLLM is an abstraction

```python
class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str, ...) -> LLMResponse: ...

    @abstractmethod
    def chat(self, messages: list[dict], ...) -> LLMResponse: ...
```

If you create an `OpenAILLM` in place of `ClaudeLLM`, you can switch to GPT-4
**without changing a single line** of the agent and RAG code. That is the value of "abstraction".

---

## 8. Configuration management

**File**: [config/settings.py](../../config/settings.py)

```python
class Settings(BaseSettings):
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-5-6"
    chunk_size: int = 512

    model_config = SettingsConfigDict(env_file=".env")
```

pydantic-settings reads settings in the following order of priority:

```
1. Environment variable   CHUNK_SIZE=1024 python main.py  ← highest priority
2. .env file              CHUNK_SIZE=1024
3. Default value          chunk_size: int = 512           ← lowest priority
```

Type checking is also automatic:

```
# If you make a wrong setting in .env
CHUNK_SIZE=abc  → detected immediately at startup with a ValidationError
```

---

## 9. Dependency diagram of the components

Arrows show "the direction of dependency" (A → B = A uses B)

```
main.py
  └──→ interfaces/cli.py
         ├──→ agent/core/agent.py   (ReActAgent)
         │      ├──→ llm/claude.py  (ClaudeLLM)
         │      ├──→ agent/core/memory.py
         │      └──→ agent/tools/
         │              ├── rag_search.py ──→ rag/pipeline.py
         │              │                      ├──→ rag/document_loader.py
         │              │                      ├──→ rag/chunker.py
         │              │                      ├──→ rag/embedder.py
         │              │                      ├──→ rag/vector_store.py
         │              │                      └──→ rag/retriever.py
         │              ├── calculator.py  (no external dependencies)
         │              └── ml_inference.py ──→ src/model.py (existing code)
         └──→ rag/pipeline.py (at index build time)

All modules ──→ config/settings.py
```

An important design principle: **inner modules do not know about outer ones**

- `rag/` does not know `agent/` → RAG can be tested and used on its own
- `llm/` does not know `agent/` → the LLM can be tested and used on its own
- `config/` is used by all modules, but itself depends on nothing else

---

## 10. An actual execution trace (from question to answer)

**Question**: "Tell me how RAG works, and also the sales prediction for an ad spend of 30 man-yen"

```
① main.py → interfaces/cli.py → ReActAgent.run("RAGの仕組みを...")
   ↓
② history = memory.get_messages()  (empty because this is the first time)
   ↓
③ scratchpad = "RAGの仕組みを..."
   ↓
④ [ReAct loop, 1st iteration]
   Call llm.chat(messages=[{"role":"user", "content":"RAGの仕組みを..."}], system=...)
   ↓
   Claude's response:
   """
   Thought: I'll search the knowledge base for how RAG works,
            and use the ML tool for the sales prediction. First I search RAG.
   Action: rag_search
   Action Input: RAG 仕組み 概要
   """
   ↓
⑤ Extract with _parse_action():
   action = "rag_search"
   action_input = "RAG 仕組み 概要"
   ↓
⑥ tools["rag_search"].safe_run("RAG 仕組み 概要")
   → EmbeddingModel.embed_query("query: RAG 仕組み 概要")  # convert to a vector
   → FAISSVectorStore.search(query_vec, top_k=10)           # search for similar vectors
   → HybridRetriever._keyword_rerank(...)                   # rerank by keywords
   → return the formatted text of the top 5 chunks
   ↓
⑦ observation = "【参考資料1】出典: rag_explained.md\nRAGとはRetrieval..."
   scratchpad = "RAGの仕組みを...\nThought: ...\nAction: rag_search\n...Observation: 【参考資料1】..."
   (appended while keeping the original question; the same history is passed every time)
   ↓
⑧ [ReAct loop, 2nd iteration]
   Call llm.chat(messages=[{"role":"user", "content": the entire scratchpad}], system=...)
   ↓
   Claude's response:
   """
   Thought: I have the information on RAG. Next I make the sales prediction.
   Action: ml_inference
   Action Input: 30
   """
   ↓
⑨ tools["ml_inference"].safe_run("30")
   → _get_model() trains LinearRegression the first time (skipped if cached)
   → predict with model.predict([[30]])
   → return "広告費 30.0万円 → 予測売上: 77.9万円" (Ad spend 30.0 man-yen → predicted sales: 77.9 man-yen)
   ↓
⑩ Append the Observation to the scratchpad
   ↓
⑪ [ReAct loop, 3rd iteration]
   Call llm.chat(...)
   ↓
   Claude's response:
   """
   Thought: I now have both the RAG information and the sales prediction.
   Final Answer: RAG is short for Retrieval-Augmented Generation ...
   Also, the predicted sales for an ad spend of 30 man-yen are about 77.9 man-yen.
   """
   ↓
⑫ Detect "Final Answer:" → end the loop
   answer = "RAG is short for Retrieval-Augmented Generation ..."
   add the question and the answer to memory as a pair
   return answer
   ↓
⑬ cli.py receives it and displays it with print()
```

(In ①–③, "RAGの仕組みを..." is the Japanese question "Tell me how RAG works...", shown truncated as in the original.)

---

## Summary: study points

| Theme | File to read | Concept to understand |
|--------|----------------|--------------|
| RAG basics | `rag/pipeline.py` | The flow of build_index → retrieve |
| Chunking | `rag/chunker.py` | Recursive splitting, overlap |
| Embeddings | `rag/embedder.py` | The E5 model, prefixes, normalization |
| Vector search | `rag/vector_store.py` | FAISS, cosine similarity |
| The ReAct pattern | `agent/core/agent.py` | Scratchpad, loop, parsing |
| Prompt design | `agent/core/agent.py` (_SYSTEM_PROMPT) | Format specification, tool descriptions |
| Tool design | `agent/tools/` | safe_run, whitelist |
| LLM abstraction | `llm/base.py`, `llm/claude.py` | Interface, caching |
| Configuration management | `config/settings.py` | pydantic-settings, .env |
