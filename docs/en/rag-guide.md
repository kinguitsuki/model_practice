🌐 **English** | [日本語](../RAG構成・データ登録ガイド.md)

# RAG Configuration and Data Registration Guide

This document explains the overall structure of the RAG pipeline, the role of each component, and how to register data in the knowledge base.

---

## 1. Overall RAG architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAGPipeline                              │
│  (rag/pipeline.py — facade for all components)                  │
│                                                                 │
│  ┌─────────────┐  ┌──────────────────┐  ┌───────────────────┐  │
│  │DocumentLoader│→ │RecursiveText     │→ │  EmbeddingModel   │  │
│  │             │  │Chunker           │  │(multilingual-e5)  │  │
│  │.md/.txt     │  │                  │  │                   │  │
│  │.pdf/.csv    │  │512 chars/64 ovlp │  │768-dim vectors    │  │
│  └─────────────┘  └──────────────────┘  └─────────┬─────────┘  │
│                                                    │           │
│                                          ┌─────────▼─────────┐  │
│                                          │  FAISSVectorStore │  │
│                                          │  (IndexFlatIP)    │  │
│                                          │  vectors.npy      │  │
│                                          │  chunks/meta.json │  │
│                                          └─────────┬─────────┘  │
│                                                    │           │
│                                          ┌─────────▼─────────┐  │
│                                          │  HybridRetriever  │  │
│                                          │  Semantic search  │  │
│                                          │ + keyword rerank  │  │
│                                          └───────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### The two phases of data flow

| Phase | Processing | Trigger |
|---------|------|---------|
| **Index build** | Read files → split into chunks → vectorize → save to FAISS | `python main.py --mode build-index` |
| **Search (at inference time)** | Vectorize the query → FAISS search → rerank → generate context text | The agent uses the `rag_search` tool |

---

## 2. Component details

### 2-1. DocumentLoader (`rag/document_loader.py`)

Reads documents from the file system and converts them into a list of `Document` objects.

**Supported formats**

| Extension | How it is read | Metadata |
|--------|------------|----------|
| `.md` / `.txt` | Full UTF-8 text | `source`, `type: text` |
| `.csv` | Read with pandas → stringified with `df.to_string()` | `source`, `type: csv`, `rows` |
| `.pdf` | Extract each page's text with pypdf → join with two newlines | `source`, `type: pdf`, `pages` |

If you pass a directory, all files with supported extensions are read recursively. Files that cannot be read (for example, those in an encoding other than UTF-8) and empty files are skipped with a warning, and the number skipped is shown at the end. If not a single file can be read, it stops with an error. When you specify just one file, failing to read it raises an error immediately.

---

### 2-2. RecursiveTextChunker (`rag/chunker.py`)

Splits long text into small units (chunks) that can be registered in FAISS.

**Settings (changeable via `config/settings.py` / `.env`)**

| Parameter | Default | Meaning |
|-----------|----------|------|
| `CHUNK_SIZE` | `512` | Maximum number of characters per chunk (always respected) |
| `CHUNK_OVERLAP` | `64` | Upper limit on the number of characters overlapping with the adjacent chunks. `0 or more and less than CHUNK_SIZE` (anything else is an error at startup) |

**Split priority**

```
\n\n (paragraph) → \n (newline) → 。 (Japanese full stop) → . (period) → 、 → , → whitespace → forced fixed-width split
```

Because meaningful boundaries are preferred, embedding accuracy is higher than with fixed-width splitting. The overlap prevents loss of context across boundaries.

---

### 2-3. EmbeddingModel (`rag/embedder.py`)

Converts text into 768-dimensional vectors.

**Model**: `intfloat/multilingual-e5-base` (HuggingFace, roughly 1GB; exact size not verified)

- Handles mixed Japanese and English text
- Outputs L2-normalized vectors (`normalize_embeddings=True`)

**E5 prefixes**

Following the E5 model's training specification, the prefix differs by purpose:

```python
# At index build time (document chunks)
"passage: RAGとはRetrieval-Augmented Generationの略で..."

# At search time (the user's question)
"query: RAGとは何ですか？"
```

This lets high similarity be computed even when the question and the document differ in writing style (asymmetric search).

---

### 2-4. FAISSVectorStore (`rag/vector_store.py`)

Handles storing, searching, and persisting vectors.

**Index type**: `IndexFlatIP` (exhaustive inner-product search over all vectors)

Because L2-normalized vectors are used, the inner product works as cosine similarity.

**Persisted files**

```
vector_store/
├── vectors.npy   ← Vectors (IndexFlatIP is rebuilt on load)
├── chunks.json   ← Chunk text and metadata
└── meta.json     ← Embedding model name, count, and number of dimensions
```

The three files work as a set. If one is missing, the counts do not match, or the index was built with an embedding model different from the current setting, loading fails with an error (rebuilding fixes it).
Pickle is not used, because merely opening a tampered file can execute arbitrary code.

---

### 2-5. HybridRetriever (`rag/retriever.py`)

Reranks by combining semantic search with keyword matching.

**Processing steps**

```
Step 1: Vectorize the query and fetch top_k × 2 results from FAISS (cosine similarity)
Step 2: Compute the fraction of the query's tokens contained in each chunk (match ratio)
        (words for alphanumeric text, character bigrams for Japanese)
Step 3: Final score = cosine similarity + match ratio × 0.1
Step 4: Sort by score in descending order and return top_k results
```

**Settings**

| Parameter | Default | Meaning |
|-----------|----------|------|
| `TOP_K` | `5` | Number of search results returned |

---

## 3. Data registration procedure

### Step 1 — Place the documents

```
knowledge_base/
├── ai_agents.md             ← existing
├── linear_regression_guide.md
├── rag_explained.md
└── your_new_document.md     ← add here
```

Subdirectories are also read recursively:

```
knowledge_base/
├── ai/
│   └── rag_explained.md
└── ml/
    └── linear_regression_guide.md
```

**Supported formats**: `.md` `.txt` `.pdf` `.csv`

---

### Step 2 — Build (or rebuild) the index

```bash
# Build the index for knowledge_base/ (default)
python main.py --mode build-index

# To target a different directory
python main.py --mode build-index --docs path/to/your/docs
```

**Example output at run time**

```
📄 Loading documents...
   → 3 files loaded (0 skipped)
✂️  Splitting text into chunks...
   → 15 chunks generated
🔢 Generating embedding vectors...
   → Vector dimension: 768
💾 Building and saving the FAISS index...
✅ Index build complete — 15 chunks (0 files skipped)
```

(The program's actual output is in Japanese. The values are for the 3 bundled documents with the default settings; they grow as you add documents.)

When the build finishes, `vector_store/` is created (or overwritten).

> **Note**: Every time you run `build-index`, the existing `vector_store/` is overwritten. This is a full rebuild, not an incremental update.

---

### Step 3 — Check in chat

```bash
python main.py
# → You: Tell me about the contents of the document I added
```

The agent uses the `rag_search` tool as needed and answers by referring to the registered content.

---

## 4. Customizing settings

You can change behavior with the `.env` file (or environment variables). Create it by copying `.env.example`:

```bash
cp .env.example .env
```

**RAG-related parameters**

| Variable | Default | When to change it |
|--------|----------|------------|
| `CHUNK_SIZE` | `512` | Increase it if the documents are long and information-dense |
| `CHUNK_OVERLAP` | `64` | Increase it if continuity of context matters (up to about 20% of CHUNK_SIZE) |
| `TOP_K` | `5` | Increase or decrease the number of reference passages used for the answer |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Change to the `-large` version for higher accuracy (GPU required) |
| `KNOWLEDGE_BASE_PATH` | `knowledge_base` | When you want to change the document folder (the API's `/index/build` accepts only paths under it) |
| `VECTOR_STORE_PATH` | `vector_store` | When you want to change where the index is saved |

Always rebuild the index after changing settings.

---

## 5. File structure summary

```
model_practice/
├── knowledge_base/          ← Put documents here
│   ├── ai_agents.md
│   ├── linear_regression_guide.md
│   └── rag_explained.md
├── vector_store/            ← Index (auto-generated, not under git)
│   ├── vectors.npy
│   ├── chunks.json
│   └── meta.json
├── rag/                     ← RAG pipeline implementation
│   ├── pipeline.py          ← Facade (entry point)
│   ├── document_loader.py   ← File reading
│   ├── chunker.py           ← Text splitting
│   ├── embedder.py          ← Vectorization
│   ├── vector_store.py      ← FAISS operations
│   ├── keyword.py           ← Keyword match computation
│   └── retriever.py         ← Hybrid search
├── config/
│   └── settings.py          ← Definitions of all settings
├── .env                     ← Environment variables (you need to create it)
└── main.py                  ← CLI entry point
```
