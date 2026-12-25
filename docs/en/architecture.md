🌐 **English** | [日本語](../アーキテクチャ設計書.md)

# Architecture Design Document

## System overview

An AI assistant system that combines RAG (Retrieval-Augmented Generation) with a ReAct agent.
It answers complex questions by dynamically retrieving relevant information from a knowledge base
and using multiple tools.

## Directory structure

```
model_practice/
├── main.py                        # Entry point
├── .env / .env.example            # Environment variable settings
├── requirements.txt               # Dependencies
│
├── config/                        # Configuration management
│   └── settings.py                # Type-safe settings via pydantic-settings
│
├── llm/                           # LLM abstraction layer
│   ├── base.py                    # Abstract interface BaseLLM
│   └── claude.py                  # Anthropic Claude implementation
│
├── rag/                           # RAG system
│   ├── document_loader.py         # Loads txt/md/pdf/csv
│   ├── chunker.py                 # Recursive text splitting
│   ├── embedder.py                # sentence-transformers embeddings
│   ├── vector_store.py            # FAISS vector store
│   ├── keyword.py                 # Keyword match computation
│   ├── retriever.py               # Hybrid search
│   └── pipeline.py                # Facade for the whole RAG system
│
├── agent/                         # AI agent
│   ├── core/
│   │   ├── memory.py              # Conversation memory (sliding window)
│   │   └── agent.py               # ReAct agent itself
│   └── tools/
│       ├── base.py                # Tool base class
│       ├── rag_search.py          # RAG search tool
│       ├── calculator.py          # Safe calculator tool
│       └── ml_inference.py        # Linear regression inference tool
│
├── interfaces/                    # User interfaces
│   ├── cli.py                     # CLI chat
│   └── api.py                     # FastAPI REST API
│
├── knowledge_base/                # Documents for RAG (extensible)
├── vector_store/                  # Built FAISS index (auto-generated)
├── data/                          # Existing CSV data
├── src/                           # Existing linear regression ML code
└── docs/                          # This documentation set
```

## Component diagram

```
User
   │
   ▼
┌─────────────────────────────────────────────────────────┐
│  Interface layer                                        │
│  ┌─────────────┐    ┌─────────────────────────────────┐ │
│  │  CLI        │    │  FastAPI REST API               │ │
│  │  (cli.py)   │    │  POST /chat                     │ │
│  └──────┬──────┘    └──────────────┬──────────────────┘ │
└─────────┼──────────────────────────┼────────────────────┘
          │                          │
          ▼                          ▼
┌─────────────────────────────────────────────────────────┐
│  Agent layer                                            │
│  ┌─────────────────────────────────────────────────┐    │
│  │  ReActAgent (agent/core/agent.py)               │    │
│  │  ┌──────────────────────────────────────────┐   │    │
│  │  │  ReAct loop                              │   │    │
│  │  │  Thought → Action → Observation → ...   │   │    │
│  │  └──────────────────────────────────────────┘   │    │
│  │  ┌──────────┐  ┌─────────────────────────────┐  │    │
│  │  │ Memory   │  │ ToolRegistry                │  │    │
│  │  │ (history)│  │ rag_search / calc / ml_inf  │  │    │
│  │  └──────────┘  └─────────────────────────────┘  │    │
│  └─────────────────────────────────────────────────┘    │
└───────────────────────┬─────────────────────────────────┘
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
┌──────────────┐ ┌──────────┐ ┌──────────────────┐
│  LLM layer   │ │ RAG layer│ │  Tool layer       │
│  ClaudeLLM   │ │ Pipeline │ │  Calculator       │
│  BaseLLM     │ │ Retriever│ │  MLInferenceTool  │
│  (Anthropic) │ │ FAISS    │ │  (src/model.py)   │
└──────────────┘ └──────────┘ └──────────────────┘
```

## Direction of dependencies

```
interfaces  →  agent  →  llm
                       →  rag
                       →  tools → src (existing ML)
                       →  config
```

Outer layers depend on inner layers, but **inner layers do not know about outer layers**.
As a result, you can replace the CLI with the API without changing agent/rag/llm.

## Design decisions

### 1. Why it was implemented from scratch without LangChain

LangChain has thick abstractions, which makes it hard for a learner to follow what happens inside.
Implementing each RAG step (chunk → embed → store → retrieve) explicitly
deepens understanding of each technique.

### 2. Why FAISS is used locally

- **Free**: Cloud vector DBs such as Pinecone/Weaviate are paid
- **Fast**: In-memory search with low latency
- **Simple**: No API key needed; only file storage

### 3. Why sentence-transformers is used

- **Runs locally**: Unlike the OpenAI Embedding API, there is zero API cost
- **Japanese support**: multilingual-e5-base has high accuracy on Japanese
- **Works offline**: No network needed after the first download

### 4. Configuration management with pydantic-settings

- Loads automatically from the `.env` file
- Type-safe (an error is raised if a string is given for an item defined as `int`)
- Settings can be changed in tests just by overriding environment variables

## Extension points

| What you want to do            | File(s) to change                        |
|-------------------------------|----------------------------------------|
| Switch to GPT-4               | Create `llm/openai.py` and subclass BaseLLM |
| Switch to Pinecone            | Replace FAISSVectorStore in `rag/vector_store.py` |
| Add a web search tool         | Create `agent/tools/web_search.py` |
| Add documents                 | Put files in `knowledge_base/` and rebuild |
| Implement the Self-RAG pattern | Add retrieval-quality judgment logic to `rag/retriever.py` |
