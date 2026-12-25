🌐 **English** | [日本語](../セットアップガイド.md)

# Setup Guide (Run Book)

> Translator's note: the program's console output and prompts are in Japanese. Sample outputs and dialogues below are translated for readability.

## Prerequisites

- Python 3.10 or later
- pip
- An Anthropic API key (get one at https://console.anthropic.com/)

---

## Step 1: Create a virtual environment

```bash
# Run from the project root
cd c:\project\practice\model_practice

# Create the virtual environment (skip if venv/ already exists)
python -m venv venv

# Activate the virtual environment (Windows)
venv\Scripts\activate

# Activate the virtual environment (Mac/Linux)
source venv/bin/activate
```

---

## Step 2: Install the dependencies

```bash
pip install -r requirements.txt
```

> **Note**: Installing sentence-transformers can take a few minutes.
> The embedding model (roughly 1GB; exact size not verified) is also downloaded on first launch.

---

## Step 3: Set environment variables

```bash
# Copy .env.example to create .env
copy .env.example .env      # Windows
# cp .env.example .env      # Mac/Linux
```

Open the `.env` file and set your API key:

```
ANTHROPIC_API_KEY=sk-ant-your-api-key
```

---

## Step 4: Build the RAG index

```bash
python main.py --mode build-index
```

This does the following:
1. Loads the documents in `knowledge_base/`
2. Splits the text into chunks
3. Generates embedding vectors (the model is downloaded on first run)
4. Saves the index to `vector_store/`

**Example output on success:**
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

> The chunk count is for the 3 bundled documents with the default settings (512 characters / overlap 64).
> Files that are not UTF-8 (such as Shift_JIS) and empty files are skipped, and the number skipped is shown. If not a single file can be read, it stops with an error.

> A `vector_store/` created by an earlier version (`index.faiss` and `chunks.pkl`) cannot be loaded. Rebuild it with this command.

---

## Step 5: Start in chat mode

```bash
python main.py
```

Or explicitly:

```bash
python main.py --mode chat
```

**Example dialogue after startup:**
```
============================================================
  AI Agent (RAG + ReAct)  started
============================================================
Commands: 'quit' to exit / 'reset' to reset the conversation
------------------------------------------------------------

You: How does RAG work?

Agent is thinking...

──────────────────────────────────────────────────
[ReAct loop 1/10]
[LLM output]
Thought: I'm being asked how RAG works. I'll search the knowledge base.
Action: rag_search
Action Input: RAG 仕組み 検索 生成

[Tool execution] rag_search('RAG 仕組み 検索 生成')
[Observation] 【参考資料 1】...

Thought: I got search results. I'll answer based on them.
Final Answer: RAG is ...

============================================================
Final answer:
RAG is short for "Retrieval-Augmented Generation" ...
```

---

## Step 6: Start in API mode (optional)

```bash
python main.py --mode api
```

After startup, you can open the following in a browser:

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

Because there is no authentication, by default it accepts connections only from this PC (you can change this with `--host`).
The `docs_path` of `POST /index/build` accepts only paths under the knowledge base (`KNOWLEDGE_BASE_PATH`).

**Example of chatting via the API (curl):**

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "広告費50万円なら売上はいくら？", "session_id": "test"}'
```

(The `message` above means "If ad spend is 500,000 yen, what are the sales?")

---

## How to add documents to the knowledge base

1. Put the file in the `knowledge_base/` folder (supported formats: .txt, .md, .pdf, .csv)
2. Rebuild the index:

```bash
python main.py --mode build-index
```

---

## Troubleshooting

### Q: The error `ANTHROPIC_API_KEY が設定されていません` ("ANTHROPIC_API_KEY is not set")

Check that the API key is set correctly in the `.env` file.
If the `.env` file does not exist, do Step 3.

### Q: Installing `faiss` fails (Windows)

```bash
pip install faiss-cpu --no-build-isolation
```

### Q: The first launch is slow

sentence-transformers is downloading the embedding model.
Depending on your network, this can take 2–5 minutes. Subsequent launches are faster.

### Q: I want to rebuild the index

```bash
# Delete the vector_store/ folder, then rebuild
rmdir /s /q vector_store   # Windows
# rm -rf vector_store      # Mac/Linux
python main.py --mode build-index
```

### Q: I don't want to show the thinking log

Start it with `--quiet`.

```bash
python main.py --quiet
```

---

## Sample questions for checking behavior

```
# Questions that use RAG (searches the knowledge base)
RAGとはどういう仕組みですか？                          (How does RAG work?)
AIエージェントのReActフレームワークを説明してください      (Explain the ReAct framework for AI agents)
線形回帰の評価指標はどんなものがありますか？              (What evaluation metrics exist for linear regression?)

# Questions that use the calculator
2の10乗はいくつですか？                                (What is 2 to the 10th power?)
sqrt(144)を計算してください                            (Calculate sqrt(144))

# Questions that use ML inference
広告費が75万円の場合、売上の予測値はいくらですか？        (If ad spend is 750,000 yen, what is the predicted sales value?)
```
