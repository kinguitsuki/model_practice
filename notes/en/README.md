🌐 **English** | [日本語](../README.md)

# Study Notes

These are study records in which I write down "why it works that way" in my own words, rather than just writing code.
Anything I have not verified is marked with ⚠️ (general knowledge I have not cross-checked, or code I have only read and not run).

| Note | Contents |
|---|---|
| [LLM Overview](llm-overview.md) | How an LLM is built, the structure of a Transformer, the flow of generating one word, and a map of tuning methods (prompting, RAG, LoRA, SFT, DPO). Includes a record of reading the nanoGPT, PEFT and TRL code, plus a comprehension check |
| [Glossary](glossary.md) | Terms from machine learning, statistics, time series, OS and more, recorded by date with a "high-school-level explanation", a "concrete example" and a "confidence" level ([examples with working code](glossary-examples.md)) |

The correspondence between the code in this repository and the notes is as follows.

| Code | Related note |
|---|---|
| `rag/`, `agent/tools/rag_search.py` | LLM Overview §3 "RAG and tool calling" |
| `src/` (hand-written linear regression) | Glossary: "regression", "weight" |
