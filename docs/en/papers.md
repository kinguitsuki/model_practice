🌐 **English** | [日本語](../papers.md)

# Reference Papers

Papers corresponding to each component of this repository. **Bibliographic details were checked on the public arXiv / DOI pages**
(Google Scholar stopped at a bot check, so it was not circumvented and not used).

| Component | Paper | Year | Source | Correspondence to the implementation |
|---|---|---|---|---|
| RAG overall | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | 2020 | arXiv:2005.11401 (NeurIPS 2020) | `rag/pipeline.py` (retrieve, put into the context, let the LLM answer) |
| Embeddings | Wang et al., *Text Embeddings by Weakly-Supervised Contrastive Pre-training* (E5) | 2022 | arXiv:2212.03533 | `rag/embedder.py` (`query:` / `passage:` prefixes) |
| Sentence embeddings | Reimers & Gurevych, *Sentence-BERT* | 2019 | arXiv:1908.10084 (EMNLP 2019) | The method that sentence-transformers is based on |
| Vector search | Johnson, Douze, Jégou, *Billion-scale similarity search with GPUs* (FAISS) | 2017 | arXiv:1702.08734 | `rag/vector_store.py` |
| BM25 | Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* | 2009 | Foundations and Trends in IR 3(4), DOI 10.1561/1500000019 | `BM25` in `labs/retrieval.py` |
| Rank fusion | Cormack, Clarke, Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* | 2009 | SIGIR '09, DOI 10.1145/1571941.1572114 | `rrf` in `labs/retrieval.py` |
| How context is used | Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* | 2023 | arXiv:2307.03172 (TACL) | Grounds for "it is not enough to enlarge chunks and pack them in" |
| Agent | Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* | 2022 | arXiv:2210.03629 | `agent/core/agent.py` |
| Agent survey | Wang et al., *A Survey on Large Language Model based Autonomous Agents* | 2023 | arXiv:2308.11432 | Background of `knowledge_base/ai_agents.md` |
| Optimization | Kingma & Ba, *Adam: A Method for Stochastic Optimization* | 2014 | arXiv:1412.6980 | `adam` in `labs/linreg.py` |

## Scope of verification

- The table above is a check that the title, first author, year, and ID match the public pages. **The contents of the papers (the details of their claims) were not read in full.**
- Venues are given only where they are based on the arXiv page's own statement (the comments field). Adam's venue (said to be ICLR 2015) was outside the scope of this check, so it is not given.
- For BM25 and RRF, the publisher pages could not be fetched directly (403), so they are based on the bibliographic pages found via search (dblp, DOI).
