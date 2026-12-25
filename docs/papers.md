🌐 [English](en/papers.md) | **日本語**

# 参考論文

このリポジトリの各部品と対応する論文です。**書誌情報は arXiv / DOI の公開ページで確認**しました
(Google Scholar は bot 検証で止まったため、迂回せず使っていません)。

| 部品 | 論文 | 年 | 出典 | 実装との対応 |
|---|---|---|---|---|
| RAG 全体 | Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | 2020 | arXiv:2005.11401(NeurIPS 2020) | `rag/pipeline.py`(検索して文脈に入れ、LLM に答えさせる) |
| 埋め込み | Wang et al., *Text Embeddings by Weakly-Supervised Contrastive Pre-training*(E5) | 2022 | arXiv:2212.03533 | `rag/embedder.py`(`query:` / `passage:` 接頭辞) |
| 文埋め込み | Reimers & Gurevych, *Sentence-BERT* | 2019 | arXiv:1908.10084(EMNLP 2019) | sentence-transformers の元になった手法 |
| ベクトル検索 | Johnson, Douze, Jégou, *Billion-scale similarity search with GPUs*(FAISS) | 2017 | arXiv:1702.08734 | `rag/vector_store.py` |
| BM25 | Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* | 2009 | Foundations and Trends in IR 3(4), DOI 10.1561/1500000019 | `labs/retrieval.py` の `BM25` |
| 順位融合 | Cormack, Clarke, Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods* | 2009 | SIGIR '09, DOI 10.1145/1571941.1572114 | `labs/retrieval.py` の `rrf` |
| 文脈の使われ方 | Liu et al., *Lost in the Middle: How Language Models Use Long Contexts* | 2023 | arXiv:2307.03172(TACL) | 「チャンクを大きくして詰め込めばよい」わけではない根拠 |
| エージェント | Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* | 2022 | arXiv:2210.03629 | `agent/core/agent.py` |
| エージェント調査 | Wang et al., *A Survey on Large Language Model based Autonomous Agents* | 2023 | arXiv:2308.11432 | `knowledge_base/ai_agents.md` の背景 |
| 最適化 | Kingma & Ba, *Adam: A Method for Stochastic Optimization* | 2014 | arXiv:1412.6980 | `labs/linreg.py` の `adam` |

## 確認の範囲

- 上の表は、タイトル・筆頭著者・年・ID が公開ページと一致することの確認です。**論文の中身(主張の細部)を全部読んだわけではありません。**
- 採択先は、arXiv ページの記載(comments 欄)に基づくものだけを書きました。Adam の採択先(ICLR 2015 とされる)は今回の確認範囲外のため書いていません。
- BM25 と RRF は、出版社ページが直接取得できず(403)、検索結果の書誌ページ(dblp・DOI)の記載に基づきます。
