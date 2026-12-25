"""実験室(labs)。本体(src/・rag/)の挙動を「測って・図にして」理解するためのコード。

- linreg.py    : 線形回帰の最適化を調べる(学習率・条件数・Momentum/Adam・学習曲線)
- retrieval.py : RAG の検索を調べる(BM25・文字n-gram TF-IDF・RRF・チャンク幅の影響)
- eval_set.py  : 検索評価用の質問と正解(knowledge_base/ から作った手書きセット)
- make_figures.py : 上の結果を docs/img/*.png に描き出す
"""
