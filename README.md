# model_practice — 自作の線形回帰 + RAG + ReAct エージェント

🌐 [English](README.en.md) | **日本語**

機械学習の基礎(自作の線形回帰)から、RAG(検索拡張生成)と ReAct エージェントまでを、
**フレームワークに頼らず自分で実装して学ぶ**ためのプロジェクトです。

```
質問 ──▶ ReActエージェント ──┬─▶ rag_search   … ナレッジベースを意味検索 (RAG)
          (考える→道具を選ぶ     ├─▶ calculator   … 計算
           →結果を見る を繰り返す)  └─▶ ml_inference … 自作の線形回帰で売上を予測
                  │
                  └─▶ LLM (Anthropic Claude) が各ステップの判断と最終回答を作る
```

## 構成

| ディレクトリ | 中身 |
|---|---|
| `src/` | 自作の線形回帰(勾配降下法、numpy のみ)。学習・評価・可視化 |
| `rag/` | 文書読み込み → 再帰的チャンク分割 → 埋め込み(multilingual-e5) → FAISS → ハイブリッド検索 |
| `agent/` | ReAct ループ、会話メモリ、ツール(RAG検索・計算・売上予測) |
| `llm/` | LLM の抽象インターフェース + Claude 実装(別 LLM への差し替えが可能) |
| `interfaces/` | CLI と REST API(FastAPI) |
| `knowledge_base/` | RAG の検索対象(サンプル文書) |
| `docs/` | 設計書と学習ガイド(日本語) |
| `tests/` | pytest によるテスト |
| `labs/` | **実験室**。線形回帰の最適化・RAG の検索を測って図にする(→ [実験レポート](docs/実験レポート.md)) |
| `notes/` | 学習ノート(LLM の全体像、用語表)。[一覧](notes/README.md) |

## 使い方

```bash
pip install -r requirements.txt
cp .env.example .env        # ANTHROPIC_API_KEY を記入(モデル名は CLAUDE_MODEL で変更可)

python main.py --mode build-index   # knowledge_base/ をインデックス化
python main.py                      # チャットモード
python main.py --mode api           # REST API (http://127.0.0.1:8000、この PC からのみ)
```

詳しい手順は [セットアップガイド](docs/セットアップガイド.md) を参照してください。

## 自作の線形回帰(`src/`)

広告費から売上を予測する単回帰です。`data/sales_data.csv` は
`売上 = 5 + 2.5 × 広告費 + ノイズ` から作った合成データ(100 件)です。

- 学習済みモデルに「広告費 50」を入れると、予測は約 128.6(真の式なら 130)でした。
- 学習率が小さいため、5,000 エポックでは損失がまだ下がり続けています(収束前)。
  学習率やエポック数を調整する練習題材として、そのままにしています。

## 図で見る(実験レポートより)

| 線形回帰: 学習率と発散の境目 | 線形回帰: 損失の地形(谷が細長い) |
|---|---|
| ![](docs/img/linreg_lr_sweep.png) | ![](docs/img/linreg_loss_surface.png) |

| RAG: チャンク幅 × 検索方式 | RAG: 質問×チャンクの類似度 |
|---|---|
| ![](docs/img/rag_chunk_sweep.png) | ![](docs/img/rag_similarity_heatmap.png) |

分かったこと(詳細・限界は [実験レポート](docs/実験レポート.md)):

- 勾配降下法が収束する学習率の上限は 2/λmax で、このデータでは 3.24×10⁻⁴。元の広告費は条件数が約 10,900 で、5,000 回でも b が収束しない。標準化すれば数十回で収束する。
- チャンクを 100 字まで小さくすると検索の数字は下がり(BM25 の MRR 0.771。既定の 512 字では 0.898)、大きくすると上がる。ただし、**文書が小さいので何もしなくても当たりやすくなる**。ランダム基準と並べて見る必要がある。
- 検索方式(BM25・文字 n-gram TF-IDF・RRF)の差は、18 問の評価では 1〜2 問分で優劣は付けられない。意味埋め込み(e5)での評価は未実施。

論文との対応は [参考論文](docs/papers.md)。

## 中の動きを見る(実装まとめより)

| ReAct: 呼び出しごとに伸びるスクラッチパッド | API: セッションの LRU とロック |
|---|---|
| ![](docs/img/impl_react_scratchpad.png) | ![](docs/img/impl_api_sessions.png) |

偽の LLM と偽の埋め込みで本体のコードを走らせた記録です(回答や検索の品質評価ではありません)。
RAG の流れ、パラメータの表、既知の制限は [実装まとめ](docs/implementation_summary.md) にあります。

## テスト

```bash
pip install -r requirements-dev.txt
pytest
```

`tests/test_labs.py` は実験室の数字が理論どおりかを検査します(必要なのは pytest・numpy・pandas だけ)。
ほかのテストには pydantic-settings が、`tests/test_api.py` と `tests/test_trace.py` の API 部分には fastapi と httpx も必要です(無ければスキップ)。
faiss を使うテスト(`TestFAISSVectorStore`)以外は、faiss・anthropic・埋め込みモデルが無くても動きます
(重いライブラリは使う時に読み込む作りにしています)。

## ドキュメント

| 文書 | 内容 |
|---|---|
| [実装まとめ](docs/implementation_summary.md) | 全部品の入出力・パラメータ・実測の図・既知の制限を 1 ページで |
| [セットアップガイド](docs/セットアップガイド.md) | 環境構築と起動 |
| [アーキテクチャ設計書](docs/アーキテクチャ設計書.md) | 全体構成と設計判断 |
| [RAG 構成・データ登録ガイド](docs/RAG構成・データ登録ガイド.md) | RAG の仕組みと文書の登録方法 |
| [ロジック説明書](docs/ロジック説明書.md) | 主要ロジックの解説 |
| [システム学習ガイド](docs/システム学習ガイド.md) | コードレベルの学習資料 |
| [実験レポート](docs/実験レポート.md) | 最適化と検索を測って図にした記録 |
| [参考論文](docs/papers.md) | 各部品に対応する論文(書誌確認済み) |

## 制限事項・未検証

**まだ確かめていないこと**

- **実際の LLM での回答品質**: テストと実験は偽の LLM で動かしています。Claude API を使った回答の質・費用・速さは測っていません。
- **意味埋め込み(multilingual-e5)での検索精度**: 測ったのは BM25 と TF-IDF だけです。評価は 3 文書・18 問で、統計的な結論は出せません。
- **開発機での FAISS**: 開発に使った Windows 11 の PC では、faiss の DLL がアプリケーション制御ポリシーにブロックされます。
  そのため `TestFAISSVectorStore` の 2 件はこの PC では失敗し、FAISS を使う通しの動作(索引作成 → 質問)も確かめていません。
  この 2 件は、faiss を入れた GitHub Actions(Ubuntu)で実行しています。

**実装の制限**

- 会話メモリは直近 `MEMORY_WINDOW` ターンだけを保持し、古い会話は要約せずに捨てます。
- 1 つの質問の中で伸びるスクラッチパッドには、文字数の上限がありません(回数は `MAX_ITERATIONS` で止まります)。
- API のセッションはメモリ上だけにあり、再起動で消えます。

ほかの制限は [実装まとめの 7 章](docs/implementation_summary.md#7-既知の制限) にあります。

## 注意

- 学習用のプロジェクトです。本番利用は想定していません。
- REST API に認証はありません。既定では自分の PC からしか接続できません(`--host` で変更できますが、公開しないでください)。
- API キーは `.env` に書き、公開リポジトリに含めないでください(`.gitignore` 済み)。
