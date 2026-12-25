# model_practice — 自作の線形回帰 + RAG + ReAct エージェント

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
| `notes/` | 学習ノート(LLM の全体像、用語表)。[一覧](notes/README.md) |

## 使い方

```bash
pip install -r requirements.txt
cp .env.example .env        # ANTHROPIC_API_KEY を記入(モデル名は CLAUDE_MODEL で変更可)

python main.py --mode build-index   # knowledge_base/ をインデックス化
python main.py                      # チャットモード
python main.py --mode api           # REST API (http://localhost:8000)
```

詳しい手順は [セットアップガイド](docs/セットアップガイド.md) を参照してください。

## 自作の線形回帰(`src/`)

広告費から売上を予測する単回帰です。`data/sales_data.csv` は
`売上 = 5 + 2.5 × 広告費 + ノイズ` から作った合成データ(100 件)です。

- 学習済みモデルに「広告費 50」を入れると、予測は約 128.6(真の式なら 130)でした。
- 学習率が小さいため、5,000 エポックでは損失がまだ下がり続けています(収束前)。
  学習率やエポック数を調整する練習題材として、そのままにしています。

## テスト

```bash
pip install -r requirements-dev.txt
pytest
```

faiss を使うテスト(`TestFAISSVectorStore`)以外は、faiss・anthropic が無くても動きます
(重いライブラリは使う時に読み込む作りにしています)。

## ドキュメント

| 文書 | 内容 |
|---|---|
| [セットアップガイド](docs/セットアップガイド.md) | 環境構築と起動 |
| [アーキテクチャ設計書](docs/アーキテクチャ設計書.md) | 全体構成と設計判断 |
| [RAG 構成・データ登録ガイド](docs/RAG構成・データ登録ガイド.md) | RAG の仕組みと文書の登録方法 |
| [ロジック説明書](docs/ロジック説明書.md) | 主要ロジックの解説 |
| [システム学習ガイド](docs/システム学習ガイド.md) | コードレベルの学習資料 |

## 注意

- 学習用のプロジェクトです。本番利用は想定していません。
- API キーは `.env` に書き、公開リポジトリに含めないでください(`.gitignore` 済み)。
