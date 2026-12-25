🌐 [English](../en/llm-overview.md) | **日本語**

<style>.fig{page-break-inside:avoid;margin:10px 0}.fig svg{max-width:100%}h2{page-break-after:avoid}</style>

# LLM の全体像 — Transformer はどこで使われ、何をチューニングするのか

作成: 2026-12-09 / 対象: データサイエンス・Kaggle の経験はあるが、LLM の流れが頭の中でつながっていない人

> **この資料の確かさ**: 第0〜3章は LLM の一般知識です(⚠️。照合していない)。**第4章(実装編)は、2026-12-09 に取得して読んだソースコード(nanoGPT・PEFT・TRL・Transformers)と、取得した論文の表(Transformer 原論文・LoRA・Nucleus Sampling)に基づき、出典と行番号を付けています。いずれも実行はしていません**(再現結果は無い)。エビデンスを集めていない項目は「未収集」と書きました。Suzume の部分は、読んだコード(実行していない)に基づきます。

## 0. まず一枚で: LLM ができるまで

<div class="fig"><svg viewBox="0 0 760 280" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Yu Gothic, Meiryo, sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#455a64"/></marker></defs><rect x="10" y="50" width="138" height="70" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="79" y="81.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">① データ収集</text><text x="79" y="97.2" font-size="12"  text-anchor="middle" fill="#263238">Web・書籍・コード</text><line x1="149" y1="85" x2="156" y2="85" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="158" y="50" width="138" height="70" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="227" y="81.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">② トークナイズ</text><text x="227" y="97.2" font-size="12"  text-anchor="middle" fill="#263238">文字を数字の列に</text><line x1="297" y1="85" x2="304" y2="85" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="306" y="50" width="138" height="70" rx="8" fill="#e3f2fd" stroke="#1e88e5" stroke-width="1.5"/><text x="375" y="73.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">③ 事前学習</text><text x="375" y="89.2" font-size="12"  text-anchor="middle" fill="#263238">次の語を当てる</text><text x="375" y="105.2" font-size="12"  text-anchor="middle" fill="#263238">(自己教師あり)</text><line x1="445" y1="85" x2="452" y2="85" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="454" y="50" width="138" height="70" rx="8" fill="#e3f2fd" stroke="#1e88e5" stroke-width="1.5"/><text x="523" y="73.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">④ 追加学習</text><text x="523" y="89.2" font-size="12"  text-anchor="middle" fill="#263238">指示・好みに合わせる</text><text x="523" y="105.2" font-size="12"  text-anchor="middle" fill="#263238">(SFT・LoRA・DPO)</text><line x1="593" y1="85" x2="600" y2="85" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="602" y="50" width="138" height="70" rx="8" fill="#e8f5e9" stroke="#43a047" stroke-width="1.5"/><text x="671" y="73.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">⑤ 推論(使う)</text><text x="671" y="89.2" font-size="12"  text-anchor="middle" fill="#263238">プロンプトを入れて</text><text x="671" y="105.2" font-size="12"  text-anchor="middle" fill="#263238">1語ずつ生成</text><text x="380" y="28" font-size="15" text-anchor="middle" fill="#263238" font-weight="bold">LLM ができるまで(左から右へ)</text><rect x="306" y="136" width="286" height="8" rx="4" fill="#1e88e5"/><text x="449" y="162" font-size="12" text-anchor="middle" fill="#1565c0" font-weight="bold">重みが変わる区間(= 学習 / チューニング)</text><rect x="602" y="136" width="138" height="8" rx="4" fill="#43a047"/><text x="671" y="162" font-size="12" text-anchor="middle" fill="#2e7d32" font-weight="bold">重みは固定</text><text x="10" y="200" font-size="12" text-anchor="start" fill="#37474f" >③ 重みを一から作る。最も高コスト(大量のGPUと時間)。</text><text x="10" y="220" font-size="12" text-anchor="start" fill="#37474f" >④ 作った重みを少し直す。比較的低コスト。「チューニング」と呼ばれるのは主にここ。</text><text x="10" y="240" font-size="12" text-anchor="start" fill="#37474f" >⑤ 重みはそのまま。入力(プロンプト・RAG・ツール)と生成の設定で結果を変える。</text><text x="10" y="266" font-size="11" text-anchor="start" fill="#607d8b" >※ 色: 灰=データ準備 / 青=学習(重みが変わる) / 緑=使う(重みは固定)</text></svg></div>

- **LLM = 「次の語を当てる」巨大な関数**。それを作る(③)、使い道に合わせて直す(④)、使う(⑤)の3段階で見ると整理できる。
- 「Transformer」は、③④⑤すべての**中身(関数の形)**。独立した段階ではない。
- 「チューニング」と言うときは、④(重みを少し直す)のことも、⑤(重みを変えず入力を工夫する)のことも指す。**どちらの話かを最初に確認する**と混乱しない。

| 段階 | 何をする | Transformer との関係 | 重さ(目安) |
|---|---|---|---|
| ① データ収集 | 文章・コードを集め、重複・低品質を除く | なし | 人手とストレージ |
| ② トークナイズ | 文字列を、語彙表の番号の列に変える(例: 「機械学習」→ 3つの番号) | なし(前処理)。語彙数が埋め込みと出力の大きさを決める | 軽い |
| ③ 事前学習 | 大量の文で「次のトークン」を当てる学習。誤差は交差エントロピー | **重みを一から作る場所** | 非常に重い(⚠️) |
| ④ 追加学習 | 指示と答えのペア(SFT)や、人の好み(RLHF・DPO)で重みを直す | 作った重みを更新(全部または一部) | ③よりずっと軽い(⚠️) |
| ⑤ 推論 | プロンプトを入れ、1トークンずつ生成する | 重みは固定のまま、順方向に計算するだけ | 利用ごとに計算 |

## 1. Transformer は、どこにあるのか

<div class="fig"><svg viewBox="0 0 760 530" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Yu Gothic, Meiryo, sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#455a64"/></marker></defs><text x="380" y="22" font-size="15" text-anchor="middle" fill="#263238" font-weight="bold">Transformer(デコーダ型LLM)の構造</text><rect x="45" y="38" width="250" height="34" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="170" y="59.2" font-size="12"  text-anchor="middle" fill="#263238">入力: トークン番号の列</text><line x1="170" y1="72" x2="170" y2="88" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="88" width="250" height="40" rx="8" fill="#fff3e0" stroke="#fb8c00" stroke-width="1.5"/><text x="170" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">埋め込み(Embedding)</text><text x="170" y="120.2" font-size="12"  text-anchor="middle" fill="#263238">番号 → ベクトル(+位置情報)</text><line x1="170" y1="128" x2="170" y2="146" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="31" y="146" width="278" height="262" rx="10" fill="none" stroke="#1e88e5" stroke-width="2" stroke-dasharray="6 4"/><text x="37" y="164" font-size="12" text-anchor="start" fill="#1565c0" font-weight="bold">このブロックを N 層 積む</text><rect x="45" y="172" width="250" height="30" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="170" y="191.2" font-size="12"  text-anchor="middle" fill="#263238">LayerNorm(正規化)</text><line x1="170" y1="202" x2="170" y2="214" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="214" width="250" height="48" rx="8" fill="#e3f2fd" stroke="#1e88e5" stroke-width="1.5"/><text x="170" y="234.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">Self-Attention(注意)</text><text x="170" y="250.2" font-size="12"  text-anchor="middle" fill="#263238">どの過去の語を見るか決める</text><line x1="170" y1="262" x2="170" y2="274" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="274" width="250" height="24" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="170" y="289.85" font-size="11"  text-anchor="middle" fill="#263238">+ 残差(足し合わせ)</text><line x1="170" y1="298" x2="170" y2="308" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="308" width="250" height="30" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="170" y="327.2" font-size="12"  text-anchor="middle" fill="#263238">LayerNorm(正規化)</text><line x1="170" y1="338" x2="170" y2="348" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="348" width="250" height="44" rx="8" fill="#f3e5f5" stroke="#8e24aa" stroke-width="1.5"/><text x="170" y="366.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">FFN(全結合×2層)</text><text x="170" y="382.2" font-size="12"  text-anchor="middle" fill="#263238">各位置を個別に変換</text><line x1="170" y1="408" x2="170" y2="424" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="424" width="250" height="34" rx="8" fill="#fff3e0" stroke="#fb8c00" stroke-width="1.5"/><text x="170" y="445.2" font-size="12"  text-anchor="middle" fill="#263238">最終 Norm → 出力ヘッド</text><line x1="170" y1="458" x2="170" y2="474" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="474" width="250" height="40" rx="8" fill="#e8f5e9" stroke="#43a047" stroke-width="1.5"/><text x="170" y="490.2" font-size="12"  text-anchor="middle" fill="#263238">語彙の全単語のスコア(logits)</text><text x="170" y="506.2" font-size="12"  text-anchor="middle" fill="#263238">→ softmax → 次の語の確率</text><line x1="309" y1="108" x2="324" y2="108" stroke="#78909c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="330" y="104" font-size="12" text-anchor="start" fill="#37474f" >埋め込み表: 「語彙数 × 次元」の表。学習で更新される</text><text x="330" y="120" font-size="12" text-anchor="start" fill="#37474f" >位置情報(RoPE等 ⚠️)で「何番目の語か」を足す</text><line x1="309" y1="238" x2="324" y2="238" stroke="#78909c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="330" y="226" font-size="12" text-anchor="start" fill="#37474f" >Attention: 各語が Q(問い)を出し、過去の語の K(鍵)と</text><text x="330" y="242" font-size="12" text-anchor="start" fill="#37474f" >照合して重み付け、V(値)を混ぜる。重み行列 Wq Wk Wv Wo</text><text x="330" y="258" font-size="12" text-anchor="start" fill="#c62828" >系列が長いと計算が 長さの2乗 で増える(⚠️一般知識)</text><line x1="309" y1="370" x2="324" y2="370" stroke="#78909c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="330" y="360" font-size="12" text-anchor="start" fill="#37474f" >FFN: 次元を広げて戻す2層のMLP。パラメータの大半は</text><text x="330" y="376" font-size="12" text-anchor="start" fill="#37474f" >ここ(標準的な構成でおよそ2/3 ⚠️一般知識)。「知識」を</text><text x="330" y="392" font-size="12" text-anchor="start" fill="#37474f" >蓄える場所だと言われる(解釈は研究中 ⚠️)</text><line x1="309" y1="490" x2="324" y2="490" stroke="#78909c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="330" y="486" font-size="12" text-anchor="start" fill="#37474f" >次の語の確率分布。ここから1語選ぶのが「サンプリング」</text><text x="330" y="300" font-size="12" text-anchor="start" fill="#37474f" >※ 残差(足し合わせ)があるので、層を深く積んでも</text><text x="330" y="316" font-size="12" text-anchor="start" fill="#37474f" >学習が安定する(一般知識 ⚠️)</text></svg></div>

読み方(上から下へ、1回の計算の流れ):

1. **入力**: トークン番号の列(例: 「今日は」→ [8821, 304, ...])。
2. **埋め込み**: 番号を、数百〜数千次元のベクトルに変える表引き。この表も学習される。位置の情報も足す。
3. **ブロックを N 層積む**(N は数十層が多い ⚠️)。1ブロックは、「Attention → FFN」の2段で、それぞれに正規化と残差(足し合わせ)が付く。
   - **Attention**: 「この語は、過去のどの語を見て決めるか」を計算する。問い(Q)・鍵(K)・値(V)の3つの行列で、過去の語の情報を混ぜる。**語と語の関係を扱う部分**。
   - **FFN**: 位置ごとに独立に、次元を広げて戻す小さなMLP。**パラメータの大半がここにある**(標準的な構成でおよそ2/3。nanoGPT のコードから計算で確認。4.3)。
4. **出力ヘッド**: 最後のベクトルを、語彙の全単語のスコアにする。softmax で確率にし、次の語を選ぶ。

**「LLM のサイズ(7B など)」とは**、この図のすべての重みの数(B = 10億)。層の数・次元・語彙数・FFN の広さで決まる(⚠️一般知識)。

**よくある混乱**
- 「Transformer = Attention だけ」ではない。FFN・正規化・残差も含む。パラメータは FFN に多い。
- 「GPT 型」は、図の構造(過去だけを見る**デコーダ型**)。BERT 型(前後を見る**エンコーダ型**)とは用途が違う(⚠️)。今の対話型 LLM の多くはデコーダ型。

## 2. 1語を生成する流れ(推論)

<div class="fig"><svg viewBox="0 0 760 280" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Yu Gothic, Meiryo, sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#455a64"/></marker></defs><text x="380" y="26" font-size="15" text-anchor="middle" fill="#263238" font-weight="bold">1語を作るごとに、この流れを1周する(推論)</text><rect x="10" y="60" width="124" height="64" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="72" y="88.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">プロンプト</text><text x="72" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">(あなたの入力)</text><line x1="135" y1="92" x2="156" y2="92" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="158" y="60" width="124" height="64" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="220" y="88.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">トークン化</text><text x="220" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">文字→番号の列</text><line x1="283" y1="92" x2="304" y2="92" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="306" y="60" width="124" height="64" rx="8" fill="#e3f2fd" stroke="#1e88e5" stroke-width="1.5"/><text x="368" y="88.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">モデル(N層)</text><text x="368" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">Transformerを通す</text><line x1="431" y1="92" x2="452" y2="92" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="454" y="60" width="124" height="64" rx="8" fill="#fff3e0" stroke="#fb8c00" stroke-width="1.5"/><text x="516" y="88.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">確率分布</text><text x="516" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">次の語の候補と確率</text><line x1="579" y1="92" x2="600" y2="92" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="602" y="60" width="124" height="64" rx="8" fill="#e8f5e9" stroke="#43a047" stroke-width="1.5"/><text x="664" y="80.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">サンプリング</text><text x="664" y="96.2" font-size="12"  text-anchor="middle" fill="#263238">temperature/top-p</text><text x="664" y="112.2" font-size="12"  text-anchor="middle" fill="#263238">で1語選ぶ</text><path d="M 664 126 L 664 190 L 74 190 L 74 128" fill="none" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><text x="370" y="184" font-size="12" text-anchor="middle" fill="#263238" font-weight="bold">選んだ語を入力の末尾に足して、もう一度(終了トークンが出るまで繰り返す)</text><text x="10" y="222" font-size="12" text-anchor="start" fill="#37474f" >・KV キャッシュ: 過去の語の K・V を保存して、毎回の再計算を省く(推論の高速化の基本。メモリを食う ⚠️一般知識)</text><text x="10" y="242" font-size="12" text-anchor="start" fill="#37474f" >・temperature を上げる → 確率の低い語も選ばれやすい(多様) / 下げる → 最も確率の高い語に寄る(安定)</text><text x="10" y="262" font-size="12" text-anchor="start" fill="#37474f" >・top-p / top-k: 確率の上位の候補だけから選ぶ。ここは「重みを変えない」チューニング</text></svg></div>

- ③の学習のときは「正解の次の語」を当てる。⑤の推論では、**自分が出した語を入力に足して、また1語出す**。だから、長い文章の生成は、1語ずつの繰り返し。
- **サンプリング**(temperature・top-p)は、確率の分布からどう1語を選ぶか。**重みを変えない調整**で、出力の安定と多様さが変わる。
- **コンテキスト長**: 一度に入れられるトークンの上限。Attention は長さが増えるほど重くなる(⚠️)。

## 3. 「チューニング」の地図 — 何を、何で変えるのか

<div class="fig"><svg viewBox="0 0 760 420" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Yu Gothic, Meiryo, sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#455a64"/></marker></defs><text x="380" y="22" font-size="15" text-anchor="middle" fill="#263238" font-weight="bold">「チューニング」の地図 — どこを変えるか(上ほど安い・軽い)</text><text x="10" y="50" font-size="12" text-anchor="start" fill="#607d8b" font-weight="bold">方法</text><text x="190" y="50" font-size="12" text-anchor="start" fill="#607d8b" font-weight="bold">重み</text><text x="280" y="50" font-size="12" text-anchor="start" fill="#607d8b" font-weight="bold">コスト(長いほど高い)</text><text x="540" y="50" font-size="12" text-anchor="start" fill="#607d8b" font-weight="bold">用意するもの</text><rect x="6" y="60" width="748" height="38" rx="6" fill="#ffffff" stroke="#e0e0e0"/><text x="12" y="84" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">プロンプト・Few-shot</text><text x="190" y="84" font-size="12" text-anchor="start" fill="#37474f" >変えない</text><rect x="280" y="70" width="36" height="18" rx="4" fill="#43a047" opacity="0.85"/><text x="540" y="84" font-size="11.5" text-anchor="start" fill="#37474f" >指示文・例を書く</text><rect x="6" y="104" width="748" height="38" rx="6" fill="#fafafa" stroke="#e0e0e0"/><text x="12" y="128" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">生成の設定</text><text x="190" y="128" font-size="12" text-anchor="start" fill="#37474f" >変えない</text><rect x="280" y="114" width="36" height="18" rx="4" fill="#43a047" opacity="0.85"/><text x="540" y="128" font-size="11.5" text-anchor="start" fill="#37474f" >temperature・top-p・最大長</text><rect x="6" y="148" width="748" height="38" rx="6" fill="#ffffff" stroke="#e0e0e0"/><text x="12" y="172" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">RAG・ツール呼び出し</text><text x="190" y="172" font-size="12" text-anchor="start" fill="#37474f" >変えない</text><rect x="280" y="158" width="72" height="18" rx="4" fill="#43a047" opacity="0.85"/><text x="540" y="172" font-size="11.5" text-anchor="start" fill="#37474f" >文書DB・検索・関数を足す</text><rect x="6" y="192" width="748" height="38" rx="6" fill="#fafafa" stroke="#e0e0e0"/><text x="12" y="216" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">LoRA など(PEFT)</text><text x="190" y="216" font-size="12" text-anchor="start" fill="#37474f" >一部を足す</text><rect x="280" y="202" width="108" height="18" rx="4" fill="#1e88e5" opacity="0.85"/><text x="540" y="216" font-size="11.5" text-anchor="start" fill="#37474f" >指示応答ペア(数百〜数万件 ⚠️)</text><rect x="6" y="236" width="748" height="38" rx="6" fill="#ffffff" stroke="#e0e0e0"/><text x="12" y="260" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">フル微調整(SFT)</text><text x="190" y="260" font-size="12" text-anchor="start" fill="#37474f" >全部変える</text><rect x="280" y="246" width="144" height="18" rx="4" fill="#1e88e5" opacity="0.85"/><text x="540" y="260" font-size="11.5" text-anchor="start" fill="#37474f" >指示応答ペア(多め)</text><rect x="6" y="280" width="748" height="38" rx="6" fill="#fafafa" stroke="#e0e0e0"/><text x="12" y="304" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">好み調整(RLHF/DPO)</text><text x="190" y="304" font-size="12" text-anchor="start" fill="#37474f" >全部/一部</text><rect x="280" y="290" width="180" height="18" rx="4" fill="#8e24aa" opacity="0.85"/><text x="540" y="304" font-size="11.5" text-anchor="start" fill="#37474f" >「良い/悪い」の比較ペア</text><rect x="6" y="324" width="748" height="38" rx="6" fill="#ffffff" stroke="#e0e0e0"/><text x="12" y="348" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">事前学習</text><text x="190" y="348" font-size="12" text-anchor="start" fill="#37474f" >一から作る</text><rect x="280" y="334" width="216" height="18" rx="4" fill="#e53935" opacity="0.85"/><text x="540" y="348" font-size="11.5" text-anchor="start" fill="#37474f" >大量のテキスト(数兆語級 ⚠️)</text><text x="10" y="386" font-size="12" text-anchor="start" fill="#37474f" >・ふつうの業務で最初に試すのは上の3行(重みを変えない)。足りなければ LoRA、それでも駄目なら本格的な微調整。</text><text x="10" y="406" font-size="12" text-anchor="start" fill="#37474f" >・事前学習は、個人・小チームでは通常やらない(Suzume のようにやる例もあるが、性能は未公表)。</text></svg></div>

### 3.1 重みを変えない方法(まずここから)
| 方法 | 何をする | 向く目的 | 向かない目的 |
|---|---|---|---|
| プロンプト・Few-shot | 指示や例を文脈に入れる | 形式・口調・簡単なタスク | 長い知識を覚えさせる |
| RAG(検索拡張) | 質問に関係する文書を検索して、プロンプトに足す | 最新・社内の知識を使う | 口調や推論の癖を変える |
| ツール呼び出し | 計算・検索・APIを呼ばせる | 正確な計算・外部の操作 | — |
| 生成の設定 | temperature・top-p・最大長 | 安定 / 多様の調整 | 知識の追加 |

### 3.2 重みを変える方法
| 方法 | 変えるもの | 準備するデータ | 目的の例 |
|---|---|---|---|
| **SFT**(教師あり微調整) | 全重み(または一部) | 「指示 → 望ましい答え」のペア | 口調・形式・特定タスクに合わせる |
| **LoRA / PEFT** | 元の重みは固定し、小さな追加行列(低ランク)だけを学習 | 同上 | 少ないGPUで SFT 相当 |
| **RLHF / DPO** | 好みの比較(「Aの方が良い」)で重みを直す | 同じ質問への、良い答えと悪い答えのペア | 安全性・好まれる答え方 |
| **事前学習** | 全重みを一から | 大量のテキスト | 新しい基盤モデルを作る |

**学習で調整する値(ハイパーパラメータ)**: 学習率・バッチサイズ・エポック数。LoRA は、追加行列の大きさ(ランク r)と、どの層に付けるか(⚠️一般知識)。

**どれを選ぶかの目安(⚠️私の整理)**
- 知識が足りない → **RAG**。微調整で新しい事実を詰め込むのは、忘れやすく、更新も大変。
- 口調・出力形式・専門分野の言い回し → **プロンプト → LoRA/SFT**。
- 安全性・好みの調整 → **DPO など**。
- 遅い・重い → **量子化(重みの桁数を落とす)・蒸留(大きなモデルの答えで小さなモデルを学習)**。

## 4. 実装編 — 何を、どのコードで書くのか(再現のための資料)

### 4.1 参照実装と、再現の前提
| 項目 | 内容 | 確かさ |
|---|---|---|
| 参照実装 | **nanoGPT**(Andrej Karpathy。MIT ライセンス)<https://github.com/karpathy/nanoGPT>。`model.py` が約330行で GPT 全体、`train.py` が約340行で学習ループ | 2026-12-09 にソースを取得して全文を読んだ。master の最新コミット `3adf61e`(2025-11-12)の時点。**実行はしていない** |
| LoRA の実装 | **PEFT**(Hugging Face)<https://github.com/huggingface/peft> の `src/peft/tuners/lora/layer.py` と `config.py` | 同上(main ブランチを取得して読んだ。コミットは未記録) |
| DPO の実装 | **TRL**(Hugging Face)<https://github.com/huggingface/trl> の `trl/trainer/dpo_trainer.py` と `dpo_config.py` | 同上 |
| サンプリングの実装 | **Transformers** の `generation/logits_process.py` | 同上 |
| 環境(README より) | `pip install torch numpy transformers datasets tiktoken wandb tqdm`(nanoGPT README 22行目) | README の記載。**実行して確認していない** |

**この章の行番号は、上の取得時点のファイルのもの**。リポジトリは更新されるので、再現するときは同じコミットを指定する(例: `git clone https://github.com/karpathy/nanoGPT && git checkout 3adf61e`。⚠️ チェックアウト手順は一般的な git の使い方で、未実行)。

> nanoGPT は **GPT-2 型**(位置情報は学習する埋め込み `wpe`、活性化は GELU、LayerNorm)。最近の Llama 系は、位置情報に RoPE、正規化に RMSNorm、FFN に SwiGLU を使う(⚠️一般知識。ここで確認していない)。「構造の考え方」は同じだが、部品が違う。

### 4.2 図の各部分は、どのコードか(nanoGPT)
| 図の部分 | ファイル:行 | 何をしているか |
|---|---|---|
| 埋め込み(語+位置) | model.py:126-133, 177-179 | `wte`(語彙数×次元)と `wpe`(最大長×次元)を足す |
| ブロック(N層) | model.py:94-106, 180-181 | `x = x + attn(ln_1(x))` → `x = x + mlp(ln_2(x))`。これを `n_layer` 回 |
| Attention | model.py:29-76 | Q・K・V を1つの線形層で作り、ヘッドに分け、因果マスク付きで注意を計算 |
| FFN | model.py:78-92 | `n_embd → 4×n_embd → n_embd`(GELU) |
| 出力ヘッドと損失 | model.py:133, 186-187 | `lm_head`(語彙数のスコア)と、交差エントロピー |
| 語の重みの共有 | model.py:138 | 入力の埋め込み表と出力ヘッドを同じ重みにする(weight tying) |
| 次語予測の教師データ | train.py:123-125 | 入力 `x = data[i : i+T]`、正解 `y = data[i+1 : i+1+T]`(1つずらす) |
| 学習率のスケジュール | train.py:231-242 | 線形ウォームアップ → コサイン減衰 |
| 勾配の累積とクリップ | train.py:292-309 | 小さいバッチを何回か足してから更新。勾配のノルムを 1.0 に制限 |
| オプティマイザ | model.py:263-287 | AdamW。2次元以上の重みだけ weight decay(バイアス・正規化には掛けない) |
| 推論(サンプリング) | model.py:305-330 | temperature・top-k・softmax・multinomial |

### 4.3 コードで確認する(意図 → コード → 解説)

**① 1ブロックの本体(Pre-LN)** — Transformer の「ブロックを積む」の正体は、この4行。
```python
# model.py:103-106(nanoGPT。MIT)
def forward(self, x):
    x = x + self.attn(self.ln_1(x))
    x = x + self.mlp(self.ln_2(x))
    return x
```
- **解説**: 正規化(`ln_1`)を **Attention の前**に置き、その出力を元の `x` に足す(残差)。これが **Pre-LN**。原論文は正規化を足したあとに置く Post-LN だった。Pre-LN は初期の勾配が安定し、ウォームアップなしでも学習できるとされる(Xiong ら。下の4.4)。

**② Attention の核** — 「問い・鍵・値」を作り、因果マスク付きで注意を計算する。
```python
# model.py:56-59, 64(抜粋)
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)          # 1回の線形層で Q,K,V を作る
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # ヘッドに分ける
...
y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=..., is_causal=True)
```
- **解説**: `is_causal=True` で、各位置が**未来の語を見ない**ようにマスクする。ヘッド数 `n_head` は、次元 `n_embd` を等分する数(1ヘッドの次元 = `n_embd / n_head`)。

**③ FFN**
```python
# model.py:82-91(抜粋)
self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
self.gelu   = nn.GELU()
self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
```
- **解説**: 次元を **4倍に広げて戻す**。ここで、**パラメータの割合が計算できる**(次の表)。

**パラメータ数をコードから数える**(私の計算。`bias=False`、GPT-2 小型設定: `n_embd=768, n_layer=12, vocab=50304, block_size=1024`)
| 部品 | 式 | 個数 |
|---|---|---|
| Attention(1層) | `c_attn` 3d² + `c_proj` d² = 4d² | 2,359,296 |
| FFN(1層) | `c_fc` 4d² + `c_proj` 4d² = 8d² | 4,718,592 |
| 1ブロック(+LayerNorm 2つ) | 12d² + 2d | 7,079,424 |
| 12ブロック | | 84,953,088 |
| 語の埋め込み `wte`(出力ヘッドと共有) | 50304 × 768 | 38,633,472 |
| 位置の埋め込み `wpe` | 1024 × 768 | 786,432 |
| 合計(最終 LayerNorm 768 を含む) | | 124,373,760(約1.24億。READMEの「124M」と一致) |

→ **1ブロックの FFN の割合 = 8d² ÷ (12d²+2d) = 約 66.7%**(=約2/3)。前に「パラメータの大半は FFN。標準でおよそ2/3」と書いたのは、**このコードの計算で裏づけられる**(ただし FFN を4倍に広げる標準構成での話。SwiGLU 等の構成では割合が変わる ⚠️)。語の埋め込みも約3,863万と大きい(全体の約31%)ので、**小さいモデルほど埋め込みの割合が増える**。

**④ 推論のサンプリング** — temperature と top-k は、たった数行。
```python
# model.py:318-326(抜粋)
logits = logits[:, -1, :] / temperature                    # 最後の位置のスコアを temperature で割る
if top_k is not None:
    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
    logits[logits < v[:, [-1]]] = -float('Inf')            # 上位 k 個以外を除外
probs = F.softmax(logits, dim=-1)
idx_next = torch.multinomial(probs, num_samples=1)         # 確率に従って1つ選ぶ
```
- **解説**: temperature で**割る**ので、1より大きいとスコアの差が縮み(平らになる=ばらける)、1より小さいと差が広がる(尖る=安定)。top-p は、Hugging Face の `TopPLogitsWarper`(`logits_process.py:502-`)で、確率の累積が `top_p` に達するまでの候補だけを残す(`cumulative_probs <= (1 - top_p)` の語を除外)。

**⑤ 学習率スケジュール**
```python
# train.py:231-242(抜粋)
if it < warmup_iters:      return learning_rate * (it + 1) / (warmup_iters + 1)   # 線形ウォームアップ
if it > lr_decay_iters:    return min_lr
decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))                              # コサイン減衰
return min_lr + coeff * (learning_rate - min_lr)
```
- **解説**: 最初の `warmup_iters` ステップで学習率を 0 から `learning_rate` まで上げ、その後コサインで `min_lr` まで下げる。`train.py` の既定値は `learning_rate=6e-4`、`warmup_iters=2000`、`min_lr=6e-5`(最大の 1/10。コメントで Chinchilla を参照)。

**⑥ LoRA の実体(PEFT)** — 「元の重みは固定、小さな2つの行列だけ学習」の実装。
```python
# peft/tuners/lora/layer.py:267-268, 285, 1212(抜粋)
self.lora_A[adapter_name] = nn.Linear(self.in_features, r, bias=False)     # 入力次元 → r
self.lora_B[adapter_name] = nn.Linear(r, self.out_features, bias=lora_bias) # r → 出力次元
self.scaling[adapter_name] = lora_alpha / r                                  # (use_rslora なら lora_alpha / sqrt(r))
...
result = result + lora_B(lora_A(dropout(x))) * scaling                       # 元の層の出力に足す
```
- **解説**: 元の線形層の出力 `result` に、**低ランクの経路 B(A(x)) × scaling**を足す。学習するのは `A` と `B` だけで、1つの層あたりの追加パラメータは **r × (入力次元 + 出力次元)**。初期値は `B = 0`(layer.py:375 付近)なので、**学習の開始時は元のモデルと同じ出力**。PEFT の既定値は `r=8`、`lora_alpha=8`、`lora_dropout=0.0`(config.py:708, 728, 729)。

**⑦ DPO の損失(TRL)**
```python
# trl/trainer/dpo_trainer.py:1495-1516(抜粋)
delta_score = chosen_scores - rejected_scores            # 「良い答え」と「悪い答え」の差
per_sequence_loss = -F.logsigmoid(self.beta * delta_score)  # loss_type="sigmoid" のとき
```
- **解説**: 良い答えのスコアを悪い答えより高くする、という**二値分類の損失**。`beta`(既定 0.1。dpo_config.py)は、元のモデルからどれだけ離れてよいかの強さ。`chosen_scores` は、変数名(`chosen_logratios`)から、学習中のモデルと**基準モデル**の対数確率の比(logratio)と読める(定義の行は未確認 ⚠️)。DPO の既定の学習率は `1e-6`で、Hugging Face の学習設定の既定 `5e-5` より小さい(dpo_config.py:155 のコメント)。

**⑧ LoRA を自分のモデルに付ける最小の例(私が書いた。未実行)**
```python
from peft import LoraConfig, get_peft_model
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                    target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(base_model, config)   # base_model は transformers で読み込んだ因果LM
model.print_trainable_parameters()           # 学習する割合の確認
```
- **意図**: 注意の Q・V の線形層にだけ LoRA を付け、学習するパラメータを元の数%以下に抑える。
- **解説**: `r`・`lora_alpha`・`lora_dropout`・`target_modules` は、PEFT の `LoraConfig` の引数(config.py で名前を確認。**この例の実行・値の妥当性は未確認**)。`target_modules` の名前は**モデルごとに違う**(Llama 系は `q_proj`/`v_proj`。nanoGPT は Q・K・V が1つの `c_attn` なので、`c_attn` を指定する ⚠️)。

### 4.4 「ここを変えると何が起きるか」(エビデンスつき)

**A. モデルの形(Transformer の原論文 Table 3。英独翻訳。値は開発セット)**
出典: Vaswani ら "Attention Is All You Need"(arXiv 1706.03762)の Table 3。ar5iv の HTML から表を取り出して確認した(<https://ar5iv.labs.arxiv.org/html/1706.03762>)。基準(base): N=6, d_model=512, d_ff=2048, h=8, d_k=64, dropout=0.1, ε_ls=0.1 → **PPL 4.92、BLEU 25.8、65百万パラメータ**。PPL は低いほど良く、BLEU は高いほど良い。

| 変えたもの | 値 | PPL | BLEU | パラメータ | 読み取り |
|---|---|---|---|---|---|
| ヘッド数 h(計算量一定) | 1 | 5.29 | 24.9 | — | 1ヘッドは、最良より BLEU が0.9低い |
| | 4 / 16 / 32 | 5.00 / 4.91 / 5.01 | 25.5 / 25.8 / 25.4 | — | 多すぎても下がる |
| 鍵の次元 d_k | 16 / 32 | 5.16 / 5.01 | 25.1 / 25.4 | 58M / 60M | **d_k を小さくすると品質が落ちる** |
| 層数 N | 2 / 4 / 8 | 6.11 / 5.19 / 4.88 | 23.7 / 25.3 / 25.5 | 36M / 50M / 80M | PPL は層が多いほど良いが、**BLEU は N=8(25.5)が基準(N=6、25.8)より低い**。PPL と BLEU が一致しない |
| d_model | 256 / 1024 | 5.75 / 4.66 | 24.5 / 26.0 | 28M / 168M | 大きいほど良いが、パラメータが増える |
| d_ff | 1024 / 4096 | 5.12 / 4.75 | 25.4 / 26.2 | 53M / 90M | FFN は大きいほど良い |
| dropout | 0.0 / 0.2 | 5.77 / 4.95 | 24.6 / 25.5 | — | **0 だと悪化**(この設定では) |
| ラベル平滑化 ε_ls | 0.0 / 0.2 | 4.67 / 5.47 | 25.3 / 25.7 | — | **PPL は悪化するが BLEU は上がる**(PPL だけで良し悪しを決めない) |
| 位置の表現 | 学習する埋め込み(sinusoid の代わり) | 4.92 | 25.7 | — | ほぼ同じ(nanoGPT は学習する埋め込みを使う) |

- **使い方**: 「何を大きくすると何が良くなり、何が増えるか」の相場がつかめる。**ただし、これは 2017年の翻訳モデル(約6500万パラメータ)の結果**で、現代の大規模 LLM にそのまま当てはまるかは別の話(⚠️)。

**B. 学習の設定**
| 変えるもの | 何が起きるか | エビデンス | 確かさ |
|---|---|---|---|
| **ウォームアップ(学習率を最初に上げる期間)** | Post-LN では必要。**Pre-LN ならなくても、同程度の結果で、学習時間とチューニングが減る** | Xiong ら arXiv 2002.04745 のアブストラクト(ar5iv で全文を取得)。nanoGPT のブロックは Pre-LN(model.py:104)で、作者のコメントも「ウォームアップは、なくてもよいかも」(config/train_shakespeare_char.py) | 論文の主張(アブストラクトを確認)。nanoGPT で試していない |
| **モデルサイズとデータ量の比** | 計算量が決まっているとき、**モデルサイズと学習トークン数は同じ比率で増やすのが最適**(サイズが2倍なら、トークンも2倍) | Hoffmann ら(Chinchilla)arXiv 2203.15556 のアブストラクト。nanoGPT も、`lr_decay_iters` と `min_lr` のコメントで Chinchilla を参照(train.py:67-68) | 論文の主張(アブストラクトを確認) |
| **dropout** | 事前学習では 0 でよく、微調整では 0.1 以上を試す | nanoGPT train.py:55 のコメント(作者の経験則)。Vaswani Table 3(D)では dropout 0.0 が悪化 | 経験則+翻訳での実験 |
| **学習率・バッチサイズ・勾配クリップ** | — | **エビデンス未収集**。nanoGPT の既定値(lr=6e-4、バッチ=12×40ステップの累積、クリップ 1.0)は示せるが、変えたときの効果は未確認 | ⚠️ |

**C. 推論(生成)の設定 — 重みを変えない調整**
出典: Holtzman ら "The Curious Case of Neural Text Degeneration"(arXiv 1904.09751)の Table 1。ar5iv から取得(<https://ar5iv.labs.arxiv.org/html/1904.09751>)。WebText の文章の続きを生成し、人の文章と比べた。**人の値**: Perplexity 12.38、Self-BLEU4 0.31、Repetition 0.28%。

| 方法 | Perplexity | Self-BLEU4 | Repetition % | HUSE | 読み取り |
|---|---|---|---|---|---|
| Greedy(最大確率を選ぶ) | 1.50 | 0.50 | **73.66** | — | **同じ語句を繰り返す**(退化) |
| Beam b=16 | 1.48 | 0.44 | 28.94 | — | 繰り返しが多い |
| Pure Sampling(そのまま) | 22.73 | 0.28 | 0.22 | 0.67 | 人より「意外」すぎる(Perplexity が高い) |
| Sampling t=0.9 | 10.25 | 0.35 | 0.66 | 0.79 | temperature を下げると中間 |
| Top-k=40 | 6.88 | 0.39 | 0.78 | 0.19 | Perplexity が人より低く、HUSE も低い(0.19) |
| Top-k=40, t=0.7 | 3.48 | 0.44 | 8.86 | 0.08 | 絞って、さらに下げると繰り返しが増える |
| **Nucleus p=0.95** | 13.13 | 0.32 | 0.36 | **0.97** | 人の値に最も近い(論文の提案) |

- **読み取り**: 「確率の高い語だけ」を選ぶと**繰り返しに陥る**。かといってそのままサンプルすると**意外すぎる**。**top-p=0.95 は、人の文章の統計に近かった**(同論文の主張)。Hugging Face のコード内にも「実際の LLM は top_p を 0.9〜0.95 にする」という注記がある(logits_process.py の TopP の docstring)。
- **注意**: この表の実験に使ったモデルは、論文本文に GPT-2 Large を使うとあるが、**Table 1 が同じモデルかは未確認**(⚠️)。HUSE は、Top-k と Nucleus では補間で計算した値(表の注記)。**2019年の GPT-2 の結果で、最近のモデルでも同じかは別の話**(⚠️)。

**D. LoRA の設定(LoRA 原論文。GPT-3 175B。値は検証精度。Table 5・6)**
出典: Hu ら "LoRA"(arXiv 2106.09685)。ar5iv から取得(<https://ar5iv.labs.arxiv.org/html/2106.09685>)。

*どの重み行列に付けるか(学習するパラメータ数は18Mで揃えた。Table 5)*
| 付ける行列 | 階数 r | WikiSQL(±0.5%) | MultiNLI(±0.1%) |
|---|---|---|---|
| Wq のみ | 8 | 70.4 | 91.0 |
| Wk のみ | 8 | 70.0 | 90.8 |
| Wv のみ | 8 | 73.0 | 91.0 |
| Wo のみ | 8 | 73.2 | 91.3 |
| Wq, Wk | 4 | 71.4 | 91.3 |
| **Wq, Wv** | 4 | **73.7** | 91.3 |
| Wq, Wk, Wv, Wo | 2 | 73.7 | **91.7** |

*階数 r を変える(Table 6。WikiSQL の例)*
| 付ける行列 | r=1 | r=2 | r=4 | r=8 | r=64 |
|---|---|---|---|---|---|
| Wq のみ | 68.8 | 69.6 | 70.5 | 70.4 | 70.0 |
| Wq, Wv | 73.4 | 73.3 | 73.7 | 73.8 | 73.5 |
| Wq, Wk, Wv, Wo | 74.1 | 73.7 | 74.0 | 74.0 | 73.9 |

- **読み取り**: ①パラメータ数が同じなら、**1種類の行列に大きい r を割り当てるより、複数の行列に小さい r を割り当てる方がよい**(論文の記述)。②**r は1でも十分**な場合がある(Wq+Wv)が、Wq だけだと大きい r が要る。③**r を大きくしても伸びない**(r=8 と r=64 でほぼ同じ)。
- **注意**: GPT-3 175B のタスク(WikiSQL・MultiNLI)での結果。**小さいモデルや別のタスクで同じとは限らない**。論文自身も「全てのタスクで小さな r が効くとは期待しない」と書いている(特に、事前学習と別の言語など)。

**E. 好み調整(DPO)**
- 損失の式と既定値は、上の⑦のとおり(TRL のソースで確認)。DPO 論文のアブストラクトは、「RLHF より簡単で安定し、**大きなハイパーパラメータ調整が要らない**」と主張している(arXiv 2305.18290。ar5iv で取得)。
- **β を変えたときの効果の数値は、今回は収集していない**(⚠️エビデンス未収集)。必要なら、DPO 論文の実験の節か、TRL のドキュメントで探す。

### 4.5 再現の手順(nanoGPT。README の記載。**私は実行していない**)
| 段階 | コマンド(README の行) | 期待(README の記載) |
|---|---|---|
| 文字単位の小さい例を準備 | `python data/shakespeare_char/prepare.py`(40行目) | データが `train.bin`・`val.bin` になる |
| GPU で学習 | `python train.py config/train_shakespeare_char.py`(48行目) | 設定: 6層・6ヘッド・384次元・文脈256・dropout 0.2・lr 1e-3・5000ステップ(config ファイル) |
| 文章を生成 | `python sample.py --out_dir=out-shakespeare-char`(54行目) | シェイクスピア風の文字列(README:80行目付近) |
| CPU で縮小版 | `python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0`(85行目) | 約3分で、損失は約1.88(88行目) |
| GPT-2 の事前学習の再現 | README 112-121行目 | 8×A100 で約4日、損失は約2.85(README の記載) |
| 微調整 | `python train.py config/finetune_shakespeare.py`(163行目) | GPT-2 の重みから、一定の小さな学習率(3e-5)で20ステップ(config ファイル) |

**ノブを1つずつ変える実験の進め方(私の提案。⚠️実験計画であって、結果はまだない)**
1. 上の CPU 縮小版を基準にして、**1回に1つだけ**変える(例: `--n_layer=2/4/8`、`--n_head=1/4/8`、`--dropout=0.0/0.2`)。
2. 比べる指標は、`train.py` が出す **検証データの損失**(val loss)。**同じシード**で比べる(`train.py:106` で `torch.manual_seed(1337 + seed_offset)` 固定)。ただし、**途中評価で乱数の流れがずれる問題**は、第1回の論文 Silent Unpairing が扱っている。比較は複数のシードで見る。
3. 変えた値と、結果(val loss・時間)を表に残す。Vaswani の Table 3 と同じ形にすると、論文の値と比べられる。

## 5. 理解度チェック(答えは次ページ)

1. LLM の重みが「変わる」のは、①〜⑤のうちどこか。
2. パラメータの数が一番多いのは、Attention と FFN のどちらか(標準的な構成で)。
3. 「社内の最新の規定を答えさせたい」。まず何を試すか。
4. LoRA で学習するのは、元の重みか、追加の小さな行列か。
5. temperature を上げると、出力はどうなるか。
6. 長い文章の生成が「1語ずつ」なのは、なぜか。

<div style="page-break-before: always"></div>

### 答え
1. ③事前学習と④追加学習(⑤では変わらない)。
2. FFN(標準的な構成で、およそ2/3 ⚠️)。
3. **RAG**(重みを変えず、規定の文書を検索してプロンプトに足す)。
4. 追加の小さな行列(元の重みは固定)。
5. 確率の低い語も選ばれやすくなり、多様になる(安定性は下がる)。
6. 次の語の確率は、それまでの語に依存するので、出した語を入力に足して、また次を出すしかないから。

## 6. 用語

| 用語 | 意味(⚠️一般知識) |
|---|---|
| トークン | 語彙表の1単位。単語や文字の断片 |
| 埋め込み | トークン番号 → ベクトルの表 |
| Attention(Q・K・V) | 過去の語のどれを重視するかを、問い・鍵・値で計算する |
| FFN | 各位置を個別に変換する2層MLP。パラメータの大半 |
| ロジット / softmax | 語彙の全単語のスコア / それを確率にする関数 |
| 事前学習 / SFT / RLHF / DPO | 次の語の学習 / 指示応答での微調整 / 人の好みでの強化学習 / 比較ペアで直接最適化 |
| LoRA / PEFT | 低ランク追加行列だけを学習する、省メモリの微調整 |
| RAG | 検索で文書を足して答えさせる方法 |
| KV キャッシュ | 過去の K・V を保存して推論を速くする仕組み |
| コンテキスト長 | 一度に入れられるトークン数の上限 |

## 7. 参考

**取得して表や本文を読んだもの(2026-12-09)**
- Vaswani ら "Attention Is All You Need"(arXiv 1706.03762)Table 3 <https://ar5iv.labs.arxiv.org/html/1706.03762>
- Hu ら "LoRA"(arXiv 2106.09685)Table 5・6 <https://ar5iv.labs.arxiv.org/html/2106.09685>
- Holtzman ら "The Curious Case of Neural Text Degeneration"(arXiv 1904.09751)Table 1 <https://ar5iv.labs.arxiv.org/html/1904.09751>
- Xiong ら "On Layer Normalization in the Transformer Architecture"(arXiv 2002.04745)アブストラクトのみ <https://ar5iv.labs.arxiv.org/html/2002.04745>
- Hoffmann ら Chinchilla(arXiv 2203.15556)アブストラクトのみ <https://ar5iv.labs.arxiv.org/html/2203.15556>
- Rafailov ら DPO(arXiv 2305.18290)アブストラクトのみ <https://ar5iv.labs.arxiv.org/html/2305.18290>

**読んだソースコード(2026-12-09。いずれも実行していない)**
- nanoGPT(MIT)<https://github.com/karpathy/nanoGPT> — `model.py`・`train.py`・README・config(コミット 3adf61e)
- PEFT <https://github.com/huggingface/peft> — `tuners/lora/layer.py`・`config.py`
- TRL <https://github.com/huggingface/trl> — `trainer/dpo_trainer.py`・`dpo_config.py`
- Transformers <https://github.com/huggingface/transformers> — `generation/logits_process.py`

**未確認(arXiv 番号は私の記憶。開いていない)**
- InstructGPT(arXiv 2203.02155)
- RAG(arXiv 2005.11401)


