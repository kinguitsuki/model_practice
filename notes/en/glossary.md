🌐 **English** | [日本語](../glossary/用語表.md)

# Glossary

Whenever I ask "what is this term?", one row is added to the **per-date table**.
New date sections are added at the top.

---

## Contents

### By date (newest first)

- [2026-12-20](#2026-12-20) (2 terms)
- [2026-12-19](#2026-12-19) (18 terms)
- [2026-12-07](#2026-12-07) (7 terms)
- [2026-12-06](#2026-12-06) (7 terms)
- [2026-12-05](#2026-12-05) (5 terms)
- [2026-12-04](#2026-12-04) (45 terms)

### Implementation examples (click to jump)

- [Weight](glossary-examples.md#impl-重み)

### By domain (click a term to jump to its row)

- **Data science / LLM / Data and tokens**: [Token](#t-トークン) · [Tokenizer](#t-トークナイザ) · [BPE](#t-BPE) · [Vocabulary](#t-語彙) · [byte-fallback](#t-byte-fallback) · [Special token](#t-特殊トークン) · [EOS](#t-EOS) · [Streaming](#t-ストリーミング) · [memmap](#t-memmap)
- **Data science / LLM / Model structure**: [Transformer](#t-Transformer) · [Decoder-only](#t-デコーダのみ) · [Embedding](#t-埋め込み) · [Absolute position embedding](#t-絶対位置埋め込み) · [Weight tying](#t-重み共有) · [Causal mask](#t-因果マスク) · [RMSNorm](#t-RMSNorm) · [pre-norm](#t-pre-norm) · [QK-norm](#t-QK-norm) · [SwiGLU](#t-SwiGLU) · [Residual connection](#t-残差接続) · [Residual scaling](#t-残差のスケール) · [logits](#t-logits)
- **Data science / LLM / Training**: [Pretraining](#t-事前学習) · [SFT](#t-SFT) · [Loss mask](#t-損失マスク) · [Cross-entropy](#t-交差エントロピー) · [perplexity](#t-perplexity) · [Validation loss](#t-検証損失) · [Batch](#t-バッチ) · [Gradient accumulation](#t-勾配蓄積) · [AdamW](#t-AdamW) · [weight-decay](#t-weight-decay) · [Learning rate](#t-学習率) · [warmup](#t-warmup) · [Cosine decay](#t-余弦減衰) · [Gradient clipping](#t-勾配クリップ) · [Chinchilla-law](#t-Chinchilla-則)
- **Data science / LLM / Speed and memory**: [bf16](#t-bf16) · [autocast](#t-autocast) · [Activation checkpointing](#t-活性化チェックポイント) · [torch.compile](#t-torch.compile) · [Bucketing](#t-バケット) · [Packing](#t-パッキング) · [OOM](#t-OOM)
- **Data science / Machine learning / Basics**: [Weight](#t-重み)

- **Machine learning / Reservoir**: [NVAR](#t-NVAR) · [Fixed formula](#t-固定式) · [AR](#t-AR) · [ARX](#t-ARX) · [Window length](#t-窓長) · [Leak rate](#t-リーク率) · [Multi-timescale reservoir](#t-複数時定数リザバー) · [Spectral radius](#t-スペクトル半径) · [Time constant / half-life](#t-時定数) · [Reservoir computing](#t-リザバーコンピューティング) · [ESN](#t-ESN) · [Readout layer](#t-読み出し層)
- **Time series / Forecasting**: [Persistence forecast](#t-持続予測) · [Forecast horizon](#t-先読み幅)
- **Machine learning / Evaluation and statistics**: [Baseline](#t-ベースライン) · [RMSE](#t-RMSE) · [Confidence interval](#t-信頼区間) · [Block bootstrap](#t-ブロックブートストラップ) · [Pre-freezing](#t-事前固定) · [H1 / H2 / H3 verdict](#t-H1H2H3) · [Validation period / test period](#t-検証期間とテスト期間)
- **Machine learning / Regression**: [Ridge regression](#t-リッジ回帰)
- **Statistics / Regression**: [Error-term assumptions](#t-誤差項の仮定)
- **Statistics / Causality**: [Graphical modeling](#t-グラフィカルモデリング)
- **Machine learning / Anomaly detection**: [Anomaly detection](#t-異常検知) · [Time series](#t-時系列) · [Telemetry](#t-テレメトリ)
- **Quantum / Basics**: [Quantum computer](#t-量子コンピュータ) · [Annealing](#t-アニーリング) · [Gate-based](#t-ゲート式)
- **Data science / LLM / Basics**: [LLM](#t-LLM) · [RAG](#t-RAG)
- **OS / Virtualization**: [Windows editions](#t-Windowsのエディション) · [VM](#t-VM) · [Hyper-V](#t-Hyper-V) · [WSL](#t-WSL)
- **OS / Security**: [Smart App Control](#t-Smart-App-Control) · [DLL](#t-DLL) · [Code signing](#t-コード署名)

---

## 2026-12-20

**Column meanings**: "In one phrase" = the meaning. "General ⚠️" under Confidence means general knowledge of mine that I have not verified. Numbers are made-up examples for explanation.

### Domain: Statistics / Regression  `#statistics`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-誤差項の仮定"></a>Error-term assumptions (of regression analysis) | The assumptions made about the "deviations (errors)" left over after fitting a line or similar: independent, constant variance, mean 0, and, when producing intervals, close to a normal distribution | Even if you fit the line y = a + bx, the points deviate slightly from it. You assume those deviations are "random like a lottery draw each time, and of about the same size", and compute confidence intervals for a and b on that basis. If the assumption breaks, the conclusion goes wrong, e.g. the interval comes out narrower than it really is | In a time series, if the errors go +2, +3, +2, +3, always in the same direction, they are not independent (the previous error determines the next one). Even with 100 data points, there may be only about 30 points' worth of information, and the usual calculation gives intervals that are too narrow. The block bootstrap used in the experiment is a method for avoiding this problem | General knowledge (the topic of a pasted sentence; source unknown). Use in the experiment: private experiment code| General ⚠️ | #engineer #statistics #regression |

### Domain: Statistics / Causality  `#statistics`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-グラフィカルモデリング"></a>Graphical modeling (for estimating causal structure) | A way of representing relationships in data by drawing variables as points and relationships as lines. If you also estimate the direction of the lines, it becomes estimation of "what causes what" (causal structure) | Take "temperature", "ice cream sales" and "drowning accidents" as points and draw lines where there is a relationship. From the data you decide "which points are directly connected to which" by looking at conditional correlation (the relationship when another variable is held fixed). Sometimes even the direction cannot be determined (⚠️) | Ice cream sales and drowning accidents are correlated. But it can be explained by just two lines, temperature → ice cream and temperature → accidents, and among days with the same temperature the correlation disappears. → No line is drawn between ice cream and accidents (ice cream is not the cause of accidents) | General knowledge (the topic of a pasted sentence; source unknown) | General ⚠️ | #engineer #statistics #causal |

---

## 2026-12-19

**Column meanings**: "In one phrase" = the meaning. "General ⚠️" under Confidence means general knowledge of mine that I have not verified.

### Domain: Machine learning / Reservoir  `#machine-learning`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-NVAR"></a>NVAR (read letter by letter: "en-vee-ay-ar") | Nonlinear vector autoregression. A method that lines up past values, also uses their products as inputs, and predicts the next value by least squares. The "baseline" for reservoirs | Line up the most recent k numbers, add the products of every pair among them as additional inputs, and predict the next value with a straight-line fit (least squares). No random internal state is used | With the latest 3 values a, b, c, the inputs are the 9 terms a, b, c, a×a, a×b, a×c, b×b, b×c, c×c. Multiply each by a weight and add them up | private experiment code. The origin of the name is general knowledge | Implementation confirmed in the source. Name, origin and pronunciation are General ⚠️ (I expect most people say it letter by letter; I have not checked whether there is another reading) | #engineer #machine-learning #reservoir |
| <a id="t-固定式"></a>Fixed formula | A hand-written formula whose shape a human decides. Only a few values (such as the decay speed) are fitted to the data. The "hand-written baseline" to compare reservoirs against | For example a formula like "mood = previous mood × 0.9 + event strength × 0.5". A human decides the shape and only 0.9 and 0.5 are determined from data. A reservoir does not write the shape; it is generated automatically from a random circuit | With mood m and event e: m(t) = 0.9×m(t−1) + 0.5×e(t). To model habituation, make the 0.5 smaller the longer the same event continues | private experiment code | Structure confirmed in the source. Numerical example is made up for explanation | #engineer #machine-learning #reservoir |
| <a id="t-AR"></a>AR (autoregression; read "ay-ar") | The most basic method of predicting the next value as a "weighted sum" of past values | Like predicting today's temperature from yesterday's and the day before's in a weather forecast. No multiplication of values is used; only addition | Next value = 0.8 × current value + 0.2 × previous value (weights decided by least squares) | private experiment code | Implementation confirmed in the source. Name is General ⚠️ | #engineer #machine-learning #time-series |
| <a id="t-ARX"></a>ARX (read "ay-ar-ex") | AR with an additional series (an external input) | To predict electricity demand, use not only its own past but also temperature data as inputs | Past demand + past temperature → future demand | private experiment code | Implementation confirmed in the source. Name is General ⚠️ | #engineer #machine-learning #time-series |
| <a id="t-窓長"></a>Window length (window) | "How many past values" are used for prediction | If you predict using only the last 24 hours of data, the window length is 24 | With window length 3, you use the 3 values: now, one step back, two steps back | private experiment code | Implementation confirmed in the source. The term is General ⚠️ | #engineer #machine-learning #time-series |
| <a id="t-リーク率"></a>Leak rate (of a reservoir) | How much each reservoir unit is replaced in one step (0 to 1). The closer to 1, the faster it forgets; the smaller, the longer it remembers | Like the fraction of water in a tank that is replaced each time. If little is replaced, the old water stays for a long time | With leak rate 0.1, 10% new information is mixed with 90% old state. With 0.01, influence remains up to about 100 steps back | private experiment code | Implementation confirmed in the source. The analogy is General ⚠️ | #engineer #machine-learning #reservoir |
| <a id="t-複数時定数リザバー"></a>Multi-timescale reservoir | A reservoir that mixes units with different leak rates in a single reservoir. It holds both fast-changing and slow-changing parts at the same time | Each unit has a different "forgetting speed". It is the basis of a proposal to put emotion (fast), mood (medium) and personality (slow) into one | Assign each unit a different value within the leak-rate range 0.01–1 | private experiment code. The name "multi-timescale" is one used in this investigation | Implementation confirmed in the source. The name is a convenience of this investigation | #engineer #machine-learning #reservoir |
| <a id="t-スペクトル半径"></a>Spectral radius | A number that determines the strength of the connections inside the reservoir. If large, the state persists longer; if too large, it goes wild | A rough measure of how much of the previous state remains in the next one after one update. Values around 1 are often used (⚠️) | With radius 0.3, influence vanishes quickly; with 1.3, it tends to persist | private experiment code | Implementation confirmed in the source. The rule of thumb is General ⚠️ | #engineer #machine-learning #reservoir |
| <a id="t-時定数"></a>Time constant / half-life | The speed at which a change settles. The half-life is the time until the value halves | The time it takes for hot water to cool until the temperature difference is halved is the half-life | With a 3-day half-life: 1/2 after 3 days, 1/4 after 6 days, 1/8 after 9 days | General knowledge | General ⚠️ | #engineer #time-series #reservoir |

### Domain: Time series / Forecasting  `#time-series`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-持続予測"></a>Persistence forecast | The simplest prediction: answer "the current value simply continues" | Answering "same as today" for tomorrow's weather | If the current temperature is 20°C, predict 20°C one hour later too | private experiment code | Implementation confirmed in the source. Name is General ⚠️ | #engineer #time-series |
| <a id="t-先読み幅"></a>Forecast horizon (prediction horizon h) | How many steps ahead to predict | Decided like 1 hour ahead, 6 hours ahead, 24 hours ahead | With h=6, predict the value 6 hours from now | private experiment code | Implementation confirmed in the source. The term is General ⚠️ | #engineer #time-series |

### Domain: Machine learning / Evaluation and statistics  `#evaluation`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-ベースライン"></a>Baseline (reference method) | A method to compare against in order to measure how good a new method is | To check whether something is a new record, you first fix the previous record | Persistence forecast, AR and NVAR were used as baselines and compared with the reservoir | private experiment code| Implementation confirmed in the source. The term is General ⚠️ | #engineer #machine-learning #evaluation |
| <a id="t-RMSE"></a>RMSE (root mean squared error; read "ar-em-ess-ee") | The average size of how far predictions are from the correct values | Square the errors, average them, and take the square root to return to the original units. Large misses are weighted heavily | With errors 3 and 4, √((9+16)/2) = about 3.54 | private experiment code | Implementation confirmed in the source. The formula is General ⚠️ | #engineer #machine-learning #evaluation |
| <a id="t-信頼区間"></a>Confidence interval (95%) | A range within which you can say "the true value is roughly here" | When you estimate a class's average score from a sample rather than from everyone's scores, you state it with a margin like ± some amount | If a difference is +0.03 [0.01, 0.05], the interval does not contain 0, so it is easier to say "there is a difference" | General knowledge | General ⚠️ | #engineer #statistics #evaluation |
| <a id="t-ブロックブートストラップ"></a>Block bootstrap | A method of repeatedly resampling the data in chunks (e.g. 168 hours) to see how much the results vary | In time-ordered data, adjacent values are similar. Resampling one value at a time destroys that, so you resample in chunks | Resample 2,000 times and obtain the 95% interval of the difference | private experiment code | Implementation confirmed in the source. The explanation is General ⚠️ | #engineer #statistics #evaluation |
| <a id="t-事前固定"></a>Pre-freezing (pre-registration) | Fixing the procedure and the decision rules in a document before looking at the results | Like writing the rules before a match and sealing them. You do not change the rules after seeing the result | Write `事前固定_v1.0.md`, record its sha256 (the document's fingerprint), then run | private experiment code| Implementation confirmed in the source. Calling it this as a general term is General ⚠️ | #engineer #research-method #evaluation |
| <a id="t-H1H2H3"></a>H1 / H2 / H3 verdict (the rule of this investigation) | A rule that decides, from the interval, which of these holds: H1 = the new method is better, H2 = equivalent (difference within tolerance), H3 = the baseline is better | If the 95% interval of the difference is entirely positive, H1; entirely negative, H3; within ±0.02, H2; if none of these, "undetermined" | Difference +0.036 [0.024, 0.048] → H1 | private experiment code. This rule belongs to this investigation | Implementation confirmed in the source. Not a standard statistics term | #engineer #evaluation #research-method |
| <a id="t-検証期間とテスト期間"></a>Validation period / test period | Validation = the period for choosing settings. Test = the period in which performance is measured just once after the choices are finished | You decide tactics in practice matches (validation), and play the real match (test) only once | Choose settings on 2009–2011, measure performance on 2012–2016 | private experiment code| Implementation confirmed in the source. The terms are General ⚠️ | #engineer #machine-learning #evaluation |

---

## 2026-12-07

**Column meanings**: "In one phrase" = the meaning. "General ⚠️" under Confidence means general knowledge of mine that I have not verified.

### Domain: OS / Virtualization  `#OS`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-Windowsのエディション"></a>Windows editions (Home / Pro / Enterprise) | The "versions" of Windows. The higher the edition, the more business-oriented features it has | Like the same car model having different equipment in the standard grade and the higher grade. Home is for households, Pro for work, Enterprise for large companies | The virtualization feature Hyper-V and the disposable test environment Windows Sandbox are not available by default on Home, but are available on Pro and above | — | General ⚠️ | #engineer #OS #virtualization |
| <a id="t-VM"></a>VM (virtual machine) | Running a "virtual PC" built in software inside a PC | Inside one PC, you create a "pretend" second PC. Even if it breaks, the real PC is not affected | Running one Linux computer inside a Windows PC to try things out | — | General ⚠️ | #engineer #OS #virtualization |
| <a id="t-Hyper-V"></a>Hyper-V | A feature Microsoft includes in Windows for running VMs | The foundation that lets Windows itself create and run "virtual PCs" called VMs | On Windows Pro or above, enable it in Settings and create a VM | — | General ⚠️ | #engineer #OS #virtualization |
| <a id="t-WSL"></a>WSL (Windows Subsystem for Linux) | A mechanism for using Linux as it is on top of Windows | You rent a Linux room inside Windows and can type Linux commands. WSL2 uses a lightweight VM inside | Start Ubuntu while staying on Windows and run `ls` or `python`. It is said to be usable on Home too ⚠️ | — | General ⚠️ | #engineer #OS #virtualization |

### Domain: OS / Security  `#security`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-Smart-App-Control"></a>Smart App Control | A protection feature of Windows 11. It does not let programs run unless they can be confirmed as "trustworthy" | Like a guard at a school entrance who lets in only people whose identity is known. People without a name tag (signature) are not let in | On this PC the state is "1" (which I read as the enabled side ⚠️). Python installed with `uv` tried to load the unsigned DLL `_bz2.pyd` and was blocked (2026-12-07 15:59) | This PC's event log (Microsoft-Windows-CodeIntegrity/Operational, ID 3077) and the registry value `VerifiedAndReputablePolicyState` | Confirmed on this PC (definition is General ⚠️). That it cannot be turned back on once turned off is General ⚠️ | #engineer #OS #security |
| <a id="t-DLL"></a>DLL (dynamic-link library) | A "file of parts" that a program calls and uses when needed | Like a cookbook that each time says "for how to make the stock, see another book"; a program calls common parts | Python's extension modules `.pyd` are DLLs inside. `_bz2.pyd` is the part that handles compression (bz2) | — | General ⚠️ | #engineer #OS #security |
| <a id="t-コード署名"></a>Code signing (signing level) | A "proof of who made it and evidence that it has not been tampered with" attached to a program | Like the seal on a letter. You can tell who sent it and whether it was opened along the way | The "Enterprise signing level" in the log is a category of signature strictness and does not refer to the Enterprise edition of Windows (my reading ⚠️) | This PC's event log (ID 3033) | General ⚠️ | #engineer #OS #security |

---

## 2026-12-06

**Column meanings**: "In one phrase" = the meaning. "General ⚠️" under Confidence means general knowledge of mine that I have not verified.

### Domain: Machine learning / Anomaly detection  `#machine-learning`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-異常検知"></a>Anomaly detection | Having a computer automatically find movements that differ from the usual | Like a thermometer that notifies you only on days when the temperature departs from your normal body temperature | If a satellite's battery voltage, normally 28 V, suddenly drops to 20 V, send a notification | — | General ⚠️ | #engineer #machine-learning #anomaly-detection |
| <a id="t-時系列"></a>Time series | Data arranged in time order | Data where the order matters, like a daily record of body weight | A sequence of a satellite's position recorded once a day | — | General ⚠️ | #engineer #machine-learning #time-series |

### Domain: Data science / LLM / Basics  `#LLM`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-LLM"></a>LLM (large language model) | An AI that understands and produces text | The brain of an AI that is good with text, the part inside ChatGPT or Claude | Ask it "explain anomaly detection in space" and it answers in text | — | General ⚠️ | #engineer #LLM |
| <a id="t-RAG"></a>RAG (retrieval-augmented generation) | A mechanism that searches for materials and lets the AI read them before it answers | Handing the AI a cheat sheet before it answers. It can reduce made-up answers | Search the company's collection of incident cases, have the AI read the relevant pages, and then have it answer with candidate causes | — | General ⚠️ | #engineer #LLM #RAG |

### Domain: Quantum / Basics  `#quantum`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-量子コンピュータ"></a>Quantum computer | A machine that computes using quantum properties. Said to be good at things like combinatorial optimization | A machine described as being able to compute as if trying many options at once | In a shift schedule for 100 people, find the combination closest to everyone's preferences | — | General ⚠️ | #engineer #quantum |
| <a id="t-アニーリング"></a>Annealing machine | A quantum-type machine specialized for optimization problems | It searches for the best combination using the idea of "annealing", slowly cooling metal into a stable form | Decide delivery routes so that the total distance is shortest | Call-for-proposals overview (public document) | General ⚠️ | #engineer #quantum |
| <a id="t-ゲート式"></a>Gate-based quantum computer | A type of quantum computer that can compute anything | Like a calculator, it computes by applying operations (gates) in sequence | Applications to machine learning and chemical calculation are listed in the call-for-proposals examples | Call-for-proposals overview (public document) | General ⚠️ | #engineer #quantum |

### Note: Difference between reservoirs and quantum

- A reservoir is a tool for "predicting what comes next in data that changes over time, or finding anomalies".
- A quantum computer is a tool for "finding the best one among a very large number of options".

---

## 2026-12-05

**Column meanings**: "In one phrase" = the meaning. "General ⚠️" under Confidence means general knowledge of mine that I have not verified.

### Domain: Machine learning / Reservoir  `#machine-learning`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-リザバーコンピューティング"></a>Reservoir computing (RC) | A method that feeds a time series into a fixed "oscillating mechanism" and trains only the readout part | If you throw a stone into a pond, ripples spread. The pond does not practice; only the person who watches the ripples and guesses practices. That is the image | Feed in weather numbers and predict the next day's value | Call-for-proposals guidelines (public document) | General ⚠️ | #engineer #machine-learning #reservoir |
| <a id="t-ESN"></a>ESN (echo state network) | The representative way of building a reservoir. A collection of randomly connected recurrent neurons | A random network is built and fixed so that the influence of previous inputs remains little by little | x(t+1) = tanh(W·x(t) + Win·u(t)) | — | General ⚠️ | #engineer #machine-learning #reservoir |
| <a id="t-読み出し層"></a>Readout layer | The last layer that produces the answer from the reservoir's state. Only this part is trained | The part that judges "it was a big stone" from the shape of the ripples. Only this part practices | y = Wout·x. Wout is obtained in one shot by least squares | — | General ⚠️ | #engineer #machine-learning #reservoir |

### Domain: Machine learning / Regression  `#machine-learning`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-リッジ回帰"></a>Ridge regression | Linear regression with a penalty added so that coefficients do not become too large | When drawing a line, it prevents the line from becoming wobbly by fitting the points too closely. It keeps the sum of squared coefficients small | When there are few points, it is more stable than ordinary regression | — | General ⚠️ | #engineer #machine-learning #regression |

### Domain: Machine learning / Anomaly detection  `#machine-learning`

| Term | In one phrase | High-school-level explanation | Concrete example | Source | Confidence | Labels |
|---|---|---|---|---|---|---|
| <a id="t-テレメトリ"></a>Telemetry | A time series of measurements sent by equipment. For a spacecraft, temperature, voltage and so on | Like the records of a thermometer or heart-rate monitor lined up over time | A satellite's battery voltage arrives every second | — | General ⚠️ | #engineer #anomaly-detection #space |

---

## 2026-12-04

**Column meanings**: "In one phrase" = the meaning. "Why use it" = purpose (⚠️ means general knowledge, not something whose effect was verified in Lyra's code). "Location / source" = where it actually appears, or the basis. "Confidence" = "Code" means confirmed in the source; "General" means my explanation from general knowledge.

| Term | Domain | In one phrase | Why use it | Location / source | Confidence |
|---|---|---|---|---|---|
| <a id="t-トークン"></a>Token | Data science / LLM / Data and tokens | The smallest unit of string that the model handles. Represented by an integer ID | A string cannot be computed on as it is | `Tokenizer.encode` in `data.py` | Code |
| <a id="t-トークナイザ"></a>Tokenizer | Data science / LLM / Data and tokens | A mechanism that converts between strings and token IDs | Even for the same text, the number of tokens changes depending on how it is split | `data.py` lines 53–85 | Code |
| <a id="t-BPE"></a>BPE | Data science / LLM / Data and tokens | A method that merges frequently adjacent character pairs into a single unit, in order | Keeps the vocabulary small while reducing unknown words ⚠️ | `data.py` line 146 (`model_type="bpe"`) | Code |
| <a id="t-語彙"></a>Vocabulary (vocab) | Data science / LLM / Data and tokens | The number of kinds of tokens | If large, the embedding table and `logits` become large | 16,384 (`data.py` line 174) | Code |
| <a id="t-byte-fallback"></a>byte fallback | Data science / LLM / Data and tokens | Represents characters not in the vocabulary with byte-sequence tokens | So that no unknown token is ever produced | `data.py` line 148 | Code |
| <a id="t-特殊トークン"></a>Special token | Data science / LLM / Data and tokens | Reserved IDs with a role, such as end of document or speaker change | Tells the model things like "the speaker changes here" | `data.py` lines 24–30 (IDs 0–4) | Code |
| <a id="t-EOS"></a>EOS | Data science / LLM / Data and tokens | A special token representing the end of a document or utterance | Makes it possible to stop generation | ID = 2 | Code |
| <a id="t-ストリーミング"></a>Streaming | Data science / LLM / Data and tokens | Processing data while reading it, without downloading it all | Saves disk and memory | `data.py` line 134 | Code |
| <a id="t-memmap"></a>memmap | Data science / LLM / Data and tokens | A mechanism that treats a file as if it were in memory | Lets you use a huge file without loading all of it | `train.py` line 168 | Code |
| <a id="t-Transformer"></a>Transformer | Data science / LLM / Model structure | A model architecture for sequences centered on attention | Information at distant positions can be referenced directly ⚠️ | `model.py` | General |
| <a id="t-デコーダのみ"></a>Decoder-only | Data science / LLM / Model structure | A configuration that predicts the next token from left to right (GPT type) | Suited to text generation | `GPT` in `model.py` | Code |
| <a id="t-埋め込み"></a>Embedding | Data science / LLM / Model structure | A table that converts a token ID into a vector of several hundred to a thousand dimensions | To compute on it as numbers | `wte` (16384×1024) | Code |
| <a id="t-絶対位置埋め込み"></a>Absolute position embedding | Data science / LLM / Model structure | Learns and adds a vector representing "which position it is" | Provides word-order information | `wpe` (1024×1024). **Cannot exceed 1024** | Code |
| <a id="t-重み共有"></a>Weight tying | Data science / LLM / Model structure | Uses the same weights for the input embedding and the output layer | Reduces parameters (16.8M) | `model.py` line 118 | Code |
| <a id="t-因果マスク"></a>Causal mask | Data science / LLM / Model structure | A mechanism that prevents looking at future tokens | So that the answer cannot be seen when predicting the next token | `is_causal=True` (line 71) | Code |
| <a id="t-RMSNorm"></a>RMSNorm | Data science / LLM / Model structure | A normalization that divides by the magnitude of the values (the root mean square) to align them | Lighter than LayerNorm (does not subtract the mean) ⚠️ | `model.py` lines 30–39 | Code |
| <a id="t-pre-norm"></a>pre-norm | Data science / LLM / Model structure | A layout that normalizes **before** the sublayer | Training tends to stay stable even in deep stacks ⚠️ | `ln1`, `ln2` of `Block` | Code |
| <a id="t-QK-norm"></a>QK-norm | Data science / LLM / Model structure | Normalizes Attention's Q and K before the dot product | Prevents the dot product from becoming too large ⚠️ | `model.py` lines 55–56, 67–68 | Code |
| <a id="t-SwiGLU"></a>SwiGLU | Data science / LLM / Model structure | A fully connected layer in which one of two linear transforms acts as a gate and is multiplied with the other | Said to give better quality than the usual GELU ⚠️ | `model.py` lines 75–88 (width 2816) | Code |
| <a id="t-残差接続"></a>Residual connection | Data science / LLM / Model structure | Adds the sublayer's output to its input | Gradients propagate easily even in deep stacks ⚠️ | `Block.forward` | Code |
| <a id="t-残差のスケール"></a>Residual scaling | Data science / LLM / Model structure | Multiplies by a fixed coefficient (1/√24) before adding | Suppresses the growth of values as layers are stacked ⚠️ | `model.py` lines 100, 103–104 | Code |
| <a id="t-logits"></a>logits | Data science / LLM / Model structure | The output of the last layer. The per-token values before they become probabilities | Turned into probabilities with Softmax | `model.py` line 156. Shape is (B, T, 16384) | Code |
| <a id="t-事前学習"></a>Pretraining | Data science / LLM / Training | Repeating "guess the next token" on a large amount of text | Acquires general knowledge of language | `train.py` | Code |
| <a id="t-SFT"></a>SFT (additional training) | Data science / LLM / Training | Adjusts a pretrained model with "question → answer" examples | Makes it answer rather than continue the text | `instruct.py` | Code |
| <a id="t-損失マスク"></a>Loss mask | Data science / LLM / Training | Specifies with 0s and 1s the positions at which the loss is computed | Trains only on the answer part | `sft_data.py` lines 217–228 | Code |
| <a id="t-交差エントロピー"></a>Cross-entropy | Data science / LLM / Training | The negative logarithm of the probability assigned to the correct token | Measures how far off the prediction was | `F.cross_entropy` | Code |
| <a id="t-perplexity"></a>perplexity | Data science / LLM / Training | The exponential of the loss (cross-entropy) | A rough measure of "how many choices it is torn between on average" | README: loss 2.32 → 10.19. **e^2.32 ≒ 10.18** (matches by my calculation) | General |
| <a id="t-検証損失"></a>Validation loss (val loss) | Data science / LLM / Training | The loss on data not used for training | To check for overfitting and to compare models | `train.py` lines 444–459 | Code |
| <a id="t-バッチ"></a>Batch | Data science / LLM / Training | The number of examples processed at once | Makes computation efficient and reduces the variance of the gradient | 4 sequences × 1024 tokens | Code |
| <a id="t-勾配蓄積"></a>Gradient accumulation | Data science / LLM / Training | Sums gradients over several passes, then updates once | Gives the equivalent of a large batch using small batches | `train.py` lines 485–491 (8 times) | Code |
| <a id="t-AdamW"></a>AdamW | Data science / LLM / Training | An optimizer that uses moving averages of the gradient, with weight decay added separately | A standard choice for training ⚠️ | `train.py` lines 254–258 | Code |
| <a id="t-weight-decay"></a>weight decay | Data science / LLM / Training | Shrinks the weights little by little | Suppresses overfitting ⚠️ | 0.1 (only for weights with 2 or more dimensions) | Code |
| <a id="t-学習率"></a>Learning rate | Data science / LLM / Training | The size of one update | If too large it diverges; if too small it makes no progress | Max 6e-4 | Code |
| <a id="t-warmup"></a>warmup | Data science / LLM / Training | Raises the learning rate linearly from 0 | Avoids early instability ⚠️ | 2000 steps | Code |
| <a id="t-余弦減衰"></a>Cosine decay | Data science / LLM / Training | Lowers the learning rate to its minimum along a cosine curve | Fine-tunes the final stage ⚠️ | `train.py` lines 224–228 | Code |
| <a id="t-勾配クリップ"></a>Gradient clipping | Data science / LLM / Training | Sets an upper limit on the norm of the gradient | Prevents sudden large updates | 1.0 (`train.py` line 496) | Code |
| <a id="t-Chinchilla-則"></a>Chinchilla law | Data science / LLM / Training | The optimal amount of training is about 20 times as many tokens as parameters | Balances model and data for a given compute budget | 326M × 20 ≒ 6.5B. Actual: 6.4B | General (rule of thumb) |
| <a id="t-bf16"></a>bf16 | Data science / LLM / Speed and memory | A 16-bit floating-point format (same range as fp32, lower precision) | Reduces memory and computation ⚠️ | `autocast` (`train.py` line 396) | Code |
| <a id="t-autocast"></a>autocast | Data science / LLM / Speed and memory | Automatically switches precision per operation | Weights can stay in fp32 while only the computation is in bf16 ⚠️ | `train.py` lines 396, 487 | Code |
| <a id="t-活性化チェックポイント"></a>Activation checkpointing | Data science / LLM / Speed and memory | Does not store intermediate results; recomputes them during backpropagation | Saves memory (computation increases) | `model.py` lines 120–132, 150–152 | Code |
| <a id="t-torch.compile"></a>torch.compile | Data science / LLM / Speed and memory | A feature that fuses computations to speed them up | For speed | `train.py` line 239 | Code |
| <a id="t-バケット"></a>Bucketing | Data science / LLM / Speed and memory | Rounds lengths up to fixed upper limits so that batches of the same shape can be built | Prevents `torch.compile` recompilation | `instruct.py` line 51 | Code |
| <a id="t-パッキング"></a>Packing | Data science / LLM / Speed and memory | Packs short examples into one row | Reduces wasted padding. However, it requires a measure to keep examples from mixing | **Lyra does not do it** (top of `instruct.py`) | Code |
| <a id="t-OOM"></a>OOM | Data science / LLM / Speed and memory | Out of GPU memory | — | Failure ledger entries 3, 4, 5 and 7 | Code |
| <a id="t-重み"></a>Weight (parameter) | Data science / Machine learning / Basics | A number adjusted by training. It is multiplied with the input to determine the output. Example: in y = w × x with w = 0.5, x = 4 gives y = 2. If the correct answer is 3, fix w to 0.75. This is learning | To automatically find, from data, "the w that gives an output close to the correct answer". A human does not decide it by hand | Lyra: 326,160,384 in total. At 4 bytes each in fp32, about 1.3 GB (I read `model.py` of the public repository luka0x12/Lyra; I have not run it) [Implementation example](glossary-examples.md#impl-重み) | Definition is General ⚠️; the Lyra numbers are Code |
