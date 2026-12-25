🌐 **English** | [日本語](../llm-overview/LLM全体像.md)

<style>.fig{page-break-inside:avoid;margin:10px 0}.fig svg{max-width:100%}h2{page-break-after:avoid}</style>

# The Big Picture of LLMs — Where Is the Transformer Used, and What Gets Tuned?

Written: 2026-12-09 / Audience: people with data science / Kaggle experience for whom the flow of an LLM has not yet connected in their head

> **How reliable this document is**: Chapters 0–3 are general knowledge about LLMs (⚠️, not cross-checked). **Chapter 4 (implementation) is based on the source code I fetched and read on 2026-12-09 (nanoGPT, PEFT, TRL, Transformers) and on tables from papers I fetched (the original Transformer paper, LoRA, Nucleus Sampling), with sources and line numbers attached. None of it was executed** (there are no reproduced results). Items for which I have not gathered evidence are marked "not collected". The Suzume part is based on code I read (not executed).

## 0. First, on one page: how an LLM is made

<div class="fig"><svg viewBox="0 0 760 280" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#455a64"/></marker></defs><rect x="10" y="50" width="138" height="70" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="79" y="81.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">① Data collection</text><text x="79" y="97.2" font-size="12"  text-anchor="middle" fill="#263238">Web, books, code</text><line x1="149" y1="85" x2="156" y2="85" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="158" y="50" width="138" height="70" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="227" y="81.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">② Tokenization</text><text x="227" y="97.2" font-size="12"  text-anchor="middle" fill="#263238">Text → numbers</text><line x1="297" y1="85" x2="304" y2="85" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="306" y="50" width="138" height="70" rx="8" fill="#e3f2fd" stroke="#1e88e5" stroke-width="1.5"/><text x="375" y="73.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">③ Pretraining</text><text x="375" y="89.2" font-size="12"  text-anchor="middle" fill="#263238">Predict next token</text><text x="375" y="105.2" font-size="12"  text-anchor="middle" fill="#263238">(self-supervised)</text><line x1="445" y1="85" x2="452" y2="85" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="454" y="50" width="138" height="70" rx="8" fill="#e3f2fd" stroke="#1e88e5" stroke-width="1.5"/><text x="523" y="73.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">④ Further training</text><text x="523" y="89.2" font-size="11"  text-anchor="middle" fill="#263238">Align to instructions</text><text x="523" y="105.2" font-size="11"  text-anchor="middle" fill="#263238">and preferences (SFT, LoRA, DPO)</text><line x1="593" y1="85" x2="600" y2="85" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="602" y="50" width="138" height="70" rx="8" fill="#e8f5e9" stroke="#43a047" stroke-width="1.5"/><text x="671" y="73.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">⑤ Inference (use)</text><text x="671" y="89.2" font-size="12"  text-anchor="middle" fill="#263238">Feed a prompt and</text><text x="671" y="105.2" font-size="12"  text-anchor="middle" fill="#263238">generate token by token</text><text x="380" y="28" font-size="15" text-anchor="middle" fill="#263238" font-weight="bold">How an LLM is made (left to right)</text><rect x="306" y="136" width="286" height="8" rx="4" fill="#1e88e5"/><text x="449" y="162" font-size="12" text-anchor="middle" fill="#1565c0" font-weight="bold">Weights change here (= training / tuning)</text><rect x="602" y="136" width="138" height="8" rx="4" fill="#43a047"/><text x="671" y="162" font-size="12" text-anchor="middle" fill="#2e7d32" font-weight="bold">Weights fixed</text><text x="10" y="200" font-size="12" text-anchor="start" fill="#37474f" >③ Builds the weights from scratch. The most expensive step (lots of GPUs and time).</text><text x="10" y="220" font-size="12" text-anchor="start" fill="#37474f" >④ Adjusts the weights slightly. Relatively cheap. This is mainly what is called "tuning".</text><text x="10" y="240" font-size="12" text-anchor="start" fill="#37474f" >⑤ Weights stay as they are. Results change through the input (prompt, RAG, tools) and generation settings.</text><text x="10" y="266" font-size="11" text-anchor="start" fill="#607d8b" >Note — colors: gray = data preparation / blue = training (weights change) / green = use (weights fixed)</text></svg></div>

- **An LLM = a huge function that "predicts the next token"**. It helps to view it in three stages: making it (③), adjusting it to the use case (④), and using it (⑤).
- The "Transformer" is the **content (the shape of the function)** in all of ③, ④ and ⑤. It is not a separate stage.
- "Tuning" can mean either ④ (adjusting the weights slightly) or ⑤ (leaving the weights alone and being clever with the input). **Confirm which one is meant at the start** to avoid confusion.

| Stage | What it does | Relation to the Transformer | Weight (rough) |
|---|---|---|---|
| ① Data collection | Collect text and code, and remove duplicates and low-quality data | None | Manual effort and storage |
| ② Tokenization | Convert a string into a sequence of numbers from the vocabulary table (e.g. "機械学習" → 3 numbers) | None (preprocessing). The vocabulary size determines the size of the embedding and the output | Light |
| ③ Pretraining | Training to predict the "next token" over a large amount of text. The error is cross-entropy | **The place where the weights are built from scratch** | Very heavy (⚠️) |
| ④ Further training | Fix the weights with pairs of instruction and answer (SFT) or with human preferences (RLHF, DPO) | Updates the weights that were built (all or part) | Much lighter than ③ (⚠️) |
| ⑤ Inference | Feed a prompt and generate one token at a time | Weights stay fixed; only a forward computation | Computation per use |

## 1. Where is the Transformer?

<div class="fig"><svg viewBox="0 0 760 530" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#455a64"/></marker></defs><text x="380" y="22" font-size="15" text-anchor="middle" fill="#263238" font-weight="bold">Structure of a Transformer (decoder-type LLM)</text><rect x="45" y="38" width="250" height="34" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="170" y="59.2" font-size="12"  text-anchor="middle" fill="#263238">Input: sequence of token IDs</text><line x1="170" y1="72" x2="170" y2="88" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="88" width="250" height="40" rx="8" fill="#fff3e0" stroke="#fb8c00" stroke-width="1.5"/><text x="170" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">Embedding</text><text x="170" y="120.2" font-size="12"  text-anchor="middle" fill="#263238">ID → vector (+ position info)</text><line x1="170" y1="128" x2="170" y2="146" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="31" y="146" width="278" height="262" rx="10" fill="none" stroke="#1e88e5" stroke-width="2" stroke-dasharray="6 4"/><text x="37" y="164" font-size="12" text-anchor="start" fill="#1565c0" font-weight="bold">Stack this block N times</text><rect x="45" y="172" width="250" height="30" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="170" y="191.2" font-size="12"  text-anchor="middle" fill="#263238">LayerNorm (normalization)</text><line x1="170" y1="202" x2="170" y2="214" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="214" width="250" height="48" rx="8" fill="#e3f2fd" stroke="#1e88e5" stroke-width="1.5"/><text x="170" y="234.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">Self-Attention</text><text x="170" y="250.2" font-size="12"  text-anchor="middle" fill="#263238">Decides which past tokens to look at</text><line x1="170" y1="262" x2="170" y2="274" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="274" width="250" height="24" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="170" y="289.85" font-size="11"  text-anchor="middle" fill="#263238">+ residual (addition)</text><line x1="170" y1="298" x2="170" y2="308" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="308" width="250" height="30" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="170" y="327.2" font-size="12"  text-anchor="middle" fill="#263238">LayerNorm (normalization)</text><line x1="170" y1="338" x2="170" y2="348" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="348" width="250" height="44" rx="8" fill="#f3e5f5" stroke="#8e24aa" stroke-width="1.5"/><text x="170" y="366.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">FFN (2 fully connected layers)</text><text x="170" y="382.2" font-size="12"  text-anchor="middle" fill="#263238">Transforms each position separately</text><line x1="170" y1="408" x2="170" y2="424" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="424" width="250" height="34" rx="8" fill="#fff3e0" stroke="#fb8c00" stroke-width="1.5"/><text x="170" y="445.2" font-size="12"  text-anchor="middle" fill="#263238">Final Norm → output head</text><line x1="170" y1="458" x2="170" y2="474" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="45" y="474" width="250" height="40" rx="8" fill="#e8f5e9" stroke="#43a047" stroke-width="1.5"/><text x="170" y="490.2" font-size="12"  text-anchor="middle" fill="#263238">Scores (logits) for every vocabulary token</text><text x="170" y="506.2" font-size="12"  text-anchor="middle" fill="#263238">→ softmax → next-token probabilities</text><line x1="309" y1="108" x2="324" y2="108" stroke="#78909c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="330" y="104" font-size="11" text-anchor="start" fill="#37474f" >Embedding table: a "vocab size × dimension" table, updated by training</text><text x="330" y="120" font-size="11" text-anchor="start" fill="#37474f" >Position info (RoPE etc. ⚠️) is added to say "which token number"</text><line x1="309" y1="238" x2="324" y2="238" stroke="#78909c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="330" y="218" font-size="11" text-anchor="start" fill="#37474f" >Attention: each token emits a Q (query), matches it against</text><text x="330" y="234" font-size="11" text-anchor="start" fill="#37474f" >the K (keys) of past tokens to weight them, and mixes in V (values).</text><text x="330" y="250" font-size="11" text-anchor="start" fill="#37474f" >Weight matrices Wq Wk Wv Wo</text><text x="330" y="266" font-size="11" text-anchor="start" fill="#c62828" >Compute grows with the square of length for long sequences (⚠️ general knowledge)</text><line x1="309" y1="370" x2="324" y2="370" stroke="#78909c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="330" y="352" font-size="11" text-anchor="start" fill="#37474f" >FFN: a 2-layer MLP that widens the dimension and returns.</text><text x="330" y="368" font-size="11" text-anchor="start" fill="#37474f" >Most parameters are here (about 2/3 in the standard</text><text x="330" y="384" font-size="11" text-anchor="start" fill="#37474f" >configuration ⚠️ general knowledge). Said to be where "knowledge"</text><text x="330" y="400" font-size="11" text-anchor="start" fill="#37474f" >is stored (interpretation is under study ⚠️)</text><line x1="309" y1="490" x2="324" y2="490" stroke="#78909c" stroke-width="1.2" stroke-dasharray="4 3"/><text x="330" y="486" font-size="11" text-anchor="start" fill="#37474f" >Probability distribution of the next token. Picking one token from it is "sampling"</text><text x="330" y="304" font-size="11" text-anchor="start" fill="#37474f" >Note: thanks to the residual (addition), training stays stable</text><text x="330" y="320" font-size="11" text-anchor="start" fill="#37474f" >even when layers are stacked deep (general knowledge ⚠️)</text></svg></div>

How to read it (top to bottom, the flow of one computation):

1. **Input**: a sequence of token IDs (e.g. "今日は" → [8821, 304, ...]).
2. **Embedding**: a table lookup that turns each ID into a vector of hundreds to thousands of dimensions. This table is also trained. Position information is added too.
3. **Stack blocks N times** (N is often a few dozen ⚠️). One block has two stages, "Attention → FFN", each with normalization and a residual (addition).
   - **Attention**: computes "which past tokens this token should look at to decide". It mixes information from past tokens using three matrices: query (Q), key (K) and value (V). **This is the part that handles relations between tokens**.
   - **FFN**: a small MLP applied independently at each position that widens the dimension and returns. **Most of the parameters are here** (about 2/3 in the standard configuration. Confirmed by calculation from the nanoGPT code; see 4.3).
4. **Output head**: turns the final vector into scores for every token in the vocabulary. softmax makes them probabilities, and the next token is chosen.

**"The size of an LLM (such as 7B)"** is the number of all the weights in this diagram (B = billion). It is determined by the number of layers, the dimension, the vocabulary size and the FFN width (⚠️ general knowledge).

**Common confusions**
- "Transformer = Attention only" is not right. It also includes the FFN, normalization and residuals. Most parameters are in the FFN.
- "GPT type" refers to the structure in the diagram (a **decoder type** that looks only at the past). It is used differently from the BERT type (an **encoder type** that looks at both sides) (⚠️). Most of today's conversational LLMs are decoder types.

## 2. The flow of generating one token (inference)

<div class="fig"><svg viewBox="0 0 760 280" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#455a64"/></marker></defs><text x="380" y="26" font-size="15" text-anchor="middle" fill="#263238" font-weight="bold">Each time one token is produced, this flow goes around once (inference)</text><rect x="10" y="60" width="124" height="64" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="72" y="88.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">Prompt</text><text x="72" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">(your input)</text><line x1="135" y1="92" x2="156" y2="92" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="158" y="60" width="124" height="64" rx="8" fill="#eceff1" stroke="#90a4ae" stroke-width="1.5"/><text x="220" y="88.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">Tokenize</text><text x="220" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">text → ID sequence</text><line x1="283" y1="92" x2="304" y2="92" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="306" y="60" width="124" height="64" rx="8" fill="#e3f2fd" stroke="#1e88e5" stroke-width="1.5"/><text x="368" y="88.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">Model (N layers)</text><text x="368" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">Pass through Transformer</text><line x1="431" y1="92" x2="452" y2="92" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="454" y="60" width="124" height="64" rx="8" fill="#fff3e0" stroke="#fb8c00" stroke-width="1.5"/><text x="516" y="88.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">Distribution</text><text x="516" y="104.2" font-size="12"  text-anchor="middle" fill="#263238">Next-token candidates</text><line x1="579" y1="92" x2="600" y2="92" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><rect x="602" y="60" width="124" height="64" rx="8" fill="#e8f5e9" stroke="#43a047" stroke-width="1.5"/><text x="664" y="80.2" font-size="13" font-weight="bold" text-anchor="middle" fill="#263238">Sampling</text><text x="664" y="96.2" font-size="12"  text-anchor="middle" fill="#263238">pick one token with</text><text x="664" y="112.2" font-size="12"  text-anchor="middle" fill="#263238">temperature/top-p</text><path d="M 664 126 L 664 190 L 74 190 L 74 128" fill="none" stroke="#455a64" stroke-width="1.8" marker-end="url(#ar)"/><text x="370" y="184" font-size="12" text-anchor="middle" fill="#263238" font-weight="bold">Append the chosen token to the end of the input and go again (repeat until an end token appears)</text><text x="10" y="222" font-size="12" text-anchor="start" fill="#37474f" >· KV cache: store past tokens' K and V to skip recomputation (basic inference speed-up; uses memory ⚠️ general knowledge)</text><text x="10" y="242" font-size="12" text-anchor="start" fill="#37474f" >· Raise temperature → low-probability tokens are chosen more easily (diverse) / lower it → leans to the most probable token (stable)</text><text x="10" y="262" font-size="12" text-anchor="start" fill="#37474f" >· top-p / top-k: choose only from the top candidates by probability. This is tuning that "does not change the weights"</text></svg></div>

- During ③ training, the model predicts "the token after the correct one". During ⑤ inference, it **appends the token it just produced to the input and produces the next one again**. That is why generating a long text is a repetition of one token at a time.
- **Sampling** (temperature, top-p) is how one token is chosen from the probability distribution. It is an **adjustment that does not change the weights**, and it changes the stability and diversity of the output.
- **Context length**: the upper limit of tokens that can be fed in at once. Attention gets heavier as the length grows (⚠️).

## 3. A map of "tuning" — what is changed, and with what?

<div class="fig"><svg viewBox="0 0 760 420" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif"><defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#455a64"/></marker></defs><text x="380" y="22" font-size="15" text-anchor="middle" fill="#263238" font-weight="bold">A map of "tuning" — where to change (the higher, the cheaper and lighter)</text><text x="10" y="50" font-size="12" text-anchor="start" fill="#607d8b" font-weight="bold">Method</text><text x="190" y="50" font-size="12" text-anchor="start" fill="#607d8b" font-weight="bold">Weights</text><text x="280" y="50" font-size="12" text-anchor="start" fill="#607d8b" font-weight="bold">Cost (longer = higher)</text><text x="540" y="50" font-size="12" text-anchor="start" fill="#607d8b" font-weight="bold">What to prepare</text><rect x="6" y="60" width="748" height="38" rx="6" fill="#ffffff" stroke="#e0e0e0"/><text x="12" y="84" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">Prompt / few-shot</text><text x="190" y="84" font-size="12" text-anchor="start" fill="#37474f" >Unchanged</text><rect x="280" y="70" width="36" height="18" rx="4" fill="#43a047" opacity="0.85"/><text x="540" y="84" font-size="11.5" text-anchor="start" fill="#37474f" >Write instructions and examples</text><rect x="6" y="104" width="748" height="38" rx="6" fill="#fafafa" stroke="#e0e0e0"/><text x="12" y="128" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">Generation settings</text><text x="190" y="128" font-size="12" text-anchor="start" fill="#37474f" >Unchanged</text><rect x="280" y="114" width="36" height="18" rx="4" fill="#43a047" opacity="0.85"/><text x="540" y="128" font-size="11.5" text-anchor="start" fill="#37474f" >temperature, top-p, max length</text><rect x="6" y="148" width="748" height="38" rx="6" fill="#ffffff" stroke="#e0e0e0"/><text x="12" y="172" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">RAG / tool calling</text><text x="190" y="172" font-size="12" text-anchor="start" fill="#37474f" >Unchanged</text><rect x="280" y="158" width="72" height="18" rx="4" fill="#43a047" opacity="0.85"/><text x="540" y="172" font-size="11.5" text-anchor="start" fill="#37474f" >Add a document DB, search, functions</text><rect x="6" y="192" width="748" height="38" rx="6" fill="#fafafa" stroke="#e0e0e0"/><text x="12" y="216" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">LoRA etc. (PEFT)</text><text x="190" y="216" font-size="12" text-anchor="start" fill="#37474f" >Add a part</text><rect x="280" y="202" width="108" height="18" rx="4" fill="#1e88e5" opacity="0.85"/><text x="540" y="216" font-size="11.5" text-anchor="start" fill="#37474f" >Instruction-response pairs (hundreds to tens of thousands ⚠️)</text><rect x="6" y="236" width="748" height="38" rx="6" fill="#ffffff" stroke="#e0e0e0"/><text x="12" y="260" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">Full fine-tuning (SFT)</text><text x="190" y="260" font-size="12" text-anchor="start" fill="#37474f" >Change all</text><rect x="280" y="246" width="144" height="18" rx="4" fill="#1e88e5" opacity="0.85"/><text x="540" y="260" font-size="11.5" text-anchor="start" fill="#37474f" >Instruction-response pairs (more)</text><rect x="6" y="280" width="748" height="38" rx="6" fill="#fafafa" stroke="#e0e0e0"/><text x="12" y="304" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">Preference tuning (RLHF/DPO)</text><text x="190" y="304" font-size="12" text-anchor="start" fill="#37474f" >All / part</text><rect x="280" y="290" width="180" height="18" rx="4" fill="#8e24aa" opacity="0.85"/><text x="540" y="304" font-size="11.5" text-anchor="start" fill="#37474f" >"Good / bad" comparison pairs</text><rect x="6" y="324" width="748" height="38" rx="6" fill="#ffffff" stroke="#e0e0e0"/><text x="12" y="348" font-size="12" text-anchor="start" fill="#263238" font-weight="bold">Pretraining</text><text x="190" y="348" font-size="12" text-anchor="start" fill="#37474f" >Build from scratch</text><rect x="280" y="334" width="216" height="18" rx="4" fill="#e53935" opacity="0.85"/><text x="540" y="348" font-size="11.5" text-anchor="start" fill="#37474f" >Huge text (trillions of tokens ⚠️)</text><text x="10" y="386" font-size="12" text-anchor="start" fill="#37474f" >· In ordinary work, what to try first is the top 3 rows (weights unchanged). If that is not enough, LoRA; if that still fails, serious fine-tuning.</text><text x="10" y="406" font-size="12" text-anchor="start" fill="#37474f" >· Individuals and small teams do not usually do pretraining (there are cases like Suzume, but its performance is unpublished).</text></svg></div>

### 3.1 Methods that do not change the weights (start here)
| Method | What it does | Suited for | Not suited for |
|---|---|---|---|
| Prompt / few-shot | Put instructions and examples in the context | Format, tone, simple tasks | Making it memorize long knowledge |
| RAG (retrieval-augmented generation) | Search for documents related to the question and add them to the prompt | Using up-to-date or internal knowledge | Changing tone or reasoning habits |
| Tool calling | Have it call calculation, search or APIs | Accurate calculation, external operations | — |
| Generation settings | temperature, top-p, max length | Adjusting stable vs. diverse | Adding knowledge |

### 3.2 Methods that change the weights
| Method | What changes | Data to prepare | Example purpose |
|---|---|---|---|
| **SFT** (supervised fine-tuning) | All weights (or part) | Pairs of "instruction → desired answer" | Match tone, format or a specific task |
| **LoRA / PEFT** | Keep the original weights fixed and train only small added matrices (low rank) | Same as above | SFT-equivalent with fewer GPUs |
| **RLHF / DPO** | Fix the weights using preference comparisons ("A is better") | Pairs of a good and a bad answer to the same question | Safety, preferred ways of answering |
| **Pretraining** | All weights from scratch | Huge text | Build a new foundation model |

**Values adjusted in training (hyperparameters)**: learning rate, batch size, number of epochs. For LoRA: the size of the added matrices (rank r) and which layers to attach them to (⚠️ general knowledge).

**Rules of thumb for choosing (⚠️ my own organization)**
- Lacking knowledge → **RAG**. Cramming new facts in by fine-tuning is easily forgotten and hard to update.
- Tone, output format, domain-specific phrasing → **prompt → LoRA/SFT**.
- Safety, preference adjustment → **DPO etc.**
- Slow or heavy → **quantization (reduce the number of bits of the weights) / distillation (train a small model on the answers of a large model)**.

## 4. Implementation — what is written in which code (material for reproduction)

### 4.1 Reference implementations and prerequisites for reproduction
| Item | Content | Confidence |
|---|---|---|
| Reference implementation | **nanoGPT** (Andrej Karpathy. MIT license) <https://github.com/karpathy/nanoGPT>. `model.py` is about 330 lines and contains the whole GPT; `train.py` is about 340 lines and is the training loop | Fetched the source on 2026-12-09 and read it in full. As of the latest commit on master, `3adf61e` (2025-11-12). **Not executed** |
| LoRA implementation | **PEFT** (Hugging Face) <https://github.com/huggingface/peft>: `src/peft/tuners/lora/layer.py` and `config.py` | Same as above (fetched the main branch and read it; the commit was not recorded) |
| DPO implementation | **TRL** (Hugging Face) <https://github.com/huggingface/trl>: `trl/trainer/dpo_trainer.py` and `dpo_config.py` | Same as above |
| Sampling implementation | **Transformers**: `generation/logits_process.py` | Same as above |
| Environment (from the README) | `pip install torch numpy transformers datasets tiktoken wandb tqdm` (nanoGPT README line 22) | As stated in the README. **Not run to confirm** |

**The line numbers in this chapter refer to the files at the fetch time above.** Repositories get updated, so when reproducing, specify the same commit (e.g. `git clone https://github.com/karpathy/nanoGPT && git checkout 3adf61e`. ⚠️ The checkout procedure is ordinary git usage and has not been run).

> nanoGPT is a **GPT-2 type** (positions are a learned embedding `wpe`, activation is GELU, LayerNorm). Recent Llama-family models use RoPE for positions, RMSNorm for normalization and SwiGLU for the FFN (⚠️ general knowledge; not confirmed here). The "way of structuring" is the same, but the components differ.

### 4.2 Which code corresponds to each part of the diagram (nanoGPT)
| Part of the diagram | File:line | What it does |
|---|---|---|
| Embedding (token + position) | model.py:126-133, 177-179 | Adds `wte` (vocab size × dimension) and `wpe` (max length × dimension) |
| Block (N layers) | model.py:94-106, 180-181 | `x = x + attn(ln_1(x))` → `x = x + mlp(ln_2(x))`. Repeated `n_layer` times |
| Attention | model.py:29-76 | Makes Q, K, V with one linear layer, splits into heads, and computes attention with a causal mask |
| FFN | model.py:78-92 | `n_embd → 4×n_embd → n_embd` (GELU) |
| Output head and loss | model.py:133, 186-187 | `lm_head` (scores of vocabulary size) and cross-entropy |
| Sharing token weights | model.py:138 | Makes the input embedding table and the output head the same weights (weight tying) |
| Training data for next-token prediction | train.py:123-125 | Input `x = data[i : i+T]`, target `y = data[i+1 : i+1+T]` (shifted by one) |
| Learning-rate schedule | train.py:231-242 | Linear warmup → cosine decay |
| Gradient accumulation and clipping | train.py:292-309 | Add up several small batches and then update. Limit the gradient norm to 1.0 |
| Optimizer | model.py:263-287 | AdamW. Weight decay only on weights with 2 or more dimensions (not on biases or normalization) |
| Inference (sampling) | model.py:305-330 | temperature, top-k, softmax, multinomial |

### 4.3 Checking with code (intent → code → explanation)

**① The body of one block (Pre-LN)** — the true nature of "stacking blocks" in a Transformer is these 4 lines.
```python
# model.py:103-106 (nanoGPT. MIT)
def forward(self, x):
    x = x + self.attn(self.ln_1(x))
    x = x + self.mlp(self.ln_2(x))
    return x
```
- **Explanation**: Normalization (`ln_1`) is placed **before the Attention**, and its output is added to the original `x` (residual). This is **Pre-LN**. The original paper was Post-LN, which places normalization after the addition. Pre-LN is said to have stable gradients early on and to be trainable even without warmup (Xiong et al.; see 4.4 below).

**② The core of Attention** — make queries, keys and values and compute attention with a causal mask.
```python
# model.py:56-59, 64 (excerpt)
q, k, v = self.c_attn(x).split(self.n_embd, dim=2)          # make Q, K, V with a single linear layer
k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # split into heads
...
y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=..., is_causal=True)
```
- **Explanation**: `is_causal=True` masks so that each position **does not see future tokens**. The number of heads `n_head` is the number that evenly divides the dimension `n_embd` (dimension of one head = `n_embd / n_head`).

**③ FFN**
```python
# model.py:82-91 (excerpt)
self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
self.gelu   = nn.GELU()
self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
```
- **Explanation**: It **widens the dimension 4× and returns**. From this, **the share of parameters can be calculated** (next table).

**Counting parameters from the code** (my calculation. `bias=False`, GPT-2 small setting: `n_embd=768, n_layer=12, vocab=50304, block_size=1024`)
| Component | Formula | Count |
|---|---|---|
| Attention (1 layer) | `c_attn` 3d² + `c_proj` d² = 4d² | 2,359,296 |
| FFN (1 layer) | `c_fc` 4d² + `c_proj` 4d² = 8d² | 4,718,592 |
| 1 block (+ 2 LayerNorms) | 12d² + 2d | 7,079,424 |
| 12 blocks | | 84,953,088 |
| Token embedding `wte` (shared with the output head) | 50304 × 768 | 38,633,472 |
| Position embedding `wpe` | 1024 × 768 | 786,432 |
| Total (including the final LayerNorm 768) | | 124,373,760 (about 124 million; matches the README's "124M") |

→ **FFN share of one block = 8d² ÷ (12d²+2d) = about 66.7%** (= about 2/3). My earlier statement "most parameters are in the FFN; about 2/3 in the standard configuration" is **backed by this code calculation** (though only for the standard configuration that widens the FFN 4×; the share changes with configurations such as SwiGLU ⚠️). The token embedding is also large at about 38.63 million (about 31% of the total), so **the smaller the model, the larger the share of the embedding**.

**④ Sampling at inference** — temperature and top-k are just a few lines.
```python
# model.py:318-326 (excerpt)
logits = logits[:, -1, :] / temperature                    # divide the last position's scores by temperature
if top_k is not None:
    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
    logits[logits < v[:, [-1]]] = -float('Inf')            # exclude everything but the top k
probs = F.softmax(logits, dim=-1)
idx_next = torch.multinomial(probs, num_samples=1)         # pick one according to the probabilities
```
- **Explanation**: Since temperature **divides**, above 1 the differences between scores shrink (flatter = more scattered), and below 1 they widen (sharper = more stable). top-p is, in Hugging Face's `TopPLogitsWarper` (`logits_process.py:502-`), keeping only the candidates until the cumulative probability reaches `top_p` (it excludes tokens with `cumulative_probs <= (1 - top_p)`).

**⑤ Learning-rate schedule**
```python
# train.py:231-242 (excerpt)
if it < warmup_iters:      return learning_rate * (it + 1) / (warmup_iters + 1)   # linear warmup
if it > lr_decay_iters:    return min_lr
decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))                              # cosine decay
return min_lr + coeff * (learning_rate - min_lr)
```
- **Explanation**: Over the first `warmup_iters` steps the learning rate rises from 0 to `learning_rate`, then falls along a cosine to `min_lr`. The defaults in `train.py` are `learning_rate=6e-4`, `warmup_iters=2000`, `min_lr=6e-5` (1/10 of the maximum; the comment refers to Chinchilla).

**⑥ The substance of LoRA (PEFT)** — the implementation of "keep the original weights fixed, train only two small matrices".
```python
# peft/tuners/lora/layer.py:267-268, 285, 1212 (excerpt)
self.lora_A[adapter_name] = nn.Linear(self.in_features, r, bias=False)     # input dimension → r
self.lora_B[adapter_name] = nn.Linear(r, self.out_features, bias=lora_bias) # r → output dimension
self.scaling[adapter_name] = lora_alpha / r                                  # (lora_alpha / sqrt(r) if use_rslora)
...
result = result + lora_B(lora_A(dropout(x))) * scaling                       # add to the original layer's output
```
- **Explanation**: To the output `result` of the original linear layer, it **adds a low-rank path B(A(x)) × scaling**. Only `A` and `B` are trained, and the additional parameters per layer are **r × (input dimension + output dimension)**. The initial value is `B = 0` (around layer.py:375), so **at the start of training the output is the same as the original model**. PEFT's defaults are `r=8`, `lora_alpha=8`, `lora_dropout=0.0` (config.py:708, 728, 729).

**⑦ The DPO loss (TRL)**
```python
# trl/trainer/dpo_trainer.py:1495-1516 (excerpt)
delta_score = chosen_scores - rejected_scores            # difference between the "good answer" and the "bad answer"
per_sequence_loss = -F.logsigmoid(self.beta * delta_score)  # when loss_type="sigmoid"
```
- **Explanation**: A **binary-classification loss** that makes the good answer's score higher than the bad answer's. `beta` (default 0.1; dpo_config.py) is the strength of how far the model may move from the original model. From the variable name (`chosen_logratios`), `chosen_scores` can be read as the ratio (logratio) of log-probabilities between the model being trained and the **reference model** (the line that defines it has not been confirmed ⚠️). DPO's default learning rate is `1e-6`, smaller than the Hugging Face training default of `5e-5` (comment at dpo_config.py:155).

**⑧ A minimal example of attaching LoRA to your own model (written by me; not run)**
```python
from peft import LoraConfig, get_peft_model
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                    target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(base_model, config)   # base_model is a causal LM loaded with transformers
model.print_trainable_parameters()           # check the share being trained
```
- **Intent**: Attach LoRA only to the Q and V linear layers of attention, keeping the trained parameters to a few percent or less of the original.
- **Explanation**: `r`, `lora_alpha`, `lora_dropout` and `target_modules` are arguments of PEFT's `LoraConfig` (names confirmed in config.py. **Running this example and the validity of the values are unconfirmed**). The names for `target_modules` **differ per model** (Llama-family uses `q_proj`/`v_proj`. In nanoGPT, Q, K and V are in a single `c_attn`, so you would specify `c_attn` ⚠️).

### 4.4 "What happens if I change this?" (with evidence)

**A. Model shape (Table 3 of the original Transformer paper. English–German translation. Values are on the development set)**
Source: Table 3 of Vaswani et al. "Attention Is All You Need" (arXiv 1706.03762). I extracted and checked the table from the ar5iv HTML (<https://ar5iv.labs.arxiv.org/html/1706.03762>). Base: N=6, d_model=512, d_ff=2048, h=8, d_k=64, dropout=0.1, ε_ls=0.1 → **PPL 4.92, BLEU 25.8, 65 million parameters**. Lower PPL is better; higher BLEU is better.

| What was changed | Value | PPL | BLEU | Parameters | Reading |
|---|---|---|---|---|---|
| Number of heads h (compute held constant) | 1 | 5.29 | 24.9 | — | One head has a BLEU 0.9 lower than the best |
| | 4 / 16 / 32 | 5.00 / 4.91 / 5.01 | 25.5 / 25.8 / 25.4 | — | Too many also lowers it |
| Key dimension d_k | 16 / 32 | 5.16 / 5.01 | 25.1 / 25.4 | 58M / 60M | **Making d_k smaller lowers quality** |
| Number of layers N | 2 / 4 / 8 | 6.11 / 5.19 / 4.88 | 23.7 / 25.3 / 25.5 | 36M / 50M / 80M | PPL improves with more layers, but **BLEU at N=8 (25.5) is lower than the base (N=6, 25.8)**. PPL and BLEU do not agree |
| d_model | 256 / 1024 | 5.75 / 4.66 | 24.5 / 26.0 | 28M / 168M | Larger is better, but parameters increase |
| d_ff | 1024 / 4096 | 5.12 / 4.75 | 25.4 / 26.2 | 53M / 90M | A larger FFN is better |
| dropout | 0.0 / 0.2 | 5.77 / 4.95 | 24.6 / 25.5 | — | **0 makes it worse** (in this setting) |
| Label smoothing ε_ls | 0.0 / 0.2 | 4.67 / 5.47 | 25.3 / 25.7 | — | **PPL gets worse but BLEU goes up** (do not judge good or bad by PPL alone) |
| Position representation | Learned embedding (instead of sinusoid) | 4.92 | 25.7 | — | Almost the same (nanoGPT uses a learned embedding) |

- **How to use it**: It gives a feel for "what gets better and what grows when you enlarge something". **However, these are the results of a 2017 translation model (about 65 million parameters), and whether they carry over directly to modern large LLMs is a separate question** (⚠️).

**B. Training settings**
| What is changed | What happens | Evidence | Confidence |
|---|---|---|---|
| **Warmup (the period at the start when the learning rate is raised)** | Necessary with Post-LN. **With Pre-LN it can be omitted with comparable results, reducing training time and tuning** | The abstract of Xiong et al., arXiv 2002.04745 (full text fetched via ar5iv). The nanoGPT block is Pre-LN (model.py:104), and the author's comment is also "warmup may not be needed" (config/train_shakespeare_char.py) | A claim of the paper (abstract confirmed). Not tried in nanoGPT |
| **Ratio of model size to data size** | For a fixed compute budget, **it is optimal to scale model size and number of training tokens in the same proportion** (if the size doubles, the tokens double too) | The abstract of Hoffmann et al. (Chinchilla), arXiv 2203.15556. nanoGPT also refers to Chinchilla in the comments of `lr_decay_iters` and `min_lr` (train.py:67-68) | A claim of the paper (abstract confirmed) |
| **dropout** | 0 is fine for pretraining; try 0.1 or more for fine-tuning | Comment at nanoGPT train.py:55 (the author's rule of thumb). In Vaswani Table 3(D), dropout 0.0 is worse | Rule of thumb + experiment on translation |
| **Learning rate, batch size, gradient clipping** | — | **Evidence not collected**. I can show nanoGPT's defaults (lr=6e-4, batch = 12 × 40 accumulation steps, clip 1.0), but the effect of changing them is unconfirmed | ⚠️ |

**C. Inference (generation) settings — adjustments that do not change the weights**
Source: Table 1 of Holtzman et al. "The Curious Case of Neural Text Degeneration" (arXiv 1904.09751). Fetched from ar5iv (<https://ar5iv.labs.arxiv.org/html/1904.09751>). Continuations of WebText passages were generated and compared with human text. **Human values**: Perplexity 12.38, Self-BLEU4 0.31, Repetition 0.28%.

| Method | Perplexity | Self-BLEU4 | Repetition % | HUSE | Reading |
|---|---|---|---|---|---|
| Greedy (pick the max probability) | 1.50 | 0.50 | **73.66** | — | **Repeats the same phrases** (degeneration) |
| Beam b=16 | 1.48 | 0.44 | 28.94 | — | Much repetition |
| Pure Sampling (as is) | 22.73 | 0.28 | 0.22 | 0.67 | Too "surprising" compared to humans (high Perplexity) |
| Sampling t=0.9 | 10.25 | 0.35 | 0.66 | 0.79 | Lowering temperature gives something in between |
| Top-k=40 | 6.88 | 0.39 | 0.78 | 0.19 | Perplexity is lower than humans and HUSE is also low (0.19) |
| Top-k=40, t=0.7 | 3.48 | 0.44 | 8.86 | 0.08 | Narrowing and lowering further increases repetition |
| **Nucleus p=0.95** | 13.13 | 0.32 | 0.36 | **0.97** | Closest to the human values (the paper's proposal) |

- **Reading**: Choosing only "high-probability tokens" **falls into repetition**. Yet sampling as is is **too surprising**. **top-p=0.95 was close to the statistics of human text** (a claim of the same paper). There is also a note in the Hugging Face code that "real LLMs set top_p to 0.9–0.95" (docstring of TopP in logits_process.py).
- **Caution**: The paper's body says GPT-2 Large was used for the experiment, but **whether Table 1 uses the same model is unconfirmed** (⚠️). HUSE for Top-k and Nucleus is a value computed by interpolation (table note). **These are 2019 GPT-2 results, and whether recent models behave the same is a separate question** (⚠️).

**D. LoRA settings (original LoRA paper. GPT-3 175B. Values are validation accuracy. Tables 5 and 6)**
Source: Hu et al. "LoRA" (arXiv 2106.09685). Fetched from ar5iv (<https://ar5iv.labs.arxiv.org/html/2106.09685>).

*Which weight matrices to attach to (the number of trained parameters was equalized at 18M. Table 5)*
| Matrices attached | Rank r | WikiSQL (±0.5%) | MultiNLI (±0.1%) |
|---|---|---|---|
| Wq only | 8 | 70.4 | 91.0 |
| Wk only | 8 | 70.0 | 90.8 |
| Wv only | 8 | 73.0 | 91.0 |
| Wo only | 8 | 73.2 | 91.3 |
| Wq, Wk | 4 | 71.4 | 91.3 |
| **Wq, Wv** | 4 | **73.7** | 91.3 |
| Wq, Wk, Wv, Wo | 2 | 73.7 | **91.7** |

*Varying the rank r (Table 6. WikiSQL example)*
| Matrices attached | r=1 | r=2 | r=4 | r=8 | r=64 |
|---|---|---|---|---|---|
| Wq only | 68.8 | 69.6 | 70.5 | 70.4 | 70.0 |
| Wq, Wv | 73.4 | 73.3 | 73.7 | 73.8 | 73.5 |
| Wq, Wk, Wv, Wo | 74.1 | 73.7 | 74.0 | 74.0 | 73.9 |

- **Reading**: ① With the same number of parameters, **assigning a small r to several matrices is better than assigning a large r to one kind of matrix** (the paper's statement). ② **r=1 can be sufficient** in some cases (Wq+Wv), but with Wq alone a large r is needed. ③ **Increasing r does not improve results** (r=8 and r=64 are almost the same).
- **Caution**: These are results on GPT-3 175B tasks (WikiSQL, MultiNLI). **They may not hold for smaller models or other tasks**. The paper itself writes that it does not expect a small r to work for all tasks (especially for languages different from pretraining, etc.).

**E. Preference tuning (DPO)**
- The loss formula and defaults are as in ⑦ above (confirmed in the TRL source). The abstract of the DPO paper claims it is "simpler and more stable than RLHF and **needs no major hyperparameter tuning**" (arXiv 2305.18290; fetched via ar5iv).
- **I did not collect numerical effects of changing β this time** (⚠️ evidence not collected). If needed, look in the experiments section of the DPO paper or in the TRL documentation.

### 4.5 Reproduction steps (nanoGPT. As stated in the README. **I have not run them**)
| Stage | Command (README line) | Expectation (as stated in the README) |
|---|---|---|
| Prepare a small character-level example | `python data/shakespeare_char/prepare.py` (line 40) | The data becomes `train.bin` and `val.bin` |
| Train on a GPU | `python train.py config/train_shakespeare_char.py` (line 48) | Settings: 6 layers, 6 heads, 384 dimensions, context 256, dropout 0.2, lr 1e-3, 5000 steps (config file) |
| Generate text | `python sample.py --out_dir=out-shakespeare-char` (line 54) | Shakespeare-like strings (around README line 80) |
| Scaled-down version on CPU | `python train.py config/train_shakespeare_char.py --device=cpu --compile=False --eval_iters=20 --log_interval=1 --block_size=64 --batch_size=12 --n_layer=4 --n_head=4 --n_embd=128 --max_iters=2000 --lr_decay_iters=2000 --dropout=0.0` (line 85) | About 3 minutes; loss about 1.88 (line 88) |
| Reproducing GPT-2 pretraining | README lines 112-121 | About 4 days on 8×A100; loss about 2.85 (as stated in the README) |
| Fine-tuning | `python train.py config/finetune_shakespeare.py` (line 163) | From GPT-2 weights, 20 steps at a constant small learning rate (3e-5) (config file) |

**How to run experiments changing one knob at a time (my proposal. ⚠️ This is an experiment plan; there are no results yet)**
1. Use the scaled-down CPU version above as the baseline and **change only one thing at a time** (e.g. `--n_layer=2/4/8`, `--n_head=1/4/8`, `--dropout=0.0/0.2`).
2. The metric to compare is the **validation loss** (val loss) that `train.py` prints. Compare with the **same seed** (it is fixed with `torch.manual_seed(1337 + seed_offset)` at `train.py:106`). However, the **problem of the random-number stream drifting due to mid-training evaluation** is addressed in the paper Silent Unpairing from the first installment. Compare over several seeds.
3. Record the changed values and the results (val loss, time) in a table. Using the same form as Vaswani's Table 3 lets you compare with the paper's values.

## 5. Comprehension check (answers on the next page)

1. In which of ① to ⑤ do an LLM's weights "change"?
2. Which has more parameters, Attention or FFN (in the standard configuration)?
3. "I want it to answer about the latest internal regulations." What should I try first?
4. In LoRA, what is trained: the original weights or the small added matrices?
5. What happens to the output if you raise temperature?
6. Why is generating a long text done "one token at a time"?

<div style="page-break-before: always"></div>

### Answers
1. ③ Pretraining and ④ Further training (they do not change in ⑤).
2. FFN (about 2/3 in the standard configuration ⚠️).
3. **RAG** (without changing the weights, search the regulation documents and add them to the prompt).
4. The small added matrices (the original weights stay fixed).
5. Low-probability tokens are chosen more easily, making it more diverse (stability decreases).
6. Because the probability of the next token depends on the tokens so far, there is no choice but to append the token produced to the input and produce the next one again.

## 6. Terms

| Term | Meaning (⚠️ general knowledge) |
|---|---|
| Token | One unit of the vocabulary table. A word or a fragment of characters |
| Embedding | A table from token ID → vector |
| Attention (Q, K, V) | Computes which of the past tokens to emphasize, using queries, keys and values |
| FFN | A 2-layer MLP that transforms each position separately. Most of the parameters |
| Logits / softmax | Scores for every vocabulary token / the function that turns them into probabilities |
| Pretraining / SFT / RLHF / DPO | Next-token learning / fine-tuning on instruction-response pairs / reinforcement learning from human preferences / direct optimization on comparison pairs |
| LoRA / PEFT | Memory-saving fine-tuning that trains only low-rank added matrices |
| RAG | A method that adds documents by search and has the model answer |
| KV cache | A mechanism that stores past K and V to speed up inference |
| Context length | The upper limit of the number of tokens that can be fed in at once |

## 7. References

**Fetched, with tables or body text read (2026-12-09)**
- Vaswani et al. "Attention Is All You Need" (arXiv 1706.03762) Table 3 <https://ar5iv.labs.arxiv.org/html/1706.03762>
- Hu et al. "LoRA" (arXiv 2106.09685) Tables 5 and 6 <https://ar5iv.labs.arxiv.org/html/2106.09685>
- Holtzman et al. "The Curious Case of Neural Text Degeneration" (arXiv 1904.09751) Table 1 <https://ar5iv.labs.arxiv.org/html/1904.09751>
- Xiong et al. "On Layer Normalization in the Transformer Architecture" (arXiv 2002.04745) abstract only <https://ar5iv.labs.arxiv.org/html/2002.04745>
- Hoffmann et al. Chinchilla (arXiv 2203.15556) abstract only <https://ar5iv.labs.arxiv.org/html/2203.15556>
- Rafailov et al. DPO (arXiv 2305.18290) abstract only <https://ar5iv.labs.arxiv.org/html/2305.18290>

**Source code read (2026-12-09. None of it executed)**
- nanoGPT (MIT) <https://github.com/karpathy/nanoGPT> — `model.py`, `train.py`, README, config (commit 3adf61e)
- PEFT <https://github.com/huggingface/peft> — `tuners/lora/layer.py`, `config.py`
- TRL <https://github.com/huggingface/trl> — `trainer/dpo_trainer.py`, `dpo_config.py`
- Transformers <https://github.com/huggingface/transformers> — `generation/logits_process.py`

**Unconfirmed (the arXiv numbers are from my memory. Not opened)**
- InstructGPT (arXiv 2203.02155)
- RAG (arXiv 2005.11401)
