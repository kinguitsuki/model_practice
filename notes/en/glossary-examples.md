🌐 **English** | [日本語](../glossary/実装例/実装例.md)

# Implementation Examples

For each term in the glossary, one piece of working code is attached. Everything is managed in a single file. The "implementation example" link in the glossary ([glossary.md](glossary.md)) leads here.

## Contents

- [Weight](#impl-重み)

---

<a id="impl-重み"></a>
### Weight ([to the table row](glossary.md#t-重み))

**Intent**: With a model that has just one weight (`w`), repeat "look at the output, fix the weight" three times. Real training is a giant version of this.

```python
w, x, target, lr = 0.5, 4.0, 3.0, 0.01
for step in range(1, 4):
    y = w * x                      # forward pass: multiply by the weight to produce the output
    grad = 2 * (y - target) * x    # gradient: how the loss changes if w is increased
    w = w - lr * grad              # update: move w in the direction that reduces the loss
    print(f"step{step}: y={y:.4f} grad={grad:.4f} -> w={w:.6f}")
```

**Output** (I ran it and confirmed. Python 3, `py w_demo.py`):

```
step1: y=2.0000 grad=-8.0000 -> w=0.580000
step2: y=2.3200 grad=-5.4400 -> w=0.634400
step3: y=2.5376 grad=-3.6992 -> w=0.671392
```

**Explanation**:
- `y` approaches the target 3 (2.0 → 2.32 → 2.54). `w` is moving from 0.5 toward 0.75 (the ideal value is 0.75).
- The loss is `(y - target)²`. Differentiating it with respect to `w` gives `2 × (y - target) × x` (`grad`).
- `lr` (learning rate) is how far to move in one step. With 0.1, the first step overshoots: `w = 0.5 + 0.1 × 8 = 1.3`.
- In Lyra, this happens simultaneously for 300 million `w`s. AdamW performs the updates (`train.py`).

**The real thing in Lyra** (`model.py`, lines 173–178. The linked full source is not in this public repository):

```python
self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)           # a table of weights, 16384 × 1024
self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
self.lm_head.weight = self.wte.weight  # weight tying
```

- The contents of `nn.Embedding(16384, 1024)` are a table of weights with 16,384 rows × 1,024 columns. 16,384 × 1,024 = 16,777,216 values.
- On line 3, the output-side weights are made identical to the input-side weights, so the count does not grow.
