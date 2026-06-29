# AUTORESEARCH.md — Instructions for the LSTM auto-research agent

You are iterating on a lightcurve classification model for the **StarEmbed**
dataset (multi-class, 7 classes, padded sequences). Your single goal: push the
six metrics returned by the harness as high as possible **for an LSTM
architecture on a fixed feature set**.

This is a deliberately constrained study. Unlike an open auto-research loop, here
**the features are frozen and only the model is yours to change.** Everything you
do happens in one file: `model.py`.

---

## 1. The single editable file

| File | What it contains | Editable? |
|---|---|---|
| `model.py` | The LSTM model class, all hyperparameters, optimizer, loss. | ✅ **YES — this is the only file you may change** |
| `feature_engineering.py` | The 4 fixed input features. | ❌ **FROZEN** |
| `train.py` | Data loading, training loop, metrics, checkpointing. | ❌ FROZEN |
| `auto_research_main.ipynb`, `run_on_kaggle.py`, `run_locally.py`, `AUTORESEARCH.md` | Harness / docs. | ❌ FROZEN |

If you edit anything other than `model.py`, the experiment is invalid. The harness
imports your code by name — break the contract in §2 and the run fails with no metrics.

### The fixed feature set (do not try to change it)

`feature_engineering.py` always produces exactly **four** features per timestep
(`input_dim == 4`):

| feature | meaning |
|---|---|
| `mjd_delta` | time since the object/passband's first observation |
| `lgwave` | log passband wavelength (chromatic channel id) |
| `flux_scaled` | per-(object, passband) z-scored flux |
| `flux_err_scaled` | flux error scaled by the same per-(object, passband) std |

Sequences are padded/truncated to `PAD_LENGTH = 512`. You cannot add channels,
change normalization, fold on period, augment, or window the data — that all lives
in the frozen files. **Your only lever is the model and the training regime.**

---

## 2. What you may change in `model.py`

You may rewrite `model.py` freely **as long as both contracts below hold.**

### 2a. The LSTM-core architectural constraint (hard rule)

The model must remain, at its core, an **LSTM sequence encoder feeding a
classification head**. Concretely:

- **Required:** the temporal/sequence model is a `torch.nn.LSTM`. The whole point
  of this study is to find the best *LSTM* — so the recurrent core is mandatory.
- **Allowed (tune freely):**
  - LSTM depth (number of stacked layers), hidden size, bidirectionality,
    inter-layer dropout, residual/skip connections between stacked LSTM layers.
  - An optional linear input projection and/or `LayerNorm` before the LSTM.
  - The pooling over LSTM outputs (mean / max / last-state / **attention
    pooling** / concatenations of these).
  - The MLP classification head (depth, width, dropout, activations, norm).
  - Weight init.
- **Forbidden:** replacing or bypassing the LSTM with a Transformer,
  attention-only encoder, TCN, CNN, or pure MLP as the sequence model. Attention
  is allowed *only as a pooling layer in the head*, never as the primary temporal
  encoder. Do not add convolutional sequence-mixing layers in place of the LSTM.

If you are unsure whether a change keeps the "LSTM at the core" spirit, it
probably doesn't — keep the `nn.LSTM` the thing that reads the sequence.

### 2b. The public contract (do not change these signatures)

```python
# Hyperparameters consumed by the harness — keep these names and types.
BATCH_SIZE: int
NUM_EPOCHS: int
LEARNING_RATE: float
WEIGHT_DECAY: float
EARLY_STOP_PATIENCE: int
EARLY_STOP_MIN_DELTA: float
MAX_TRAIN_SECONDS: int               # keep <= 45 * 60 = 2700

def build_model(input_dim: int, num_classes: int) -> torch.nn.Module:
    # forward(sequences, padding_mask) -> logits
    #   sequences:    [B, PAD_LENGTH, input_dim]  float  (input_dim == 4)
    #   padding_mask: [B, PAD_LENGTH]             bool, True at PAD
    #   logits:       [B, num_classes]            raw, pre-softmax

def build_optimizer(model) -> torch.optim.Optimizer: ...
def build_criterion(class_weights: torch.Tensor) -> nn.Module: ...
    # called as: criterion(logits, labels) -> scalar loss
```

Rules:
- The forward signature is exactly `(sequences, padding_mask)` — two positional
  tensors. Don't add or rename arguments.
- Logits must be raw (no softmax); the harness applies softmax for metrics.
- Output shape must be `[B, num_classes]`.
- `MAX_TRAIN_SECONDS` may be lowered for fast experiments but never raised
  above `45 * 60 = 2700`.
- The model must accept `nn.DataParallel` wrapping. No stateful side effects in
  `forward`.

### 2c. The training loop is yours — through `model.py`

`train.py` is frozen, but every training-loop knob you care about is exposed *to*
it from `model.py`. To "change the training loop," change:

- **Epochs / budget:** `NUM_EPOCHS`, `MAX_TRAIN_SECONDS`.
- **Early stopping:** `EARLY_STOP_PATIENCE`, `EARLY_STOP_MIN_DELTA`.
- **Batch size:** `BATCH_SIZE`.
- **Optimizer:** `build_optimizer` — any `torch.optim` optimizer, weight decay,
  betas, etc.
- **LR schedule:** must self-step inside the optimizer (train.py calls
  `optimizer.step()` once per batch and steps no external scheduler). Subclass
  your optimizer and adjust `param_groups[*]["lr"]` in its `step()` — e.g. linear
  warmup + cosine decay.
- **Loss:** `build_criterion` — class weights are passed in (inverse-frequency);
  use them or ignore them. Focal loss, label smoothing, logit adjustment, etc.
  are all fair game (they're model/loss choices, not feature changes).

---

## 3. Fixed harness behaviour (what you are optimising against)

`train.py` does, in order:

1. Loads `StarEmbed_final_{train,val,test}.parquet`.
2. `train_prep = build_dataset(train_df)` — defines `class_to_target`.
   `val_prep` / `test_prep` reuse it.
3. Computes inverse-frequency class weights from train labels, passes them to
   `build_criterion`.
4. Train loop with three exit conditions, checked at the end of each epoch:
   - `epoch == NUM_EPOCHS`,
   - elapsed wall-clock `>= MAX_TRAIN_SECONDS`,
   - val loss has not improved by `>= EARLY_STOP_MIN_DELTA` for
     `EARLY_STOP_PATIENCE` consecutive epochs.
5. Best-val-loss checkpoint is restored before final evaluation.
6. Reports six metrics on val and test:
   `Accuracy`, `Balanced Accuracy`, `Macro F1`, `Weighted F1`,
   `ROC AUC (micro)`, `ROC AUC (macro)`.

---

## 4. Running an experiment

After editing `model.py`:

**Local (GPU/MPS):**
```bash
cd valentin/auto_research_lstm
python run_locally.py                       # full run on the shared dataset/ symlink
python run_locally.py --num-epochs 2 --max-train-seconds 120   # quick smoke test
```

**Kaggle:**
```bash
cd valentin/auto_research_lstm
python run_on_kaggle.py --username <kaggle-user>
```
This pushes the four pipeline files to the Kaggle kernel `starembed-lstm-research`
(separate from the original `starembed-auto-research` kernel), polls until it
finishes, and writes results. Use `_robust_wait.py <run_dir>` to wait robustly
and `_extract_result.py <run_dir>` to parse a harvested log.

Either runner writes:

```
runs/<UTC-timestamp>/
├── build/ (kaggle) or output/   # what was uploaded / raw logs
└── result.json                  # parsed metrics  ← this is what you read
```

`result.json` schema:

```json
{
  "metrics_val":  {"Accuracy": .., "Balanced Accuracy": .., "Macro F1": ..,
                   "Weighted F1": .., "ROC AUC (micro)": .., "ROC AUC (macro)": ..},
  "metrics_test": { ... same keys ... },
  "epochs_completed": 40,
  "train_seconds":   812.4,
  "stopped_reason":  "early_stop",   // or "time_budget" | "max_epochs"
  "best_val_loss":   0.71,
  "train_losses":    [...],
  "val_losses":      [...],
  "num_classes":     7,
  "input_dim":       4
}
```

If `result.json` is missing, the run crashed before training finished — read the
log under `runs/<stamp>/output/*.log` for the traceback and fix `model.py`.

**Always smoke-check locally before a full/Kaggle run:**
```bash
python -c "import torch, feature_engineering as fe, model as M; \
m = M.build_model(input_dim=4, num_classes=7); \
x = torch.randn(3, fe.PAD_LENGTH, 4); pm = torch.zeros(3, fe.PAD_LENGTH, dtype=torch.bool); pm[:, 10:] = True; \
o = m(x, pm); assert o.shape == (3, 7), o.shape; \
opt = M.build_optimizer(m); crit = M.build_criterion(torch.ones(7)); \
loss = crit(o, torch.tensor([0,1,2])); loss.backward(); opt.step(); print('contract OK', o.shape)"
```

---

## 5. Iteration workflow (use the subagents)

This loop is **subagent-driven**. The role prompts live in `.opencode/agents/`:

- **DataScientist** (`data-scientist.md`) — read-only ML scientist. Scoped to this
  study: it proposes ONE concrete LSTM-architecture / training-regime hypothesis
  at a time (depth, width, bidirectionality, pooling, head, optimizer, LR
  schedule, loss, regularization, batch/epoch budget). It does **not** propose
  feature changes (features are frozen).
- **PythonCoder** (`python-coder.md`) — implements the hypothesis as the smallest
  correct edit to `model.py`, keeping the LSTM core and the §2 contract.

Per experiment:

1. **Read** the latest `runs/*/result.json` and the tail of `EVOLUTION.md` to know
   the current best-val baseline. (The very first run establishes the baseline.)
2. **Dispatch DataScientist** for ONE hypothesis (or form it yourself with full
   context). One change per run — never combine two ideas in a single run.
3. **Dispatch PythonCoder** to implement that single change in `model.py`.
4. **Smoke-check locally** (the one-liner in §4) to confirm the contract holds.
5. **Run** with `run_locally.py` (or `run_on_kaggle.py`).
6. **Compare** `metrics_val` (primary; low-variance) and `metrics_test`
   (sanity; do not crater) against the previous best. **Never tune on test.**
7. **Append exactly one entry** to `EVOLUTION.md`, at the end, in this format:

   ```markdown
   ## <UTC-timestamp matching runs/ dir>  —  <one-line hypothesis>

   **Change:** what you edited in `model.py` (1–3 lines, line refs encouraged).

   **Rationale:** why this should help (mechanism).

   **Result:** `stopped_reason=<...>  epochs=<n>  train_s=<sec>`

   | metric | val | test | Δval vs prev best |
   |---|---|---|---|
   | Accuracy          | 0.xx | 0.xx | +0.0x |
   | Balanced Accuracy | ...  | ...  | ...   |
   | Macro F1          | ...  | ...  | ...   |
   | Weighted F1       | ...  | ...  | ...   |
   | ROC AUC (micro)   | ...  | ...  | ...   |
   | ROC AUC (macro)   | ...  | ...  | ...   |

   **Verdict:** keep / revert / inconclusive — and why (1 sentence).
   ```

8. **Promote** the change (keep it in `model.py`) only if val improves and test
   doesn't crater; otherwise revert before the next experiment.

Read `EVOLUTION.md` before every new experiment so you don't repeat work and
always compare against the current best-val baseline.

---

## 6. Principles for this constrained study

- The signal is fixed; the only headroom is **how well the LSTM models it and how
  well it's trained.** Spend your budget on capacity/regularization balance,
  pooling, optimizer/LR schedule, and loss shaping for the minority classes.
- One change per run, or you won't know what helped.
- Judge on **val** (deterministic, stable). Treat single-run test deltas with
  suspicion; confirm borderline wins with a re-run.
- Keep edits minimal and the LSTM core intact.
