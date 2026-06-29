# AUTORESEARCH.md — Instructions for the auto-research agent

You are iterating on a lightcurve classification model for the **StarEmbed**
dataset (multi-class, 7 classes, padded sequences). Your job: improve the
six metrics returned by the harness by changing **only** the two editable
files. Everything else (data loading, training loop, time budget, metrics,
Kaggle upload) is fixed.

---

## 1. Files you may edit

| File | What it contains |
|---|---|
| `feature_engineering.py` | How a raw `lightcurve` dict becomes a padded `[N, 512, F]` tensor. |
| `model.py` | The model class, hyperparameters, optimizer, loss. |

## Files you must NOT edit

`train.py`, `auto_research_main.ipynb`, `run_on_kaggle.py`, `run_locally.py`, `AUTORESEARCH.md`,
and any file outside `auto_research/`. The harness imports your code by name
— if you break the contract below, the run fails and you get no metrics.

---

## 2. Public contract (do not change signatures)

### `feature_engineering.py`

```python
PAD_LENGTH: int = 512                # must stay 512
FEATURE_COLS: tuple[str, ...]        # produced feature names; len == input_dim

def build_dataset(
    df: pd.DataFrame,
    class_to_target: dict[int, int] | None = None,
) -> dict:
    # returns:
    #   sequences        np.float32 [N, PAD_LENGTH, len(FEATURE_COLS)]
    #   padding_mask     np.bool_   [N, PAD_LENGTH]   True at PAD positions
    #   labels           np.int64   [N]
    #   class_to_target  dict[int, int]   object_class -> target id in [0, C)
    #   target_to_class  dict[int, int]   inverse
    #   feature_cols     list[str]
```

Rules:
- `PAD_LENGTH` **must remain 512**.
- `FEATURE_COLS` may grow/shrink/change content, but its length must equal the
  third dim of `sequences` and must equal `input_dim` the harness passes to
  `build_model`.
- When `class_to_target` is provided (val/test), use it verbatim — never
  re-derive labels.
- Padding convention: pad rows are zeros; `padding_mask[i, t] == True` exactly
  where position `t` is padding for sample `i`.

### `model.py`

```python
# Hyperparameters consumed by the harness — keep these names and types.
BATCH_SIZE: int
NUM_EPOCHS: int
LEARNING_RATE: float
WEIGHT_DECAY: float
EARLY_STOP_PATIENCE: int
EARLY_STOP_MIN_DELTA: float
MAX_TRAIN_SECONDS: int               # keep <= 45 * 60

def build_model(input_dim: int, num_classes: int) -> torch.nn.Module:
    # forward(sequences, padding_mask) -> logits
    #   sequences:    [B, PAD_LENGTH, input_dim]  float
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
- Output shape must be `[B, num_classes]` even if `num_classes == 2`.
- `MAX_TRAIN_SECONDS` may be lowered for fast experiments but never raised
  above `45 * 60 = 2700`.
- The model must accept `nn.DataParallel` wrapping. Avoid stateful side effects
  in `forward` (no buffers updated in-place outside `nn.Module` mechanisms).

---

## 3. Fixed harness behaviour (so you know what to optimise for)

`train.py` does, in order:

1. Loads `StarEmbed_final_{train,val,test}.parquet` from
   `/kaggle/input/datasets/ionnia/starembed`.
2. `train_prep = build_dataset(train_df)` — defines `class_to_target`.
   `val_prep` and `test_prep` reuse it.
3. Computes inverse-frequency class weights from train labels, passes them to
   `build_criterion`.
4. Train loop with three exit conditions, checked at end of each epoch:
   - `epoch == NUM_EPOCHS`,
   - elapsed wall-clock `>= MAX_TRAIN_SECONDS`,
   - val loss has not improved by `>= EARLY_STOP_MIN_DELTA` for
     `EARLY_STOP_PATIENCE` consecutive epochs.
5. Best-val-loss checkpoint is restored before final evaluation.
6. Reports six metrics on val and test:
   `Accuracy`, `Balanced Accuracy`, `Macro F1`, `Weighted F1`,
   `ROC AUC (micro)`, `ROC AUC (macro)`.

Optimise the metrics

---

## 4. Running an experiment

From the repo root, after editing `feature_engineering.py` and/or `model.py`:

```bash
cd valentin/auto_research
python run_on_kaggle.py --username <kaggle-user>
```

or use `run_locally.py` for local runs

This pushes the four pipeline files to a Kaggle kernel, polls until it
finishes, downloads the log, and writes results to:

```
runs/<UTC-timestamp>/
├── build/           # what was uploaded
├── output/          # raw kaggle output (logs, etc.)
└── result.json      # parsed metrics  ← this is what you read
```

`result.json` schema:

```json
{
  "metrics_val":  {"Accuracy": 0.43, "Balanced Accuracy": 0.58,
                   "Macro F1": 0.38, "Weighted F1": 0.47,
                   "ROC AUC (micro)": 0.84, "ROC AUC (macro)": 0.88},
  "metrics_test": { ... same keys ... },
  "epochs_completed": 23,
  "train_seconds":   1812.4,
  "stopped_reason":  "early_stop",   // or "time_budget" | "max_epochs"
  "best_val_loss":   1.07,
  "train_losses":    [...],
  "val_losses":      [...],
  "num_classes":     7,
  "input_dim":       4
}
```

If `result.json` is missing, the kernel failed before training finished —
read `runs/<stamp>/output/*.log` for the traceback and fix the bug before
the next push.

---

## 5. Iteration workflow

For each experiment:

1. **Read** the latest `runs/*/result.json` to know your baseline.
2. **Form a single hypothesis**
3. **Make the smallest edit** to `feature_engineering.py` and/or `model.py`
   that tests that hypothesis.
4. **Smoke-check locally** before pushing: run
   `python -c "import feature_engineering, model; ..."` to confirm imports and
   contract still hold (see `train.py`'s contract for what is required).
5. **Push** with `run_on_kaggle.py`.
6. **Compare** `metrics_val` and `metrics_test` against the previous best.
   Promote the change only if val improves (and test does not crater) —
   never tune on test.
7. **Append a compact summary** to `EVOLUTION.md` (create the file if missing).
   Append exactly one entry per run, at the end of the file, in this format:

   ```markdown
   ## <UTC-timestamp matching runs/ dir>  —  <one-line hypothesis>

   **Change:** what you edited in `feature_engineering.py` / `model.py`
   (1–3 lines, file:line references encouraged).

   **Rationale:** what is the rational for the changes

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

   Read `EVOLUTION.md` before every new experiment so you don't repeat work
   and so you know the current best-val baseline to compare against.

Avoid combining multiple changes in one run — when something improves you
won't know which change helped, and when it regresses you won't know which
to revert.

---