# EVOLUTION.md — LSTM auto-research log

Distilled, append-only history of experiments. One entry per run, newest at the
bottom. Read this before every new experiment (current best-val baseline + what's
already been tried). See `AUTORESEARCH.md` §5 for the rules and the entry format.

Study scope: features are **frozen** (4 channels); only `model.py` changes; the
model stays an **LSTM + classification head**. Compare on **val** (low-variance);
treat single-run test deltas with suspicion.

<!-- Append entries below this line. Template:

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

-->
