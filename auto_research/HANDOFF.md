# HANDOFF — StarEmbed auto-research (session of 2026-06-08, continued)

Read `AUTORESEARCH.md` first (the rules), then this file. This captures session state,
key learnings, current tooling, and the exact next decision.

---

## 0. TL;DR — SESSION CONSOLIDATED, 6 PROMOTIONS (single-model deliverable; the "plateau" was a data-truncation artifact)

**The earlier "plateau/ceiling" was WRONG — an artifact of `build_dataset` discarding ~46% of every
light curve (keeping only the first 512 of a median-770-event series).** Once the train.py freeze was
lifted (user authorized editing train.py + architecture), exploiting the discarded data + the
true-period domain signal drove **6 promotions**. The model is **data-limited, not capacity-limited**
(AUC~0.997 saturated; residual error is ARGMAX confusion among minority periodic classes — laggards BA
and Macro-F1).

**NOTE:** a 7th promotion (multi-run softmax ENSEMBLING, R=3) was implemented and validated
(val BA 0.912 / MacroF1 0.852) but then **REMOVED at the user's request** — the canonical deliverable
is the SINGLE MODEL, no ensembling. The per-class post-hoc logit-offset lever (see §5) is the
remaining untried way to recover BA/MacroF1 within a single model.

**FINAL PROMOTED CONFIG (single model, recommended deliverable):**
per-epoch random 512-window augmentation + true-period phase fold + **phase-SORT** each window into the
folded light curve + TTA K=8 + HIDDEN_DIM 256 + LogitAdjustedCE tau=0.65 + true-period feature.
Run `20260609T063532Z` (v86).
- **val:** Acc 0.9311 · BA 0.8883 · MacroF1 0.8378 · WF1 0.9355 · AUCmi 0.9969 · AUCma 0.9947
- **test:** Acc 0.9319 · BA 0.8757 · MacroF1 0.8298 · WF1 0.9363 · AUCmi 0.9969 · AUCma 0.9944
- Snapshots (all == current files): `feature_engineering.py.promoted_baseline`,
  `model.py.promoted_baseline`, `train.py.promoted_baseline`. Revert = `cp <file>.promoted_baseline <file>`.
- Cost: ~50 min/run. NOTE the test BA/MacroF1 are a noisy single draw (±0.02 run-to-run across
  v86/exp10/exp11); the VAL metrics are the stable, trustworthy ones.

**Cumulative session gains (single model):** Acc 0.883→0.931, BA 0.80→0.888, MacroF1 0.767→0.838,
WF1 0.887→0.936, AUCmi 0.99→0.997, AUCma 0.978→0.995. Full per-experiment log = `EVOLUTION.md`.

**The 6 promotions (what worked), in order:** (1) per-epoch random-window augmentation — unlocked the
discarded data, biggest regime change; (2) TRUE catalog-period phase fold replacing FFT-estimate;
(3) test-time augmentation K=8; (4) HIDDEN_DIM 256 + tau 0.65 as one coupled capacity+counterweight
bump; (5) true catalog period as a feature value; (6) phase-SORT each window into folded contiguity
for the TCN. Principles: **true domain value beats noisy estimate; cover the full curve.**

**CLOSED axes (do NOT re-try):** added feature channels / PMA seeds 2→4 / HIDDEN_DIM 320 (overfit —
capacity saturated at 256); dropout 0.2; tau 0.55 & 0.70 (0.65 optimal); LDAM margin replacing
logit-adjust (craters BA); temporal-masking & Gaussian-jitter aug; arcsinh conditioning; cosine LR
decay; TTA K=16 (no gain over K=8); **multi-window training G=2 (train-coverage already saturated by
the per-epoch random window — no val gain).** The iter9–17 "nine reverts" were all within the
TRUNCATED-data regime — that regime, not a real ceiling, was the bottleneck.

**KEY VARIANCE NOTE for future work:** no seed anywhere → deterministic VAL metrics are stable
(BA ±0.002) but TEST BA/MacroF1 swing ±0.02 run-to-run. Always judge promotions on the VAL split
(low-variance) and treat single-run test deltas with suspicion. This is exactly why ensembling (R=3)
was the right final lever — and why it's the most trustworthy reported number.

**If resuming (only genuinely-untried, lower-EV ideas remain):** TTA-aligned early-stop val loss
(checkpoint selection currently uses a single first-512 window, not TTA); per-class/pairwise decision
thresholds tuned on val; a different architecture class. Avoid: sequence length >512 (RAM-ceiling
risk), WeightedRandomSampler oversampling (double-counts the logit-adjustment). Subagent role prompts
live in `.opencode/agents/` (DataScientist=read-only hypotheses, PythonCoder=implements).

---

## 1. Current promoted baseline (the thing to beat)

**Config** (`model.py` == `model.py.promoted_baseline` apart from the live DROPOUT probe;
`feature_engineering.py` == `feature_engineering.py.promoted_baseline`, 15 features):
- Fast regime: `EARLY_STOP_PATIENCE=15`, **constant LR 8e-4** (WarmupCosineAdamW with
  `LR_MIN_FACTOR=1.0` = no-op = constant LR).
- Loss: `LogitAdjustedCE` (Menon 2020), `LOGIT_ADJUST_TAU=0.5`.
- Arch: 15 feat → input-norm → proj → 4 dilated depthwise-sep TCN blocks → BiLSTM(192) →
  pooled [mean, std, final, 2-seed PMA, raw mean/max/std] → MLP head. `DROPOUT=0.1`.

**Same-variance promoted baseline BAND (val), from iter7/iter8/iter5 — compare against this,
BA is noisy ±0.02:**
- Accuracy 0.883–0.894 · Balanced Accuracy 0.797–0.809 · Macro F1 0.767–0.785 ·
  Weighted F1 0.887–0.897 · ROC AUC micro ~0.990 · ROC AUC macro 0.978–0.981.
- Runs ~30–37 epochs / ~1300–1600s. The robust, reproducible win of tau=0.5 is on
  **Balanced Accuracy** (~+0.012 over tau=0); other 5 metrics held at baseline within noise.

---

## 2. What THIS continued session did (all logged in EVOLUTION.md unless noted)

Pivoted from the loss lever (well-characterized) to feature/architecture. **Three experiments,
all reverted — but they produced a clear, actionable signal:**

1. **iter9 (`20260608T123349Z`, v68) — 8-bin phase-folded `flux_log` profile as +8 sequence
   channels (23 feat).** RAN SUCCESSFULLY (the bundled `build_dataset` memory optimization fixed
   the earlier v66/v67 OOM: optimized 23-feat local peak RSS **13.54 GB** vs 15-feat baseline
   **14.72 GB** — the optimized pipeline is LIGHTER than the baseline that runs fine on Kaggle).
   But **regressed all 6 val metrics + test → reverted.** Lesson: per-object-CONSTANT channels
   (identical across an object's timesteps) add no signal the encoder lacks and dilute the 15
   informative channels.
2. **iter10 (`20260608T132840Z`, v69) — PMA pooling seeds 2→4.** Regressed 5/6 val metrics →
   reverted. Lesson: extra pooled-head capacity is overfit by the small (28.9k-object) train set.
3. **iter11 (`20260608T140015Z`, v70) — DROPOUT 0.1→0.2 (IN FLIGHT, NOT yet logged).** First
   REGULARIZATION attempt (don't add capacity; combat the strong overfitting: train_loss→0.11
   while val_loss→0.44).

**KEY EMERGENT LESSON: adding capacity/channels HURTS (iter9, iter10 both regressed). The model
is at capacity and overfits hard. Next levers should REGULARIZE or RESHAPE THE LOSS toward minority
classes — NOT add parameters/features.** AUC≈0.99 is saturated; the only headroom is argmax
confusion among minority periodic classes (Macro-F1/BA).

EVOLUTION.md is current through iter10 (`20260608T132840Z`). **iter11 is NOT yet logged (run in
flight) — log it after harvest.**

---

## 3. Tooling (reuse it)

- **`_robust_wait.py <run_dir> --interval 90 --max-min 45`** — NEW this session, the reliable
  waiter. The old `_wait_kernel.py` polled `kaggle kernels status` which **500s intermittently AND
  its "committed output" stayed empty until the very end → it stalled at ~min 18.**
  `_robust_wait.py` instead polls `kaggle kernels output` (the endpoint that WORKS), greps the
  downloaded log for `RESULT_JSON`, writes `result.json`, prints val/test metrics. Exit 0 success
  / 2 failure / 3 timeout. Run with `run_in_background: true`; the completion notification carries
  the metrics. (A long idle CAN kill a background task before a ~30-min run finishes; if so, just
  re-launch `_robust_wait.py` on the run dir — it returns SUCCESS on the first poll if done.)
- **`_extract_result.py <run_dir>`** — parses `RESULT_JSON` out of a downloaded log into
  `result.json` (use if you harvested the log manually).
- **Harvest an in-flight run (e.g. iter11 v70 right now):**
  `python _robust_wait.py runs/20260608T140015Z --interval 90 --max-min 45` in background. If it
  already finished it returns SUCCESS on the first poll. One-shot alt:
  `kaggle kernels output ionnia/starembed-auto-research -p runs/20260608T140015Z/output/` then
  `python _extract_result.py runs/20260608T140015Z`.
- **Push workflow:** `python run_on_kaggle.py --username ionnia --poll 30` in background; wait for
  "successfully pushed" (background `until grep -q "successfully pushed" <taskfile>; do sleep 3;
  done` + `ls -dt runs/2026*/ | head -1` for the run dir); `TaskStop` the push wrapper (it then
  hangs on the flaky status API); launch `_robust_wait.py` on the run dir.
- **Local validation before every push:**
  - contract: build the model at `len(FEATURE_COLS)` features, forward a ragged-padded batch →
    assert logits `[B,7]`, then one `build_optimizer`/`build_criterion`/backward/step.
  - **memory (only if you touch `feature_engineering.py`):** psutil peak-RSS sampler around
    `build_dataset` on the real train split. CAVEAT: this 17 GB machine swap-caps reads at
    ~14.9 GB so it can't PROVE Kaggle fit, but gives relative direction. 15-feat baseline peaks
    **14.72 GB** locally — stay at/below it.

Kaggle: user `ionnia`, kernel slug `starembed-auto-research`, latest version **v70**.
`run_on_kaggle.py` bundles ONLY the notebook + `feature_engineering.py` + `model.py` + `train.py`.
Helper files (`_robust_wait.py`, `_extract_result.py`, `*.promoted_baseline`, `*.iter9_*`) are NOT
uploaded.

---

## 4. Hard constraints learned

- **Capacity is the binding constraint, not just RAM.** Two capacity additions (iter9 features,
  iter10 PMA seeds) both regressed via overfitting. Prefer regularization / loss-reshaping.
- **Kaggle RAM ceiling (~13–16 GB)** still applies to feature-CHANNEL additions, BUT the
  `build_dataset` memory optimization (saved in `feature_engineering.py.iter9_phaseprofile_memopt`)
  frees enough room that 23 feat fit (13.54 GB). If you ever want more feature channels, port that
  optimization (float32-cast the 15 event cols + drop ~18 unused intermediate cols before the
  27M-row sort + drop the redundant second sort) onto the 15-feat baseline first — output-
  preserving, lowers the floor.
- Determinism: no seed anywhere → BA noisy ±0.02 run-to-run; Acc/AUC stable ±0.005. **Always
  compare against the BAND in Section 1, require a clear multi-metric move on BOTH val and test,
  confirm borderline wins with a re-run.**
- `train.py` FROZEN. LR schedules must self-step inside the optimizer (already wired). No epoch
  info is passed to `build_criterion`, so loss schedules needing the epoch (e.g. LDAM-DRW deferred
  reweighting) can't be done directly — use the non-deferred variant.
- `MAX_TRAIN_SECONDS` is 18000 in baseline but never binds (every run early-stops ~30 epochs).

---

## 5. Candidate next hypotheses (model-side, zero preprocessing-RAM cost — pick ONE after harvest)

Given the "don't add capacity, regularize/reshape-loss" signal:
1. **(pending result) If iter11 dropout=0.2 helps:** tune it (0.15 or 0.25) or stack a weight-decay
   bump (`WEIGHT_DECAY 1e-4→3e-4`). **If it regresses:** revert, dropout isn't the lever.
2. **LDAM-style additive margin loss** (Cao 2019), loss-only, zero RAM, does NOT add capacity, and
   DIRECTLY targets minority Macro-F1/BA via a per-class margin `m_j ∝ n_j^{-1/4}` subtracted from
   the true-class logit. A different mechanism than the current prior-shift (logit-adjustment) —
   strongest principled bet for the weak metrics. Implement in `build_criterion` using the passed
   inverse-freq `class_weights` (∝ 1/n_j) to derive margins; normalize so max margin ≈ 0.5; keep
   unweighted CE like LogitAdjustedCE. Test LDAM vs promoted logit-adjusted CE.
3. **Label smoothing** (small, e.g. 0.05) on the CE inside LogitAdjustedCE — cheap regularizer
   that can help calibration/minority F1.
4. **Mild weight-decay increase alone** (`1e-4→3e-4`) if you want the cleanest single regularizer
   isolated from dropout.

AVOID: more features, more PMA seeds, wider/deeper anything (capacity adds regressed twice).

---

## 6. Workflow reminder (per AUTORESEARCH.md §5)

Per experiment: read latest `runs/*/result.json` + tail of `EVOLUTION.md` → ONE hypothesis →
smallest edit to `feature_engineering.py`/`model.py` → validate locally (contract; +memory if FE
touched) → push to Kaggle → wait with `_robust_wait.py` → compare val (and test, not crater)
against the SECTION-1 BAND → append ONE entry to `EVOLUTION.md` → keep/revert. Promote only on a
clear, multi-metric, val+test-consistent improvement (BA alone is noisy; confirm borderline wins
with a re-run). One change per run.

The data-scientist / coder subagent prompts are in `.opencode/agents/` if you want to dispatch
them, but acting directly with full context is fine and faster.

Persistent memory:
`C:\Users\Nostromo\.claude\projects\C--Users-Nostromo-Desktop-auto-research\memory\MEMORY.md`
(`starembed-best-config`, `starembed-run-nondeterminism`, `kaggle-status-api-flaky`,
`starembed-kaggle-ram-ceiling`).

---

## 7. File state at handoff
- `model.py` = promoted baseline **except `DROPOUT=0.2`** (the live iter11 change, v70 in flight).
  To restore exact baseline: `cp model.py.promoted_baseline model.py`.
- `feature_engineering.py` == `feature_engineering.py.promoted_baseline` (15-feat; iter9 reverted).
- `feature_engineering.py.iter9_phaseprofile_memopt` = the 23-feat phase-profile + memory-optimized
  pipeline (reverted; keep for the memory optimization if ever porting feature channels).
- `feature_engineering.py.promoted_baseline` / `model.py.promoted_baseline` = promoted snapshots.
- New tools: `_robust_wait.py`, `_extract_result.py`.
- `EVOLUTION.md` current through iter10 (`20260608T132840Z`). **iter11 (v70) NOT yet logged.**
- Latest Kaggle kernel version: **v70**. In-flight run dir: `runs/20260608T140015Z/`.
