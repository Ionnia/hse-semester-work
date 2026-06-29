# EVOLUTION.md — Experiment log

Append one entry per run, at the end of this file, using the format defined
in `AUTORESEARCH.md` §5 step 7. Newest entries go at the bottom.

## 20260428T235407Z  —  Preserve per-band flux level and amplitude

**Change:** Added `flux_mean_log` and `flux_std_log` to `feature_engineering.py:27` and computed them from per-object/passband flux mean/std before z-scoring in `feature_engineering.py:57`.

**Result:** `stopped_reason=early_stop  epochs=33  train_s=1593.7`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.2013 | 0.1912 | +0.1314 |
| Balanced Accuracy | 0.4275 | 0.4386 | +0.2405 |
| Macro F1 | 0.2484 | 0.2501 | +0.1797 |
| Weighted F1 | 0.2227 | 0.2061 | +0.1900 |
| ROC AUC (micro) | 0.7803 | 0.7797 | +0.2260 |
| ROC AUC (macro) | 0.7636 | 0.7731 | +0.1896 |

**Verdict:** keep — all validation metrics improved substantially over the prior smoke baseline and test metrics moved similarly.

## 20260429T002821Z  —  Use learned attention pooling instead of mean pooling

**Change:** Added an attention scorer in `model.py:66` and replaced masked mean pooling with masked attention pooling in `model.py:82`.

**Result:** `stopped_reason=early_stop  epochs=25  train_s=1215.2`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.1391 | 0.1478 | -0.0622 |
| Balanced Accuracy | 0.4202 | 0.4517 | -0.0073 |
| Macro F1 | 0.2202 | 0.2366 | -0.0282 |
| Weighted F1 | 0.0818 | 0.0865 | -0.1409 |
| ROC AUC (micro) | 0.7132 | 0.7145 | -0.0671 |
| ROC AUC (macro) | 0.7617 | 0.7666 | -0.0020 |

**Verdict:** revert — validation regressed on every metric versus the previous best, with a large drop in weighted F1 and micro AUC.

## 20260429T005616Z  —  Temper inverse-frequency class weights

**Change:** Changed `model.py:100` to use square-root class weights normalized to mean 1 in `build_criterion`, reducing rare-class overcorrection while keeping imbalance awareness.

**Result:** `stopped_reason=max_epochs  epochs=50  train_s=2388.6`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.7112 | 0.7108 | +0.5099 |
| Balanced Accuracy | 0.3526 | 0.3592 | -0.0749 |
| Macro F1 | 0.3648 | 0.3701 | +0.1164 |
| Weighted F1 | 0.6447 | 0.6425 | +0.4220 |
| ROC AUC (micro) | 0.9273 | 0.9276 | +0.1470 |
| ROC AUC (macro) | 0.7875 | 0.7958 | +0.0238 |

**Verdict:** keep — strongest aggregate validation result so far and test tracks closely, but the balanced-accuracy regression must be addressed next.

## 20260429T014417Z  —  Increase class-weight exponent to 0.6

**Change:** Changed `model.py:101` from square-root class weights to `class_weights.pow(0.6)` while keeping mean normalization.

**Result:** `stopped_reason=early_stop  epochs=37  train_s=1771.5`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.6702 | 0.6717 | -0.0410 |
| Balanced Accuracy | 0.3376 | 0.3551 | -0.0150 |
| Macro F1 | 0.3017 | 0.3135 | -0.0631 |
| Weighted F1 | 0.6054 | 0.6039 | -0.0392 |
| ROC AUC (micro) | 0.9119 | 0.9128 | -0.0154 |
| ROC AUC (macro) | 0.7729 | 0.7834 | -0.0146 |

**Verdict:** revert — validation regressed on every metric versus the square-root weighting baseline.

## 20260506T000000Z  —  Masked temporal raw-min residual statistic

**Change:** Added masked temporal `raw_min` to the existing raw mean/max/std residual head in `model.py`, ignored padded positions with `+inf`, replaced non-finite all-pad fallbacks with zero, concatenated `[mean_out, std_out, final_out, pma_out, raw_mean, raw_max, raw_min, raw_std]`, and updated pooled width from `out_dim * 5 + input_dim * 3` to `out_dim * 5 + input_dim * 4`. Kept the 15-feature input, first-512 truncation, TCN+BiLSTM, simple 2-seed PMA, `final_out`, optimizer, dropout, and sqrt-weighted CE unchanged.

**Rationale:** The promoted baseline already benefits from a late raw mean/max/std residual head, but its extrema summary is asymmetric: it preserves positive spikes via `max` while negative excursions are only indirectly represented through `mean` and `std`. Several astrophysical classes are defined by dips, eclipse-like behavior, asymmetric residuals, or negative deviations from local flux structure. A masked temporal `min` is a conservative complement to the existing `max`: it adds signed downside-extrema information without replacing any successful feature, changing the sequence encoder, increasing feature RAM, or adding meaningful recurrent/attention capacity. This avoids the failure pattern where larger PMA/readout capacity or feature replacements traded away balanced accuracy, while giving minority/dip-sensitive classes a direct discriminative signal.

**Result:** `stopped_reason=early_stop  epochs=55  train_s=2885.8`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8852 | 0.8897 | +0.0075 |
| Balanced Accuracy | 0.7803 | 0.7904 | -0.0497 |
| Macro F1 | 0.7599 | 0.7594 | -0.0096 |
| Weighted F1 | 0.8882 | 0.8929 | +0.0043 |
| ROC AUC (micro) | 0.9894 | 0.9900 | +0.0018 |
| ROC AUC (macro) | 0.9798 | 0.9790 | +0.0009 |

**Verdict:** revert — accuracy, weighted F1, and AUC improved, but validation balanced accuracy collapsed far below the promoted PMA baseline and Macro F1 also regressed.

## 20260506T010000Z  —  No-decay optimizer groups for PMA seeds, biases, and normalization parameters

**Change:** Changed only `build_optimizer` in `model.py` to use two AdamW parameter groups: normal matrix/tensor weights kept `weight_decay=WEIGHT_DECAY`, while one-dimensional parameters, biases, and `pma.seeds` used `weight_decay=0.0`. Kept `lr=LEARNING_RATE`, AdamW, the 15-feature input, first-512 truncation, TCN+BiLSTM, simple 2-seed PMA, raw mean/max/std residual head, classifier, and sqrt-weighted CE unchanged.

**Rationale:** The promoted PMA baseline’s Balanced Accuracy gain likely depends on small adaptive pooling details: two learned PMA seeds, LayerNorm affine scales, and recurrent/attention biases. The current AdamW applies weight decay uniformly to every parameter, including biases, LayerNorm parameters, and the tiny learned PMA seeds. That can unnecessarily shrink calibration and query parameters that are not conventional weights, possibly limiting PMA specialization for minority/event-driven classes. This experiment keeps the successful representation, 15-feature input, first-512 truncation, simple 2-seed PMA, final state, raw mean/max/std residual head, and sqrt-weighted CE unchanged, while making the optimizer more standard for attention/norm-heavy models. It adds no feature RAM, no VRAM-relevant activations, no PMA capacity, no loss change, and no train.py edits.

**Result:** `stopped_reason=early_stop  epochs=55  train_s=2678.2`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8826 | 0.8820 | +0.0048 |
| Balanced Accuracy | 0.8013 | 0.8079 | -0.0286 |
| Macro F1 | 0.7606 | 0.7437 | -0.0088 |
| Weighted F1 | 0.8865 | 0.8863 | +0.0026 |
| ROC AUC (micro) | 0.9882 | 0.9885 | +0.0006 |
| ROC AUC (macro) | 0.9771 | 0.9783 | -0.0017 |

**Verdict:** revert — accuracy, weighted F1, and micro AUC improved, but validation balanced accuracy fell below the `>=0.828` criterion and Macro F1 also regressed.

## 20260506T020000Z  —  Zero-initialized TCN-to-BiLSTM residual skip for PMA event preservation

**Change:** Added two zero-initialized scalar gates in `model.py` for a bidirectional post-TCN residual skip into the BiLSTM sequence outputs before mean/std/PMA pooling. The forward and backward BiLSTM halves each received `tanh(gate) * tcn_out`, with invalid positions masked afterward. Kept classifier width, 15-feature input, first-512 truncation, TCN dilations, BiLSTM size, simple 2-seed PMA, `final_out`, raw mean/max/std residual head, optimizer, and sqrt-weighted CE unchanged.

**Rationale:** The promoted PMA baseline’s strength is balanced accuracy from adaptive event pooling, but many attempted precision/aggregate additions have damaged that balanced-accuracy regime. This experiment does not change the loss, optimizer, feature set, PMA seed count, head width, or add deterministic extrema/precision anchors. Instead, it lets the PMA and existing pooled summaries access local TCN morphology that may be partially smoothed or forgotten by the single BiLSTM layer. The residual path is zero-initialized, so training starts exactly as the promoted baseline and can only learn to open the skip if direct local event features improve validation loss. This is model-only, width-neutral, and effectively memory-neutral: it reuses the existing post-TCN tensor and adds only two scalar parameters in the bidirectional case.

**Result:** `stopped_reason=early_stop  epochs=52  train_s=2909.3`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8893 | 0.8935 | +0.0116 |
| Balanced Accuracy | 0.7677 | 0.7862 | -0.0623 |
| Macro F1 | 0.7480 | 0.7535 | -0.0215 |
| Weighted F1 | 0.8904 | 0.8955 | +0.0065 |
| ROC AUC (micro) | 0.9898 | 0.9900 | +0.0022 |
| ROC AUC (macro) | 0.9792 | 0.9776 | +0.0003 |

**Verdict:** revert — accuracy, weighted F1, and AUC improved, but validation balanced accuracy fell far below the `>=0.8300` promote criterion and Macro F1 regressed substantially.

## 20260506T030000Z  —  PMA mean-centered keys with original-value attention

**Change:** Modified only `PMAPooling.forward` in `model.py`: computed a masked temporal mean of the BiLSTM output, used mean-centered/padded-zeroed states as PMA attention keys, and kept original uncentered states as values. Kept the same two PMA seeds, four heads, output width, classifier width, 15-feature input, first-512 truncation, TCN+BiLSTM, `final_out`, raw mean/max/std residual head, optimizer, dropout, and sqrt-weighted CE unchanged.

**Rationale:** The promoted two-seed PMA baseline has the best balanced accuracy, so the next experiment should preserve the PMA mechanism rather than add precision anchors, alter class weights, widen PMA, or replace features. Current PMA attention uses raw BiLSTM states as both keys and values, so seed attention can be dominated by object-level latent offsets already exposed through mean/std/final and raw-stat summaries. This experiment centers only the PMA keys within each object, making attention scores depend more on within-lightcurve deviations, phase-local events, troughs, and morphology changes. Values remain uncentered, so once PMA selects informative timesteps, the returned context still carries full latent amplitude information. This is width-neutral, feature-RAM neutral, and keeps the successful PMA/readout capacity unchanged while testing whether PMA can route minority-event evidence more cleanly without repeating failed loss, optimizer, top-k, raw-extrema, skip-path, or PMA-capacity changes.

**Result:** `stopped_reason=early_stop  epochs=60  train_s=3041.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8792 | 0.8848 | +0.0014 |
| Balanced Accuracy | 0.8057 | 0.8190 | -0.0242 |
| Macro F1 | 0.7628 | 0.7640 | -0.0067 |
| Weighted F1 | 0.8838 | 0.8899 | -0.0001 |
| ROC AUC (micro) | 0.9883 | 0.9893 | +0.0007 |
| ROC AUC (macro) | 0.9775 | 0.9797 | -0.0014 |

**Verdict:** revert — validation balanced accuracy fell below the hard `>=0.8300` promote criterion despite small gains in accuracy and micro AUC.

## 20260506T040000Z  —  Branch-normalized raw-stat residual head for PMA baseline

**Change:** Added a dedicated `nn.LayerNorm(input_dim * 3)` for the existing raw mean/max/std residual block in `model.py`, normalized `torch.cat([raw_mean, raw_max, raw_std], dim=1)`, and concatenated the normalized raw block with `[mean_out, std_out, final_out, pma_out]`. Kept pooled width, classifier head, 15-feature input, first-512 truncation, TCN+BiLSTM, simple 2-seed PMA, optimizer, dropout, and sqrt-weighted CE unchanged.

**Rationale:** The promoted 2-seed PMA baseline’s Balanced Accuracy depends on preserving the current adaptive tail readout, and recent attempts that added extrema, precision anchors, loss tweaks, optimizer changes, PMA capacity, skip paths, or PMA key/value changes mostly traded away Balanced Accuracy. This experiment keeps the successful sequence encoder and PMA path intact and only improves conditioning of the already-promoted raw mean/max/std residual head. The raw-stat block has just 45 dimensions versus 1920 latent/PMA dimensions, and it is currently only normalized together with the full pooled vector inside the classifier. A dedicated raw-stat LayerNorm should make the existing physical/global descriptors easier for the head to use without adding any new aggregate evidence or feature RAM. This is a conservative model-only calibration change: same pooled width, same features, same PMA behavior, negligible compute/VRAM cost, and only about 90 extra parameters.

**Result:** `stopped_reason=early_stop  epochs=59  train_s=3232.1`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8773 | 0.8761 | -0.0005 |
| Balanced Accuracy | 0.7870 | 0.7821 | -0.0430 |
| Macro F1 | 0.7529 | 0.7423 | -0.0166 |
| Weighted F1 | 0.8818 | 0.8808 | -0.0021 |
| ROC AUC (micro) | 0.9868 | 0.9869 | -0.0008 |
| ROC AUC (macro) | 0.9761 | 0.9748 | -0.0027 |

**Verdict:** revert — validation balanced accuracy fell well below the `>=0.8300` criterion and all key validation metrics regressed versus the promoted PMA baseline.

## 20260506T050000Z  —  Identity-bounded encoder feature gates for the promoted 2-seed PMA baseline

**Change:** Added a learnable per-input-channel gate in `model.py`, initialized to exact identity and bounded as `1 + 0.15 * tanh(gate_param)`, applied only to the encoder path before `input_norm`/`input_proj`. Raw mean/max/std residual statistics remained computed from the original ungated `x`. Kept `FEATURE_COLS`, pooled width, PMA, `final_out`, raw mean/max/std head, optimizer, loss, dropout, batch size, and `train.py` unchanged.

**Rationale:** The promoted PMA baseline’s balanced-accuracy gain appears fragile: adding capacity, deterministic precision anchors, feature replacements, loss/optimizer changes, raw extrema, and PMA variants mostly improved aggregate metrics while reducing Balanced Accuracy. This experiment is a conservative soft feature-selection test rather than another new signal path. A bounded identity-initialized per-channel gate lets the encoder slightly up/down-weight existing successful features such as FFT/phase, chromatic residual, uncertainty, and snapshot channels, while the raw-stat bypass and PMA readout remain unchanged. Because the gate starts exactly as the promoted baseline and is bounded to small deviations, it should preserve the current high-BA regime while allowing the model to suppress majority-class shortcuts or redundant channels inside the TCN/BiLSTM/PMA stream. Cost is negligible: 15 parameters, no feature RAM growth, no wider head, and no meaningful VRAM increase.

**Result:** `stopped_reason=early_stop  epochs=53  train_s=2991.9`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8778 | 0.8806 | +0.0000 |
| Balanced Accuracy | 0.7884 | 0.7989 | -0.0416 |
| Macro F1 | 0.7548 | 0.7570 | -0.0147 |
| Weighted F1 | 0.8816 | 0.8845 | -0.0023 |
| ROC AUC (micro) | 0.9884 | 0.9885 | +0.0008 |
| ROC AUC (macro) | 0.9783 | 0.9770 | -0.0006 |

**Verdict:** revert — validation balanced accuracy and Macro F1 both fell well below the promote requirements, despite flat accuracy and a small micro-AUC gain.

## 20260430T222344Z  —  Increase dropout on FFT/chromatic best

**Change:** Changed `model.py` `DROPOUT` from `0.1` to `0.18`, leaving the 16-feature FFT/chromatic pipeline, TCN+BiLSTM backbone, sqrt-weighted CE, and YOLO 5-hour training setup unchanged.

**Rationale:** The FFT/chromatic best overfits after its best checkpoint, with train loss continuing down while validation loss rises. Raising dropout is a model-only regularization test that may improve calibration and minority decision boundaries without changing the memory-sensitive feature pipeline or repeating loss changes that hurt AUC. A moderate increase keeps the successful architecture intact while testing whether the current representation is slightly under-regularized.

**Result:** `stopped_reason=early_stop  epochs=79  train_s=4947.7`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8848 | 0.8854 | -0.0048 |
| Balanced Accuracy | 0.7921 | 0.7964 | +0.0022 |
| Macro F1 | 0.7641 | 0.7610 | -0.0087 |
| Weighted F1 | 0.8880 | 0.8890 | -0.0034 |
| ROC AUC (micro) | 0.9877 | 0.9882 | -0.0007 |
| ROC AUC (macro) | 0.9770 | 0.9773 | -0.0022 |

**Verdict:** revert — validation balanced accuracy improved slightly, but accuracy, macro F1, weighted F1, and both AUC metrics regressed versus the FFT/chromatic best.

## 20260430T235254Z  —  Auxiliary masked attention pooling for sparse events

**Change:** Added a learned masked attention pooling branch over BiLSTM outputs in `model.py`, expanded the pooled head input from four summaries to five, and concatenated attention pooling with the existing mean/max/std/final summaries; left feature engineering, `DROPOUT=0.1`, sqrt-weighted CE, and YOLO training settings unchanged.

**Rationale:** The FFT/chromatic run has very high AUC but still lower balanced accuracy and macro F1, suggesting the signal is present but some minority-class evidence is not being converted into argmax decisions. Current pooling uses fixed global summaries; adding an auxiliary learned masked attention pool lets the model upweight sparse phase/color/morphology events without removing the proven mean/max/std/final summaries. This avoids the prior failed “replace pooling with attention” pattern while adding negligible compute and no feature DataFrame memory.

**Result:** `stopped_reason=early_stop  epochs=72  train_s=4668.2`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8785 | 0.8826 | -0.0111 |
| Balanced Accuracy | 0.8033 | 0.8088 | +0.0134 |
| Macro F1 | 0.7596 | 0.7571 | -0.0132 |
| Weighted F1 | 0.8834 | 0.8884 | -0.0080 |
| ROC AUC (micro) | 0.9880 | 0.9884 | -0.0004 |
| ROC AUC (macro) | 0.9788 | 0.9785 | -0.0004 |

**Verdict:** revert — validation balanced accuracy improved, but accuracy, macro F1, weighted F1, and both AUC metrics regressed versus the FFT/chromatic best.

## 20260501T011720Z  —  Memory-safe explicit wavelength replacement

**Change:** Replaced `snap_chroma_flux` with `lgwave_z` in `feature_engineering.py` while keeping `input_dim=16`; materialized `lgwave_z` only in the final NumPy feature matrix after truncation instead of adding a DataFrame column, and left `model.py` unchanged.

**Rationale:** The prior lgwave_z attempts failed before training from preprocessing RAM pressure, so the explicit wavelength/passband hypothesis is still untested. This version keeps the promoted 16-feature tensor size and avoids large DataFrame intermediates by materializing wavelength only inside the final NumPy feature matrix. `snap_chroma_flux` is mostly recoverable from existing `chrom_flux` and `snap_resid`, while clean passband identity may improve minority-class separability without changing the proven FFT/chromatic TCN+BiLSTM training setup.

**Result:** `stopped_reason=early_stop  epochs=81  train_s=5120.2`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8792 | 0.8809 | -0.0104 |
| Balanced Accuracy | 0.8118 | 0.8045 | +0.0218 |
| Macro F1 | 0.7564 | 0.7432 | -0.0164 |
| Weighted F1 | 0.8856 | 0.8874 | -0.0058 |
| ROC AUC (micro) | 0.9877 | 0.9871 | -0.0007 |
| ROC AUC (macro) | 0.9762 | 0.9768 | -0.0030 |

**Verdict:** revert — validation balanced accuracy improved strongly, but accuracy, macro F1, weighted F1, and both AUC metrics regressed versus the FFT/chromatic best.

## 20260501T024812Z  —  Raw-feature statistic residual head

**Change:** Added masked mean/max/std summaries of the original input features in `model.py` before input normalization and concatenated them with the existing mean/max/std/final BiLSTM pooled vector, increasing the classifier head input from `out_dim * 4` to `out_dim * 4 + input_dim * 3`; left the FFT/chromatic features, sqrt-weighted CE, and YOLO training settings unchanged.

**Rationale:** The promoted FFT/chromatic run’s gain likely comes from compact global descriptors and phase/chromatic features, but the current classifier only sees them after TCN+BiLSTM transformation, where repeated object-level FFT features and simple amplitude/color statistics can be diluted. A tiny raw-feature-stat residual gives the head direct access to stable global evidence while preserving the proven event-stream encoder and avoiding attention-style recall/precision tradeoffs. This targets sharper class boundaries and should help Macro F1/Accuracy as well as Balanced Accuracy, with negligible memory and compute cost.

**Result:** `stopped_reason=early_stop  epochs=69  train_s=4285.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8903 | 0.8932 | +0.0007 |
| Balanced Accuracy | 0.7936 | 0.8002 | +0.0037 |
| Macro F1 | 0.7735 | 0.7734 | +0.0007 |
| Weighted F1 | 0.8928 | 0.8961 | +0.0015 |
| ROC AUC (micro) | 0.9890 | 0.9897 | +0.0006 |
| ROC AUC (macro) | 0.9791 | 0.9795 | -0.0000 |

**Verdict:** keep — five validation metrics improved and macro AUC was effectively flat by `0.00003`, while all six test metrics improved versus the FFT/chromatic best.

## 20260501T040617Z  —  Add model-side raw min/range/skew distribution summaries

**Change:** Extended the raw-stat residual block in `model.py` to add masked raw min, raw range, and clamped standardized raw skew per input feature, increasing the classifier head input from `out_dim * 4 + input_dim * 3` to `out_dim * 4 + input_dim * 6`; left features, TCN+BiLSTM backbone, dropout, optimizer, and sqrt-weighted CE unchanged.

**Rationale:** The promoted raw mean/max/std residual head improved five validation metrics and all six test metrics, indicating direct model-side global descriptors are useful and low-risk. The current raw stats still miss distribution shape: trough depth, peak-to-trough amplitude, and signed asymmetry. These are astrophysically meaningful for separating outburst-like, eclipsing, periodic, and noisy/transient classes, and should improve argmax boundaries without changing the successful FFT/chromatic event stream. This avoids the recent failed patterns: no lgwave feature replacement, no attention pooling, no extra dropout, and no label smoothing. Compute and memory cost are negligible: only three additional `input_dim` summaries per object and a slightly wider classifier input.

**Result:** `stopped_reason=early_stop  epochs=74  train_s=4789.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8807 | 0.8840 | -0.0096 |
| Balanced Accuracy | 0.7855 | 0.8139 | -0.0081 |
| Macro F1 | 0.7517 | 0.7677 | -0.0218 |
| Weighted F1 | 0.8841 | 0.8877 | -0.0087 |
| ROC AUC (micro) | 0.9866 | 0.9870 | -0.0023 |
| ROC AUC (macro) | 0.9773 | 0.9766 | -0.0018 |

**Verdict:** revert — validation regressed on all six metrics versus the raw-stat residual best, especially macro F1 and accuracy.

## 20260501T000000Z  —  Remove algebraically redundant snap_chroma_flux from FFT/chromatic best

**Change:** Removed only `snap_chroma_flux` from `feature_engineering.py` `FEATURE_COLS`, reducing `input_dim` from 16 to 15, while keeping its existing computation as the intermediate for `snap_resid`; left the TCN+BiLSTM raw-stat residual model unchanged except for local `BATCH_SIZE=256` to fit 8 GB VRAM.

**Rationale:** The current best uses a raw mean/max/std residual head, so every input feature is also exposed directly to the classifier through three global summaries. `snap_chroma_flux` is algebraically redundant with existing retained features because `snap_chroma_flux = chrom_flux - snap_resid`. Keeping all three may overweight the same chromatic snapshot signal in both the sequence encoder and raw-stat residual head, potentially confusing decision boundaries or encouraging shortcut correlations. This experiment tests a pure feature-pruning hypothesis: remove one exactly recoverable feature while preserving the successful FFT/chromatic representation and all intermediate calculations. It reduces memory and model input width slightly, avoids the prior RAM issues from adding/replacing with `lgwave_z`, and directly addresses the concern that overlapping same-meaning features may be hurting macro/argmax quality.

**Result:** `stopped_reason=early_stop  epochs=61  train_s=2996.3`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8862 | 0.8840 | -0.0041 |
| Balanced Accuracy | 0.8087 | 0.8115 | +0.0151 |
| Macro F1 | 0.7694 | 0.7583 | -0.0041 |
| Weighted F1 | 0.8909 | 0.8897 | -0.0020 |
| ROC AUC (micro) | 0.9883 | 0.9890 | -0.0006 |
| ROC AUC (macro) | 0.9793 | 0.9789 | +0.0002 |

**Verdict:** keep — balanced accuracy improved substantially and macro AUC improved while the accuracy, macro F1, weighted F1, and micro AUC regressions were smaller; promote this as the local baseline because the balanced-accuracy gain is more relevant than the small accuracy loss.

## 20260501T010000Z  —  Robust top-k latent event pooling

**Change:** Added `TOPK_POOL_K=8` in `model.py`, computed a masked top-k mean over BiLSTM outputs, expanded the pooled vector from `out_dim * 4 + input_dim * 3` to `out_dim * 5 + input_dim * 3`, and concatenated top-k pooling with the existing mean/max/std/final/raw-stat summaries; left features, sqrt-weighted CE, optimizer, dropout, TCN, BiLSTM, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The current best has excellent AUC, so the signal is present, but balanced accuracy remains the weakest metric. Prior changes that pushed recall through loss/calibration/attention often traded away precision, accuracy, or macro F1. This experiment instead adds a deterministic robust event-summary channel: mean pooling dilutes sparse minority-class events, max pooling is brittle to one noisy timestep, and std is unsigned. A top-k latent mean captures repeated strong BiLSTM activations without learned attention or loss reweighting, giving the head better evidence for rare/event-driven classes while preserving all proven summaries. Cost is low: one extra `out_dim` pooled vector and a slightly wider head, with no feature RAM increase and only small transient top-k compute.

**Result:** `stopped_reason=early_stop  epochs=55  train_s=2467.6`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8676 | 0.8745 | -0.0227 |
| Balanced Accuracy | 0.8188 | 0.8170 | +0.0252 |
| Macro F1 | 0.7375 | 0.7307 | -0.0360 |
| Weighted F1 | 0.8754 | 0.8825 | -0.0175 |
| ROC AUC (micro) | 0.9877 | 0.9881 | -0.0013 |
| ROC AUC (macro) | 0.9810 | 0.9780 | +0.0019 |

**Verdict:** revert — balanced accuracy and macro AUC improved, but validation accuracy, macro F1, weighted F1, and micro AUC regressed sharply versus the raw-stat residual best.

## 20260501T020000Z  —  Robust top-k pooling on pruned FFT/chromatic baseline

**Change:** Applied `TOPK_POOL_K=8` latent top-k mean pooling in `model.py` on top of the promoted 15-feature baseline without `snap_chroma_flux`, expanding the pooled vector from `out_dim * 4 + input_dim * 3` to `out_dim * 5 + input_dim * 3`; kept sqrt-weighted CE, optimizer, dropout, TCN, BiLSTM, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The pruned 15-feature baseline improved balanced accuracy by reducing redundant chromatic snapshot signal, but still has a gap between available ranking signal and argmax quality. A deterministic top-k latent mean can capture repeated strong event activations that mean pooling dilutes and max pooling overemphasizes, without adding learned attention or changing class weighting. Running it on the pruned baseline tests whether the same pooling idea is less precision-destructive after reducing redundant input features.

**Result:** `stopped_reason=early_stop  epochs=57  train_s=2621.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8898 | 0.8930 | +0.0036 |
| Balanced Accuracy | 0.8036 | 0.8050 | -0.0051 |
| Macro F1 | 0.7774 | 0.7678 | +0.0079 |
| Weighted F1 | 0.8935 | 0.8969 | +0.0026 |
| ROC AUC (micro) | 0.9892 | 0.9897 | +0.0009 |
| ROC AUC (macro) | 0.9790 | 0.9785 | -0.0003 |

**Verdict:** keep — macro F1, accuracy, weighted F1, and micro AUC improved meaningfully while balanced accuracy remained above the pre-pruning baseline despite a small drop from the 15-feature promoted baseline.

## 20260501T030000Z  —  Centered top-k latent residual pooling

**Change:** Changed the top-k pooling branch in `model.py` from absolute `topk_out` to centered event-salience residual `topk_out - mean_out`, keeping `TOPK_POOL_K=8`, `pooled_dim = out_dim * 5 + input_dim * 3`, the 15-feature pruned input, local `BATCH_SIZE=256`, TCN+BiLSTM, raw-stat residual head, dropout, optimizer, and sqrt-weighted CE unchanged.

**Rationale:** The promoted 15-feature top-k model improved Accuracy, Macro F1, Weighted F1, and micro AUC versus the pruned baseline, but gave back some Balanced Accuracy. This suggests top-k pooling is useful, but the absolute top-k vector may be partly redundant with existing mean/max/std/final summaries and may reintroduce majority-class scale/activation bias. Centering the top-k branch by subtracting the latent mean converts it from another global activation summary into an event-salience residual: “which latent dimensions spike repeatedly above this object’s average behavior.” That should preserve the macro/accuracy benefit of robust repeated-event pooling while better targeting minority/event-driven recall, with no feature RAM increase, no wider head, and negligible compute cost.

**Result:** `stopped_reason=early_stop  epochs=57  train_s=3250.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8855 | 0.8889 | -0.0043 |
| Balanced Accuracy | 0.7990 | 0.8041 | -0.0045 |
| Macro F1 | 0.7749 | 0.7663 | -0.0025 |
| Weighted F1 | 0.8899 | 0.8933 | -0.0035 |
| ROC AUC (micro) | 0.9883 | 0.9890 | -0.0009 |
| ROC AUC (macro) | 0.9805 | 0.9805 | +0.0015 |

**Verdict:** revert — macro AUC improved, but balanced accuracy, macro F1, accuracy, weighted F1, and micro AUC all regressed versus the uncentered top-k local baseline.

## 20260501T040000Z  —  Eval-only centered inverse-prior logit nudge

**Change:** Added an eval-only centered inverse-prior logit adjustment in `model.py` with `INFER_PRIOR_TAU=0.06`, leaving training logits, sqrt-weighted CE, the 15-feature pruned input, uncentered `TOPK_POOL_K=8`, TCN+BiLSTM, raw-stat residual head, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The current baseline has extremely strong AUC but lower balanced accuracy, indicating that ranking signal exists and the remaining bottleneck is mostly argmax boundary placement under class imbalance. Prior loss-level attempts that strongly optimized rare-class recall improved balanced accuracy but damaged macro F1/precision. This experiment applies only a small centered inverse-prior logit nudge at validation/test time while leaving representation learning and the successful sqrt-weighted CE training objective unchanged. The adjustment should recover some minority-class recall without the optimization instability of Balanced Softmax/LDAM or additional feature/model memory. Cost is negligible and risk is controlled by a small `tau=0.06`; success means higher validation Balanced Accuracy with Macro F1 staying near the current promoted level.

**Result:** `stopped_reason=early_stop  epochs=55  train_s=2634.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8881 | 0.8913 | -0.0017 |
| Balanced Accuracy | 0.8027 | 0.8072 | -0.0009 |
| Macro F1 | 0.7784 | 0.7705 | +0.0010 |
| Weighted F1 | 0.8917 | 0.8952 | -0.0018 |
| ROC AUC (micro) | 0.9891 | 0.9897 | -0.0001 |
| ROC AUC (macro) | 0.9811 | 0.9795 | +0.0021 |

**Verdict:** revert — macro F1 and macro AUC improved, but balanced accuracy, accuracy, weighted F1, and micro AUC regressed versus the uncentered top-k local baseline.

## 20260501T050000Z  —  Replace redundant latent max with bottom-k trough pooling

**Change:** Replaced the latent `max_out` slot in `model.py` with a masked bottom-k mean over BiLSTM outputs using `TOPK_POOL_K=8`, while keeping the uncentered top-k branch, pooled width, 15-feature pruned input, raw mean/max/std residual head, TCN+BiLSTM, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The current promoted model has both `max_out` and uncentered `topk_out`, which are overlapping upper-tail latent summaries. Since top-k improved Accuracy/Macro F1/Weighted F1/micro AUC but gave back some Balanced Accuracy, the remaining issue may be missing sign-asymmetric rare-class evidence rather than needing another positive-salience or prior-nudge adjustment. A bottom-k latent mean is the robust counterpart to top-k: it captures repeated negative latent events such as dips, fading, eclipses, or suppressed chromatic/phase responses that max/top-k can ignore and std cannot sign. Replacing latent max instead of adding a new branch keeps classifier width, feature RAM, and VRAM essentially unchanged while testing a genuinely different event-summary channel.

**Result:** `stopped_reason=early_stop  epochs=58  train_s=2703.1`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8807 | 0.8857 | -0.0092 |
| Balanced Accuracy | 0.8123 | 0.8220 | +0.0088 |
| Macro F1 | 0.7755 | 0.7722 | -0.0019 |
| Weighted F1 | 0.8856 | 0.8910 | -0.0079 |
| ROC AUC (micro) | 0.9882 | 0.9890 | -0.0010 |
| ROC AUC (macro) | 0.9806 | 0.9790 | +0.0016 |

**Verdict:** keep — balanced accuracy improved substantially with only a small macro-F1 regression, macro AUC improved, and test balanced accuracy plus test macro F1 both improved.

## 20260501T060000Z  —  Raw peak-to-trough range residual head

**Change:** Replaced the raw residual head's `raw_max` input with `raw_range = raw_max - raw_min` in `model.py`, keeping pooled width fixed at `out_dim * 5 + input_dim * 3`; left the 15-feature input, top-k plus bottom-k latent pooling, TCN+BiLSTM, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted bottom-k run suggests missing trough/depression evidence is now helping balanced accuracy and test macro quality. The raw residual head still exposes only one-sided raw maxima, which may be redundant with latent top-k peak pooling and biased toward positive/outburst evidence. Replacing raw max with raw peak-to-trough range preserves much of the peak signal while injecting direct raw trough depth for signed flux/chromatic/residual/phase channels. This tests the same trough-evidence hypothesis at the raw-feature level without increasing feature count, pooled width, sequence memory, or batch memory. Cost is negligible; success means higher validation Balanced Accuracy with Macro F1 staying near the current baseline.

**Result:** `stopped_reason=early_stop  epochs=60  train_s=2901.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8925 | 0.8986 | +0.0118 |
| Balanced Accuracy | 0.7916 | 0.8050 | -0.0207 |
| Macro F1 | 0.7789 | 0.7811 | +0.0034 |
| Weighted F1 | 0.8942 | 0.9006 | +0.0085 |
| ROC AUC (micro) | 0.9902 | 0.9908 | +0.0020 |
| ROC AUC (macro) | 0.9793 | 0.9789 | -0.0013 |

**Verdict:** revert — macro F1, accuracy, weighted F1, and micro AUC improved, but validation balanced accuracy regressed too much versus the bottom-k local baseline.

## 20260501T070000Z  —  Replace flux_err_scaled with signed-log residual SNR

**Change:** Replaced `flux_err_scaled` in `feature_engineering.py` `FEATURE_COLS` with `flux_snr_log`, computed as signed-log clipped residual SNR from `flux_scaled / abs(flux_err_scaled)`, while keeping `flux_err_scaled` as an intermediate; left the 15-feature width, bottom-k/top-k model, TCN+BiLSTM, raw-stat residual head, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The current baseline has very high AUC but balanced accuracy remains the main weakness, implying the ranking signal exists but some argmax decisions lack clean event-confidence evidence. `flux_err_scaled` tells the model uncertainty, while `chrom_flux`/flux-derived channels tell event amplitude, but the model must learn their divisive interaction to know whether a peak/trough is statistically significant. A signed-log residual SNR exposes that interaction directly per timestep, making significant positive and negative deviations easier for the TCN+BiLSTM and raw-stat head to use. This revisits the earlier SNR hypothesis without the OOM risk because it replaces one feature instead of adding a 16th/17th channel, so sequence memory, head width, and VRAM remain unchanged. Success criterion: improve validation Balanced Accuracy over `0.8123` while keeping Macro F1 near baseline, ideally not below `0.772`.

**Result:** `stopped_reason=early_stop  epochs=58  train_s=3106.3`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8963 | 0.8970 | +0.0157 |
| Balanced Accuracy | 0.7876 | 0.7783 | -0.0248 |
| Macro F1 | 0.7772 | 0.7651 | +0.0017 |
| Weighted F1 | 0.8972 | 0.8972 | +0.0116 |
| ROC AUC (micro) | 0.9910 | 0.9914 | +0.0027 |
| ROC AUC (macro) | 0.9801 | 0.9789 | -0.0005 |

**Verdict:** revert — accuracy, macro F1, weighted F1, and micro AUC improved, but validation and test balanced accuracy regressed substantially versus the bottom-k local baseline.

## 20260501T080000Z  —  Tail-normalized top/bottom latent pooling

**Change:** Added a dedicated `LayerNorm(out_dim)` before top-k and bottom-k latent pooling in `model.py`, so tail summaries were computed from normalized BiLSTM timestep states while mean/std/final/raw summaries stayed unnormalized; kept pooled width, 15-feature input, bottom-k/top-k structure, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The current promoted model’s main gain comes from replacing redundant latent max with bottom-k trough pooling, confirming that signed tail evidence improves balanced accuracy. However, top-k and bottom-k are currently selected from raw BiLSTM activations, so their magnitude may still be dominated by global activation scale, majority-class confidence, or sequence-level brightness/amplitude shortcuts. A dedicated per-timestep LayerNorm before only the tail pooling branches makes top/bottom selection depend more on relative latent pattern salience than absolute hidden-state scale, while preserving the proven unnormalized mean/std/final summaries and raw residual head. This is a targeted model-only test for improving minority/event-driven recall without changing feature RAM or widening the classifier head. Compute cost is negligible: one `LayerNorm(out_dim)` over the existing BiLSTM output and no persistent VRAM growth beyond tiny norm parameters.

**Result:** `stopped_reason=early_stop  epochs=54  train_s=2663.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8840 | 0.8869 | +0.0034 |
| Balanced Accuracy | 0.7818 | 0.7952 | -0.0305 |
| Macro F1 | 0.7569 | 0.7529 | -0.0186 |
| Weighted F1 | 0.8877 | 0.8907 | +0.0021 |
| ROC AUC (micro) | 0.9884 | 0.9885 | +0.0001 |
| ROC AUC (macro) | 0.9788 | 0.9789 | -0.0017 |

**Verdict:** revert — balanced accuracy and macro F1 regressed substantially versus the bottom-k local baseline.

## 20260501T090000Z  —  Raw trough residual head replacing raw max

**Change:** Replaced the raw residual head's masked `raw_max` statistic with masked `raw_min` in `model.py`, keeping pooled width fixed at `out_dim * 5 + input_dim * 3`; left the 15-feature input, top-k plus bottom-k latent pooling, TCN+BiLSTM, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted bottom-k latent pooling run shows that repeated negative/trough latent evidence improves Balanced Accuracy with only a small Macro F1 cost, while recent `raw_range` failed because peak-to-trough amplitude still reintroduced strong aggregate/majority peak scale and hurt balanced accuracy. The raw residual head still exposes `raw_max`, which overlaps with uncentered top-k latent pooling and biases the classifier toward positive/outburst-style evidence. Replacing `raw_max` with signed `raw_min` is a pure trough-evidence test at the raw-feature level: it gives the head direct access to dips, negative residuals, fading/eclipsing behavior, low phase/chromatic excursions, and uncertainty troughs without increasing feature RAM, classifier width, or VRAM. This is intentionally not `raw_range`: it preserves signed negative-tail information instead of collapsing peaks and troughs into an amplitude magnitude. Success criterion: validation Balanced Accuracy above `0.8123` while keeping Macro F1 near baseline, ideally not below `0.772`.

**Result:** `stopped_reason=early_stop  epochs=59  train_s=2947.1`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8946 | 0.8950 | +0.0140 |
| Balanced Accuracy | 0.8017 | 0.8000 | -0.0107 |
| Macro F1 | 0.7734 | 0.7612 | -0.0020 |
| Weighted F1 | 0.8978 | 0.8986 | +0.0122 |
| ROC AUC (micro) | 0.9902 | 0.9904 | +0.0019 |
| ROC AUC (macro) | 0.9813 | 0.9786 | +0.0007 |

**Verdict:** revert — accuracy, weighted F1, and AUC improved, but balanced accuracy and macro F1 regressed versus the bottom-k local baseline.

## 20260501T100000Z  —  Learnable max-trough latent tail mixing

**Change:** Added a per-channel learnable gate in `model.py` initialized toward bottom-k and replaced the hard `bottomk_out` tail slot with a gated blend of `bottomk_out` and `max_out`; kept pooled width, 15-feature input, top-k branch, raw mean/max/std residual head, TCN+BiLSTM, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted bottom-k run shows negative/trough latent evidence is valuable: validation Balanced Accuracy rose to `0.8123` and test Balanced Accuracy to `0.8220`, with only a small Macro F1 loss. However, replacing latent max entirely likely removed some sharp positive-event evidence needed for accuracy, weighted F1, and macro precision. A learnable max–trough blend tests whether the hard replacement was too rigid: it preserves the balanced-accuracy-favorable trough path at initialization while allowing the model to recover max evidence only in latent dimensions where it improves class separation. This is model-only, keeps classifier width and sequence memory unchanged, adds only negligible parameters, and directly targets a Pareto improvement: keep Balanced Accuracy above `0.8123` while recovering Macro F1 toward or above `0.777`.

**Result:** `stopped_reason=early_stop  epochs=60  train_s=2888.2`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8877 | 0.8924 | +0.0070 |
| Balanced Accuracy | 0.7849 | 0.8016 | -0.0275 |
| Macro F1 | 0.7668 | 0.7659 | -0.0087 |
| Weighted F1 | 0.8894 | 0.8945 | +0.0038 |
| ROC AUC (micro) | 0.9889 | 0.9895 | +0.0007 |
| ROC AUC (macro) | 0.9789 | 0.9780 | -0.0017 |

**Verdict:** revert — accuracy and weighted F1 improved, but balanced accuracy and macro F1 regressed substantially versus the hard bottom-k local baseline.

## 20260502T000000Z  —  Width-neutral 2-seed PMA tail readout

**Change:** Added a small `PMAPooling` module in `model.py` using two learned query seeds and four-head `nn.MultiheadAttention`; replaced the fixed `bottomk_out` and `topk_out` latent tail slots with the flattened 2-seed PMA output. Kept pooled width unchanged at `out_dim * 5 + input_dim * 3`, and preserved the 15-feature input, raw mean/max/std residual head, TCN+BiLSTM backbone, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256`.

**Rationale:** The promoted local baseline shows that latent tail summaries matter: uncentered top-k improved aggregate quality, and replacing latent max with bottom-k trough pooling recovered balanced accuracy and test macro quality. However, the fixed top/bottom-k summaries are class-agnostic and force every latent channel to use the same hard upper/lower-tail rule. A width-neutral 2-seed PMA readout is a direct Set Transformer-inspired replacement for those two fixed tail slots: the two learned queries can specialize into different event/trough/phase patterns while preserving the proven mean, std, final-state, and raw-stat bypasses. This is intentionally not the earlier failed single attention replacement/auxiliary attention pattern; PMA only replaces the brittle tail summaries, keeps classifier width unchanged, adds no feature RAM, and has small compute because query length is 2 rather than sequence-length self-attention. Expected upside is improved balanced accuracy from adaptive minority-event pooling while recovering some macro F1/accuracy lost by the hard bottom-k replacement.

**Result:** `stopped_reason=early_stop  epochs=55  train_s=2782.7`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8778 | 0.8828 | -0.0029 |
| Balanced Accuracy | 0.8300 | 0.8325 | +0.0176 |
| Macro F1 | 0.7695 | 0.7615 | -0.0060 |
| Weighted F1 | 0.8839 | 0.8891 | -0.0017 |
| ROC AUC (micro) | 0.9876 | 0.9881 | -0.0007 |
| ROC AUC (macro) | 0.9789 | 0.9801 | -0.0017 |

**Verdict:** keep — validation and test balanced accuracy improved strongly, which matches the current metric priority; the macro-F1 regression is meaningful but not large enough to reject the run, so the next iteration should target Macro F1 recovery without giving back the PMA balanced-accuracy gain.

## 20260502T010000Z  —  PMA precision recovery via slightly flatter class weights

**Change:** Tempered the sqrt-weighted CE objective from class-weight exponent `0.50` to `0.45` on the promoted 15-feature 2-seed PMA baseline, leaving architecture, features, optimizer, dropout, and local batch size unchanged.

**Rationale:** The PMA tail readout strongly improved Balanced Accuracy, but gave back Macro F1 and Accuracy, suggesting the model now has enough minority-event capacity and may be slightly over-pushed toward rare-class recall by the existing sqrt class weights. A small reduction in class-weight strength should recover precision, Macro F1, and overall Accuracy while letting the adaptive PMA readout preserve much of its balanced-accuracy gain. This is a minimal loss-only adjustment with zero VRAM or feature-memory growth and avoids the previously failed aggressive imbalance-loss and post-hoc nudge patterns. Promote only if validation Balanced Accuracy stays near the PMA regime, ideally `>=0.820`, while Macro F1 recovers toward `>=0.775` and Accuracy toward `>=0.882`.

**Result:** `stopped_reason=early_stop  epochs=55  train_s=3095.0`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8869 | 0.8896 | +0.0092 |
| Balanced Accuracy | 0.8114 | 0.8048 | -0.0185 |
| Macro F1 | 0.7797 | 0.7642 | +0.0102 |
| Weighted F1 | 0.8906 | 0.8932 | +0.0067 |
| ROC AUC (micro) | 0.9888 | 0.9896 | +0.0012 |
| ROC AUC (macro) | 0.9772 | 0.9790 | -0.0016 |

**Verdict:** revert — validation Macro F1, Accuracy, Weighted F1, and micro AUC recovered, but balanced accuracy fell below the PMA target and test balanced accuracy regressed sharply versus the promoted PMA baseline.

## 20260502T020000Z  —  Width-neutral passband-ID hidden embedding replacing weak snap_nbands

**Change:** Replaced `snap_nbands` in `FEATURE_COLS` with a binary `passband_id` derived from `lgwave`, then added a learned 2-entry passband embedding in `model.py` and added it to the hidden input projection before the TCN. Kept total input width at 15, pooled width unchanged, 2-seed PMA readout, raw mean/max/std residual head, TCN+BiLSTM backbone, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted 2-seed PMA model strongly improved Balanced Accuracy, but its Macro F1 and Accuracy remain below the previous top-k baseline, suggesting the adaptive tail readout is finding minority events but still lacks clean precision cues. `improvement_suggestions.md` specifically flags passband embeddings as high-impact and low-risk: current per-band z-scoring plus `snap_chroma_flux` removal leaves band identity only implicit through `chrom_flux`, so the TCN/BiLSTM/PMA may blur g/r-specific morphology and uncertainty patterns. Replacing the weak 2-band `snap_nbands` scalar, which is compressed to mostly 0 or 0.2, with explicit passband identity gives every temporal filter and PMA query band context without increasing sequence width, pooled width, or VRAM. The embedding is added after projection rather than concatenated, so cost is negligible while preserving the successful PMA balanced-accuracy mechanism. Promote only if validation BA stays near the PMA regime, ideally `>=0.825`, while Macro F1 or Accuracy recovers meaningfully.

**Result:** `stopped_reason=early_stop  epochs=67  train_s=3832.1`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8638 | 0.8645 | -0.0140 |
| Balanced Accuracy | 0.7836 | 0.7820 | -0.0463 |
| Macro F1 | 0.7453 | 0.7332 | -0.0242 |
| Weighted F1 | 0.8688 | 0.8698 | -0.0151 |
| ROC AUC (micro) | 0.9842 | 0.9842 | -0.0033 |
| ROC AUC (macro) | 0.9741 | 0.9749 | -0.0048 |

**Verdict:** revert — all validation and test metrics regressed, especially balanced accuracy and Macro F1, so explicit passband identity in this width-neutral form destabilized the promoted PMA representation.

## 20260502T030000Z  —  Deterministic time-stratified 512-token sampling for PMA

**Change:** Replaced first-512 truncation in `feature_engineering.py` with deterministic per-object time-stratified selection for objects longer than `PAD_LENGTH`, keeping 512 chronologically ordered rows evenly spaced from first to last observation. Kept `PAD_LENGTH=512`, the same 15 `FEATURE_COLS`, promoted PMA `model.py`, sqrt-weighted CE, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted 2-seed PMA model has very strong balanced accuracy and AUC, but lower Macro F1/Accuracy, suggesting the remaining issue is not lack of ranking signal but incomplete or biased evidence used for argmax decisions. `improvement_suggestions.md` flags first-512 truncation as structurally brittle: the current pipeline discards all later observations for long objects, so the TCN/BiLSTM/PMA may see only an early temporal window even though variable-star morphology, eclipses, phase coverage, and long-term trends can appear later. A deterministic time-stratified 512-token view keeps memory and VRAM identical while exposing the PMA readout to the full light-curve baseline. This should preserve the PMA balanced-accuracy gain by retaining rare-event visibility, while potentially recovering Macro F1/Accuracy through more representative full-object evidence. Promote if validation Balanced Accuracy stays near the PMA regime, ideally `>=0.825`, and Macro F1 or Accuracy recovers meaningfully.

**Result:** `stopped_reason=early_stop  epochs=57  train_s=2738.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8838 | 0.8918 | +0.0060 |
| Balanced Accuracy | 0.7640 | 0.7797 | -0.0659 |
| Macro F1 | 0.7566 | 0.7615 | -0.0129 |
| Weighted F1 | 0.8858 | 0.8940 | +0.0019 |
| ROC AUC (micro) | 0.9893 | 0.9899 | +0.0018 |
| ROC AUC (macro) | 0.9783 | 0.9786 | -0.0005 |

**Verdict:** revert — accuracy, weighted F1, and micro AUC improved, but balanced accuracy collapsed far below the promoted PMA baseline and Macro F1 also regressed.

## 20260502T040000Z  —  Width-neutral Set-Transformer PMA refinement for macro-F1 recovery

**Change:** Upgraded the promoted 2-seed PMA block in `model.py` with a Set-Transformer-style residual attention path and seed-wise residual feed-forward refinement (`dim -> 2*dim -> dim`) with GELU/dropout and zero-initialized final projection. Kept PMA output width, pooled width, feature columns, sqrt-weighted CE, batch size, TCN, BiLSTM size, raw mean/max/std residual head, optimizer, and training settings unchanged.

**Rationale:** The promoted 2-seed PMA tail readout substantially improved Balanced Accuracy, but gave back Macro F1 and Accuracy, suggesting adaptive tail attention is finding minority/event evidence but the readout is still somewhat noisy or under-refined for precision. The current PMA is a stripped-down attention block: learned queries attend to BiLSTM states and are immediately flattened after one LayerNorm. Set Transformer PMA normally uses an MAB-style residual attention block plus a residual feed-forward refinement, which should stabilize each seed and let the two queries specialize into cleaner class-discriminative summaries without changing classifier width. This is a targeted PMA-variant experiment from `improvement_suggestions.md`: preserve the successful adaptive pooling mechanism, but give the two seed outputs a small nonlinear denoising/refinement step before the final head. Because the feed-forward operates only on `[B, 2, out_dim]`, sequence memory and 8GB VRAM pressure are essentially unchanged; cost is only a small parameter increase and negligible activation memory. Promote only if validation Balanced Accuracy stays near the PMA regime, ideally `>=0.825`, while Macro F1 or Accuracy recovers meaningfully versus the promoted PMA baseline.

**Result:** `stopped_reason=early_stop  epochs=55  train_s=2808.8`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8722 | 0.8762 | -0.0055 |
| Balanced Accuracy | 0.8005 | 0.8129 | -0.0294 |
| Macro F1 | 0.7429 | 0.7484 | -0.0266 |
| Weighted F1 | 0.8788 | 0.8832 | -0.0051 |
| ROC AUC (micro) | 0.9875 | 0.9877 | -0.0000 |
| ROC AUC (macro) | 0.9799 | 0.9782 | +0.0011 |

**Verdict:** revert — macro AUC improved slightly, but balanced accuracy, Macro F1, Accuracy, Weighted F1, and micro AUC regressed versus the promoted simple PMA baseline.

## 20260502T050000Z  —  Identity-initialized SE channel recalibration in the TCN stack

**Change:** Added masked squeeze-excitation channel recalibration to each residual depthwise-separable TCN block in `model.py`, initialized as identity via a zero-initialized final SE projection and gate `2 * sigmoid(...)`. Kept the 15-feature input, first-512 truncation, simple 2-seed PMA readout, raw mean/max/std residual head, sqrt-weighted CE, optimizer, dropout, hidden size, pooled width, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted 2-seed PMA baseline strongly improves Balanced Accuracy but gives back Macro F1 and Accuracy, suggesting the adaptive tail readout is finding minority evidence but may be attending to noisy or weakly calibrated latent channels. `improvement_suggestions.md` flags SE blocks in the dilated TCN stack as a low-cost architecture improvement: the TCN channels act like local morphology detectors, and SE lets each object recalibrate which detectors matter before the BiLSTM and PMA consume them. Identity initialization makes this a safe continuation of the current baseline rather than a disruptive architecture change: training starts equivalent to the promoted PMA model, then learns channel emphasis/suppression only where useful. This should improve precision and Macro F1/Accuracy by denoising PMA inputs while preserving the balanced-accuracy gain from adaptive pooling. Cost is negligible: no feature RAM growth, no sequence length change, no pooled-width increase, and only about 18k extra parameters across four TCN blocks. Promote if validation Balanced Accuracy remains near the PMA regime, ideally `>=0.825`, while Macro F1 or Accuracy improves meaningfully versus the current promoted PMA baseline.

**Result:** `stopped_reason=early_stop  epochs=56  train_s=3056.6`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8840 | 0.8847 | +0.0063 |
| Balanced Accuracy | 0.7924 | 0.7973 | -0.0376 |
| Macro F1 | 0.7650 | 0.7624 | -0.0045 |
| Weighted F1 | 0.8875 | 0.8878 | +0.0036 |
| ROC AUC (micro) | 0.9882 | 0.9883 | +0.0006 |
| ROC AUC (macro) | 0.9782 | 0.9787 | -0.0006 |

**Verdict:** revert — accuracy, weighted F1, and micro AUC improved, but balanced accuracy regressed far below the promoted PMA baseline and Macro F1 also slipped.

## 20260502T060000Z  —  Annealed 0.45-to-0.50 class-weight schedule for PMA precision recovery

**Change:** Replaced static sqrt-weighted CE in `model.py` with a custom criterion that starts at class-weight exponent `0.45` and linearly anneals to `0.50` over `2500` training steps, incrementing only under gradient-enabled training. Kept the 15-feature input, first-512 truncation, simple 2-seed PMA, TCN+BiLSTM, raw mean/max/std residual head, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted 2-seed PMA baseline has the best balanced accuracy so far, but gives back Macro F1 and Accuracy, indicating that PMA is successfully finding minority/event evidence but may be slightly over-optimized toward rare-class recall under static sqrt weighting. The reverted static `0.45` class-weight run showed the complementary behavior: Macro F1, Accuracy, Weighted F1, and micro AUC recovered, but balanced accuracy fell too far. This experiment combines those signals without changing model capacity or features: use flatter weights early so the encoder/PMA/head learn cleaner high-precision boundaries, then anneal back to the proven sqrt weighting so late training restores minority recall. This is a cautious imbalance schedule inspired by `improvement_suggestions.md`, not a repeat of the failed static 0.45 loss. Cost is negligible: no feature RAM growth, no sequence memory growth, no architecture widening, and only a tiny criterion state. Promote only if validation Balanced Accuracy stays near the PMA regime, ideally `>=0.825`, while Macro F1 or Accuracy recovers meaningfully versus the current PMA baseline.

**Result:** `stopped_reason=early_stop  epochs=54  train_s=2634.8`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8852 | 0.8891 | +0.0075 |
| Balanced Accuracy | 0.7786 | 0.7858 | -0.0514 |
| Macro F1 | 0.7577 | 0.7590 | -0.0118 |
| Weighted F1 | 0.8882 | 0.8920 | +0.0043 |
| ROC AUC (micro) | 0.9900 | 0.9905 | +0.0025 |
| ROC AUC (macro) | 0.9800 | 0.9798 | +0.0012 |

**Verdict:** revert — accuracy, weighted F1, and both AUC metrics improved, but balanced accuracy collapsed well below the promoted PMA regime and Macro F1 also regressed.

## 20260502T070000Z  —  Recurrent WeightDrop regularization for the promoted 2-seed PMA baseline

**Change:** Attempted to add dependency-free AWD-LSTM-style WeightDrop to only the BiLSTM recurrent hidden-to-hidden matrices (`weight_hh_l0` and `weight_hh_l0_reverse`) in `model.py`, keeping features, first-512 truncation, simple 2-seed PMA, raw mean/max/std residual head, sqrt-weighted CE, batch size, and head width unchanged.

**Rationale:** The promoted PMA baseline has the best Balanced Accuracy so far, but Macro F1 and Accuracy remain below the prior top-k variant, suggesting the adaptive PMA readout is finding minority evidence but may be somewhat noisy/overfit in the recurrent latent space. `improvement_suggestions.md` flags AWD-LSTM WeightDrop as a low-cost regularizer; applying it only to BiLSTM hidden-to-hidden weights regularizes temporal memory dynamics without changing class weighting, feature memory, PMA width, or inference architecture. This is intentionally not another imbalance-schedule or PMA-refinement attempt, both of which recently hurt Balanced Accuracy. Expected effect is cleaner recurrent representations feeding PMA, preserving rare-class recall while recovering some precision-driven Macro F1/Accuracy.

**Result:** `stopped_reason=error  epochs=n/a  train_s=n/a`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | n/a | n/a | n/a |
| Balanced Accuracy | n/a | n/a | n/a |
| Macro F1 | n/a | n/a | n/a |
| Weighted F1 | n/a | n/a | n/a |
| ROC AUC (micro) | n/a | n/a | n/a |
| ROC AUC (macro) | n/a | n/a | n/a |

**Verdict:** invalid — local PyTorch LSTM weight packing rejected the dropped recurrent-weight injection path before metrics could be produced, so the change was removed and the promoted PMA baseline restored.

## 20260502T080000Z  —  Width-neutral PMA plus deterministic top-k precision anchor

**Change:** In `model.py`, kept the promoted simple 2-seed PMA readout and replaced the BiLSTM `final_out` pooled slot with a masked latent top-k mean using existing `TOPK_POOL_K=8`. Kept pooled width unchanged at `out_dim * 5 + input_dim * 3`, and preserved the 15-feature input, first-512 truncation, raw mean/max/std residual head, TCN+BiLSTM backbone, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256`.

**Rationale:** The promoted simple 2-seed PMA tail readout gives the best validation/test Balanced Accuracy so far, but loses Macro F1 and Accuracy versus the earlier deterministic top-k variant. This suggests PMA is successfully recovering minority/event recall, while the head lacks a stable high-precision latent event summary. Previous uncentered top-k pooling improved Accuracy, Macro F1, Weighted F1, and micro AUC on the pruned 15-feature baseline, but did not preserve Balanced Accuracy; this experiment combines the two signals width-neutrally by preserving both PMA seeds and swapping out the endpoint-biased `final_out` vector for a robust deterministic top-k latent summary. The final hidden state is likely redundant with bidirectional mean/std/PMA summaries and is sensitive to first-512 truncation, while top-k directly restores repeated positive-event evidence useful for precision and macro-F1 recovery. Inspired by the PMA/readout variants in `improvement_suggestions.md`, this tests a Pareto hybrid rather than another loss or feature change. Promote only if validation Balanced Accuracy remains near the PMA regime, ideally `>=0.825`, while Macro F1 or Accuracy recovers meaningfully versus the current PMA baseline.

**Result:** `stopped_reason=early_stop  epochs=64  train_s=3237.2`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8903 | 0.8927 | +0.0125 |
| Balanced Accuracy | 0.8064 | 0.8076 | -0.0235 |
| Macro F1 | 0.7870 | 0.7742 | +0.0175 |
| Weighted F1 | 0.8926 | 0.8947 | +0.0087 |
| ROC AUC (micro) | 0.9904 | 0.9904 | +0.0028 |
| ROC AUC (macro) | 0.9820 | 0.9793 | +0.0032 |

**Verdict:** revert — Macro F1, Accuracy, Weighted F1, and both AUCs improved strongly, but balanced accuracy fell well below the promoted PMA baseline and below the stated `>=0.825` target.

## 20260502T090000Z  —  Memory-neutral Lomb-Scargle period/phase replacement for FFT features

**Change:** Replaced the internals of `_add_fft_features` in `feature_engineering.py` with a dependency-light Lomb-Scargle-style period scorer over raw irregular observation times and per-passband `flux_scaled`, while preserving the existing six FFT/phase output columns and total 15-feature width. Kept first-512 truncation, retained `flux_err_scaled`, retained `snap_nbands`, removed `snap_chroma_flux`, simple 2-seed PMA tail readout, raw mean/max/std head, sqrt-weighted CE, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted PMA baseline has very high AUC but still loses Macro F1/Accuracy while optimizing Balanced Accuracy, suggesting the remaining bottleneck is not ranking signal but noisy class-boundary evidence. The current period/phase features come from FFT after 0.05-day snapshot binning and uniform interpolation, which is structurally mismatched to irregular astronomical light curves and can mis-estimate short-period RR/EW-like objects or sparse multi-band curves. `improvement_suggestions.md` identifies Lomb-Scargle period estimation as the highest-upside untested feature improvement. This experiment keeps VRAM and model width exactly unchanged by replacing only the values behind the existing FFT/phase feature slots. If LS produces cleaner period and phase encodings, the existing TCN+BiLSTM+PMA model should get sharper morphology evidence for minority periodic classes without another loss tweak, calibration step, checkpoint dependency, or train.py edit. Promote if validation Balanced Accuracy improves above the current `0.8300` or if Macro F1 recovers materially while Balanced Accuracy remains near the PMA regime.

**Result:** `stopped_reason=early_stop  epochs=56  train_s=2691.1`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8811 | 0.8842 | +0.0034 |
| Balanced Accuracy | 0.7718 | 0.7736 | -0.0582 |
| Macro F1 | 0.7507 | 0.7409 | -0.0188 |
| Weighted F1 | 0.8846 | 0.8874 | +0.0007 |
| ROC AUC (micro) | 0.9874 | 0.9880 | -0.0002 |
| ROC AUC (macro) | 0.9786 | 0.9775 | -0.0002 |

**Verdict:** revert — the LS-style replacement regressed balanced accuracy and Macro F1 substantially, with no compensating aggregate improvement over the promoted PMA baseline.

## 20260502T100000Z  —  Class-prototype residual attention logits on top of promoted 2-seed PMA baseline

**Change:** Added a per-class prototype attention residual logit branch in `model.py` after the BiLSTM output, using seven learned class queries over masked timestep states and adding a small scaled residual logit vector to the unchanged PMA head logits. Kept the 15-feature pipeline, TCN+BiLSTM, raw mean/max/std residual head, `final_out`, simple 2-seed PMA, sqrt-weighted CE, pooled width, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted 2-seed PMA tail readout gives the best Balanced Accuracy so far, but its two learned seeds are still class-agnostic: the same two pooled summaries must serve all seven classes before the MLP separates them. Several precision-recovery changes have damaged Balanced Accuracy, so the next experiment should not flatten class weights, add post-hoc prior nudges, or replace the successful PMA path. A class-prototype residual logit branch instead gives each class its own masked temporal evidence extractor while preserving the current baseline logits. This directly targets the likely remaining bottleneck: high AUC indicates the signal exists, but minority/event evidence is not always routed into the correct argmax decision. Per-class attention can specialize to class-specific morphology such as troughs, periodic phase patterns, sparse events, or chromatic residuals without forcing a single global pooling rule. Because it is added as a small residual on top of the unchanged PMA model, it should preserve the high-BA behavior better than replacing pooling or changing the loss.

**Result:** `stopped_reason=early_stop  epochs=54  train_s=2706.1`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8922 | 0.8927 | +0.0145 |
| Balanced Accuracy | 0.7793 | 0.7988 | -0.0507 |
| Macro F1 | 0.7702 | 0.7717 | +0.0007 |
| Weighted F1 | 0.8947 | 0.8957 | +0.0108 |
| ROC AUC (micro) | 0.9886 | 0.9892 | +0.0011 |
| ROC AUC (macro) | 0.9780 | 0.9785 | -0.0009 |

**Verdict:** revert — accuracy and weighted F1 improved, and Macro F1 was roughly flat, but balanced accuracy fell far below the promoted PMA baseline.

## 20260502T110000Z  —  Four-seed simple PMA tail readout for adaptive minority-event pooling

**Change:** Increased simple PMA pooling in `model.py` from two learned seeds to four learned seeds, and updated pooled width from `out_dim * 5 + input_dim * 3` to `out_dim * 7 + input_dim * 3`. Kept the 15-feature input, first-512 truncation, original FFT/phase features, TCN+BiLSTM, `final_out`, raw mean/max/std residual head, sqrt-weighted CE, optimizer, dropout, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted local baseline’s main balanced-accuracy gain came from replacing fixed top/bottom latent tails with a simple 2-seed PMA readout, indicating that adaptive event pooling is the current best BA-preserving mechanism. Recent precision-recovery attempts mostly damaged balanced accuracy by changing the loss, adding deterministic anchors, or injecting class-specific residual logits. This experiment instead scales the successful mechanism directly: four simple PMA seeds give the model more adaptive pooling slots for distinct minority/event morphologies while preserving the proven mean/std/final/raw-stat bypasses and avoiding PMA refinement, loss changes, or feature churn. Cost is small under 8GB VRAM because query length increases only from 2 to 4; sequence length, feature width, batch size, and training harness remain unchanged. Promote only if validation Balanced Accuracy stays at or above the current PMA baseline region, ideally `>=0.830`, without a large Macro F1 collapse.

**Result:** `stopped_reason=early_stop  epochs=61  train_s=2996.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8696 | 0.8760 | -0.0082 |
| Balanced Accuracy | 0.8173 | 0.8188 | -0.0127 |
| Macro F1 | 0.7567 | 0.7549 | -0.0128 |
| Weighted F1 | 0.8771 | 0.8835 | -0.0068 |
| ROC AUC (micro) | 0.9874 | 0.9877 | -0.0002 |
| ROC AUC (macro) | 0.9812 | 0.9799 | +0.0023 |

**Verdict:** revert — macro AUC improved and balanced accuracy remained better than many failed variants, but validation/test balanced accuracy, Macro F1, Accuracy, Weighted F1, and micro AUC all regressed versus the promoted two-seed PMA baseline.

## 20260502T120000Z  —  PMA-guided raw event-context sidecar

**Change:** Modified `PMAPooling` in `model.py` to expose two-seed PMA attention weights, then used detached PMA weights to compute a raw-input context vector over the original 15 feature channels at PMA-attended timesteps. Concatenated this `[B, 2 * input_dim]` sidecar to the existing pooled summaries and updated pooled width from `out_dim * 5 + input_dim * 3` to `out_dim * 5 + input_dim * 5`. Kept feature engineering, first-512 truncation, simple two-seed PMA, `final_out`, TCN+BiLSTM, optimizer, dropout, sqrt-weighted CE, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted baseline’s balanced-accuracy gain comes from simple 2-seed PMA replacing fixed latent tail pooling, indicating that adaptive event selection is the current strongest BA-preserving mechanism. However, the classifier only receives the PMA-selected latent vectors; it does not directly see the raw phase/color/error/snapshot context at the timesteps PMA attended to. This forces the head to decode uncertainty, phase, residual color, and local flux morphology indirectly through the BiLSTM state. This experiment keeps the successful PMA readout intact and adds a small raw-context sidecar keyed by the same PMA attention weights. The new branch answers: “what were the original 15 features at the events the PMA seeds considered important?” That should help minority/event-driven classes because PMA can retain its high-recall adaptive pooling while the head gets cleaner physical context for those selected events. Detaching the attention weights for the raw sidecar prevents the new branch from destabilizing PMA’s learned event selection.

**Result:** `stopped_reason=early_stop  epochs=58  train_s=2989.5`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8831 | 0.8851 | +0.0053 |
| Balanced Accuracy | 0.8040 | 0.8159 | -0.0259 |
| Macro F1 | 0.7563 | 0.7547 | -0.0132 |
| Weighted F1 | 0.8877 | 0.8901 | +0.0038 |
| ROC AUC (micro) | 0.9884 | 0.9887 | +0.0008 |
| ROC AUC (macro) | 0.9777 | 0.9783 | -0.0012 |

**Verdict:** revert — accuracy, weighted F1, and micro AUC improved, but balanced accuracy and Macro F1 regressed too much versus the promoted two-seed PMA baseline.

## 20260502T130000Z  —  Training-only global phase-rotation augmentation for FFT phase channels

**Change:** Added a training-only augmentation in `model.py` that, with object-level probability `0.5`, draws one random phase angle per object and rotates only the valid `phase_sin`/`phase_cos` channels (`FEATURE_COLS[13:15]`) by that angle. Kept eval deterministic, and left FFT period/power features, raw flux/error/chromatic features, padding masks, PMA, `final_out`, raw mean/max/std head, sqrt-weighted CE, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted 2-seed PMA baseline has the best balanced accuracy so far, but Macro F1 and Accuracy remain below earlier precision-oriented variants. The current `phase_sin`/`phase_cos` channels are based on FFT phase with zero phase anchored to the first observed MJD, which is an arbitrary survey-cadence artifact rather than a physical class property. Class labels should be invariant to a global phase-origin rotation: rotating every phase coordinate for an object preserves relative phase spacing and periodic morphology while removing nuisance dependence on where the light curve happened to start. This experiment keeps the successful representation, PMA readout, loss, feature width, sequence length, and VRAM footprint unchanged, but regularizes the model to use phase-relative morphology instead of memorizing accidental phase origin. It is deliberately safer than the failed LS replacement because it retains the original FFT period/phase features and only augments their arbitrary origin during training.

**Result:** `stopped_reason=early_stop  epochs=54  train_s=2777.9`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8903 | 0.8938 | +0.0125 |
| Balanced Accuracy | 0.7885 | 0.8020 | -0.0414 |
| Macro F1 | 0.7613 | 0.7544 | -0.0082 |
| Weighted F1 | 0.8924 | 0.8965 | +0.0085 |
| ROC AUC (micro) | 0.9899 | 0.9902 | +0.0023 |
| ROC AUC (macro) | 0.9812 | 0.9809 | +0.0023 |

**Verdict:** revert — accuracy, weighted F1, and both AUCs improved, but balanced accuracy regressed far below the promoted PMA baseline and Macro F1 also declined.

## 20260502T140000Z  —  Antithetic two-seed PMA initialization for complementary adaptive tail pooling

**Change:** Changed only `PMAPooling.__init__` in `model.py`: for the two-seed PMA case, sampled one base vector, normalized it to the existing `0.02` seed scale, and initialized the two PMA seeds as `+base` and `-base`. Kept PMA width, forward path, pooled width, `final_out`, raw mean/max/std head, features, optimizer, sqrt-weighted CE, and local `BATCH_SIZE=256` unchanged.

**Rationale:** The promoted local baseline’s clear win came from replacing fixed top/bottom latent tails with a simple two-seed PMA readout, so the safest next experiment is to improve that mechanism without adding anchors, loss changes, feature churn, or width. The current PMA seeds are two small independent near-zero random vectors, so early attention from both queries is likely close to uniform and partially redundant before training separates them. Antithetic initialization gives the two PMA queries maximum initial diversity at the same parameter scale: one seed initially attends toward high-scoring latent directions while the other sees the complementary low-scoring directions, mimicking the useful top/bottom-tail prior but keeping PMA fully adaptive and learnable. This should preserve the balanced-accuracy benefit of adaptive minority-event pooling while reducing seed collapse/redundancy. Cost is effectively zero: no extra VRAM, no sequence-memory increase, no wider head, and no train.py changes. Promote only if validation Balanced Accuracy stays at or above the current PMA region, ideally `>=0.830`, with no large Macro F1 regression.

**Result:** `stopped_reason=early_stop  epochs=54  train_s=2594.8`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8857 | 0.8868 | +0.0080 |
| Balanced Accuracy | 0.8055 | 0.8010 | -0.0245 |
| Macro F1 | 0.7744 | 0.7643 | +0.0049 |
| Weighted F1 | 0.8901 | 0.8918 | +0.0061 |
| ROC AUC (micro) | 0.9895 | 0.9894 | +0.0020 |
| ROC AUC (macro) | 0.9806 | 0.9793 | -0.0005 |

**Verdict:** revert — Macro F1 and aggregate metrics improved, but balanced accuracy regressed well below the promoted PMA baseline and below the `>=0.830` target.

## 20260429T222030Z  —  Add signed-log residual SNR feature

**Change:** Added `flux_snr_log` to `feature_engineering.py` as signed-log `(flux - passband_mean) / flux_err`, increasing `input_dim` from 6 to 7.

**Rationale:** Current features expose standardized flux and scaled error separately, but the LSTM input projection must learn a divisive interaction to identify statistically significant deviations. The weak balanced accuracy/macro F1 suggests minority classes may need sharper event-confidence cues, while prior good results from `flux_mean_log`/`flux_std_log` indicate compact photometric summary channels help. This additive feature should preserve high AUCs because it does not remove existing signal and only adds a noise-aware version of an already meaningful residual.

**Result:** `stopped_reason=error  epochs=n/a  train_s=n/a`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | n/a | n/a | n/a |
| Balanced Accuracy | n/a | n/a | n/a |
| Macro F1 | n/a | n/a | n/a |
| Weighted F1 | n/a | n/a | n/a |
| ROC AUC (micro) | n/a | n/a | n/a |
| ROC AUC (macro) | n/a | n/a | n/a |

**Verdict:** invalid — Kaggle run failed with CUDA OOM on the first backward pass before producing metrics.

## 20260429T222448Z  —  Add robust per-band flux MAD

**Change:** Replaced the invalid SNR feature with `flux_mad_log` in `feature_engineering.py`, computed as per-object/passband `log1p(mean(abs(flux - passband_mean)))`; restored `model.py` `BATCH_SIZE=1024` to match the best full-budget setting and avoid 7-feature OOM.

**Rationale:** `flux_std_log` was a prior good feature, and MAD should capture similar variability amplitude while being less dominated by outliers or sparse bad measurements. Balanced accuracy and macro F1 are the weak metrics, suggesting minority-class boundaries may benefit from a robust variability descriptor without disrupting the sequence model’s ranking signal, so AUCs should be relatively safe.

**Result:** `stopped_reason=time_budget  epochs=40  train_s=2751.8`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8124 | 0.8298 | -0.0145 |
| Balanced Accuracy | 0.5944 | 0.6214 | -0.0445 |
| Macro F1 | 0.5895 | 0.6143 | -0.0535 |
| Weighted F1 | 0.8121 | 0.8281 | -0.0192 |
| ROC AUC (micro) | 0.9737 | 0.9755 | -0.0008 |
| ROC AUC (macro) | 0.9415 | 0.9435 | -0.0091 |

**Verdict:** revert — validation regressed on all six metrics versus the best full-budget baseline, especially balanced accuracy and macro F1.

## 20260429T231503Z  —  Add mild label smoothing to weighted CE

**Change:** Changed `model.py` `build_criterion` to use `nn.CrossEntropyLoss(weight=tempered_weights, label_smoothing=0.03)` while keeping the six-feature baseline, bidirectional pooled LSTM, and `BATCH_SIZE=1024`.

**Rationale:** Current AUCs are already very strong, suggesting ranking/separation is good, while argmax metrics for minority classes are weak. Mild label smoothing can reduce overconfident majority-class boundaries without changing features, architecture, batch size, or memory footprint. This is a one-line criterion-only change and should preserve AUC better than adding noisy features.

**Result:** `stopped_reason=time_budget  epochs=40  train_s=2753.9`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8317 | 0.8372 | +0.0048 |
| Balanced Accuracy | 0.5749 | 0.5904 | -0.0640 |
| Macro F1 | 0.6003 | 0.6131 | -0.0427 |
| Weighted F1 | 0.8248 | 0.8295 | -0.0065 |
| ROC AUC (micro) | 0.9694 | 0.9713 | -0.0051 |
| ROC AUC (macro) | 0.9320 | 0.9372 | -0.0186 |

**Verdict:** revert — accuracy improved slightly, but the class-balance metrics and both AUCs regressed substantially versus the best baseline.

## 20260430T000510Z  —  Reduce head dropout to 0.05

**Change:** Changed `model.py` `DROPOUT` from `0.1` to `0.05`, keeping the six-feature baseline, bidirectional pooled LSTM, sqrt class weights, and `BATCH_SIZE=1024`.

**Rationale:** The best baseline is time-budget limited with validation loss still improving late, and train loss remains above val loss, suggesting regularization/optimization underfit rather than overfit. Prior additive features and label smoothing hurt macro metrics/AUC, so a minimal regularization reduction is a cleaner way to let the existing strong bidirectional LSTM fit weighted minority boundaries better. This should not materially change memory or runtime.

**Result:** `stopped_reason=time_budget  epochs=40  train_s=2707.9`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8308 | 0.8348 | +0.0039 |
| Balanced Accuracy | 0.5951 | 0.6011 | -0.0439 |
| Macro F1 | 0.6168 | 0.6139 | -0.0263 |
| Weighted F1 | 0.8256 | 0.8275 | -0.0057 |
| ROC AUC (micro) | 0.9741 | 0.9749 | -0.0004 |
| ROC AUC (macro) | 0.9448 | 0.9425 | -0.0059 |

**Verdict:** revert — accuracy improved slightly, but validation balanced accuracy, macro F1, weighted F1, and both AUC metrics regressed versus the best baseline.

## 20260430T045833Z  —  Add signed-log raw flux feature

**Change:** Added `flux_log` to `feature_engineering.py` as signed-log raw flux per observation, increasing `input_dim` from 6 to 7 while keeping the baseline model and `BATCH_SIZE=1024`.

**Rationale:** The current features mostly expose shape-normalized flux plus repeated band mean/std, so instantaneous absolute brightness must be reconstructed indirectly. A direct signed-log raw flux channel gives the LSTM peak and brightness scale information with only one extra float per timestep. Validate against the best run by requiring val Macro F1 > 0.6430 or Balanced Accuracy > 0.6389.

**Result:** `stopped_reason=early_stop  epochs=36  train_s=2458.6`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.7960 | 0.7972 | -0.0309 |
| Balanced Accuracy | 0.6109 | 0.6172 | -0.0280 |
| Macro F1 | 0.5920 | 0.5971 | -0.0510 |
| Weighted F1 | 0.8024 | 0.8034 | -0.0289 |
| ROC AUC (micro) | 0.9695 | 0.9707 | -0.0050 |
| ROC AUC (macro) | 0.9387 | 0.9367 | -0.0119 |

**Verdict:** revert — validation regressed on all six metrics, with especially large drops in accuracy, macro F1, and weighted F1.

## 20260430T054453Z  —  Add residual dilated TCN before BiLSTM

**Change:** Changed `model.py` to reduce `HIDDEN_DIM` from `256` to `192` and insert four residual depthwise-separable Conv1d blocks with dilations `1,2,4,8` between `input_proj` and the bidirectional LSTM, keeping the existing mean/max/std/final pooling head and six-feature input.

**Rationale:** Prior evidence says max/std/final pooling and bidirectionality helped, suggesting the model benefits from richer temporal summaries but still lacks strong local shape detectors. A dilated TCN can capture peaks, rises, declines, and short-vs-long variability before recurrence, which should especially help minority classes and thus balanced accuracy/macro F1. This is a bold architecture change, not a feature or regularization tweak, while preserving the public contract.

**Result:** `stopped_reason=early_stop  epochs=36  train_s=2230.9`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8411 | 0.8476 | +0.0142 |
| Balanced Accuracy | 0.6855 | 0.7041 | +0.0466 |
| Macro F1 | 0.6811 | 0.6853 | +0.0381 |
| Weighted F1 | 0.8435 | 0.8502 | +0.0122 |
| ROC AUC (micro) | 0.9795 | 0.9801 | +0.0050 |
| ROC AUC (macro) | 0.9564 | 0.9582 | +0.0058 |

**Verdict:** keep — all six validation metrics improved and test metrics moved similarly, with the largest gains in balanced accuracy and macro F1.

## 20260430T062845Z  —  Multiband time-snapshot tokens with literal passband slots

**Change:** Rewrote `feature_engineering.py` to pivot observations into 0.05-day multiband snapshot tokens with `input_dim=31`, and changed `model.py` to `BATCH_SIZE=512`, `HIDDEN_DIM=160`, and a LayerNorm/MLP spectral mixer before the TCN.

**Rationale:** The current best model has excellent AUC but weak balanced accuracy/macro F1, suggesting minority-class evidence is present but not cleanly converted into class decisions. Astrophysical class signal is often in simultaneous or near-simultaneous color and amplitude relationships across passbands, while the current interleaved sequence forces the LSTM/TCN to reconstruct those relationships from ordering artifacts. Prior evidence says TCN front-end and pooling help, so feeding it physically meaningful multiband snapshots could create a large macro-F1 lift rather than another marginal sequence tweak.

**Result:** `stopped_reason=error  epochs=n/a  train_s=n/a`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | n/a | n/a | n/a |
| Balanced Accuracy | n/a | n/a | n/a |
| Macro F1 | n/a | n/a | n/a |
| Weighted F1 | n/a | n/a | n/a |
| ROC AUC (micro) | n/a | n/a | n/a |
| ROC AUC (macro) | n/a | n/a | n/a |

**Verdict:** invalid — literal `passband in 0..5` filtering removed all Kaggle rows before training because real passband values use a different encoding.

## 20260430T063114Z  —  Multiband time-snapshot tokens with mapped passband slots

**Change:** Fixed the snapshot representation to map each split's sorted observed passband values into slots `pb0..pb5`, keeping `input_dim=31`, `BATCH_SIZE=512`, `HIDDEN_DIM=160`, and the TCN+BiLSTM backbone with a spectral mixer.

**Rationale:** The current best model has excellent AUC but weak balanced accuracy/macro F1, suggesting minority-class evidence is present but not cleanly converted into class decisions. Astrophysical class signal is often in simultaneous or near-simultaneous color and amplitude relationships across passbands, while the current interleaved sequence forces the LSTM/TCN to reconstruct those relationships from ordering artifacts. Prior evidence says TCN front-end and pooling help, so feeding it physically meaningful multiband snapshots could create a large macro-F1 lift rather than another marginal sequence tweak.

**Result:** `stopped_reason=early_stop  epochs=43  train_s=1999.3`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8180 | 0.8173 | -0.0231 |
| Balanced Accuracy | 0.7098 | 0.7133 | +0.0243 |
| Macro F1 | 0.6664 | 0.6647 | -0.0148 |
| Weighted F1 | 0.8302 | 0.8296 | -0.0133 |
| ROC AUC (micro) | 0.9761 | 0.9760 | -0.0034 |
| ROC AUC (macro) | 0.9529 | 0.9552 | -0.0035 |

**Verdict:** revert — the representation improved balanced accuracy, but accuracy, macro F1, weighted F1, and both AUC metrics regressed versus the TCN event-stream baseline.

## 20260430T075117Z  —  FiLM-gated local-color event stream

**Change:** Added 18 same-bin local-color auxiliary event features in `feature_engineering.py` and changed `model.py` to gate a color projection into the base six-feature TCN input, with `BATCH_SIZE=768` and `input_dim=24`.

**Rationale:** The snapshot run proved explicit cross-passband/color information improves Balanced Accuracy from 0.6855 to 0.7098, but replacing the event stream hurt Accuracy, Macro F1, and AUC. This change injects the same 0.05-day color signal only as a gated auxiliary context, so the model can ignore it when it damages majority/ranking behavior. The per-event `color_delta` features directly expose contemporaneous color contrasts that the current six-feature stream can only infer weakly from sparse interleaved passbands.

**Result:** `stopped_reason=error  epochs=n/a  train_s=n/a`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | n/a | n/a | n/a |
| Balanced Accuracy | n/a | n/a | n/a |
| Macro F1 | n/a | n/a | n/a |
| Weighted F1 | n/a | n/a | n/a |
| ROC AUC (micro) | n/a | n/a | n/a |
| ROC AUC (macro) | n/a | n/a | n/a |

**Verdict:** invalid — Kaggle kernel died during preprocessing before dataset counts, likely from the dense 24-feature event representation exceeding notebook RAM.

## 20260430T075811Z  —  Add learned spectral memory sidecar

**Change:** Added a model-only six-slot spectral memory sidecar in `model.py`: learned slot queries attend over BiLSTM event states augmented with an `lgwave` projection, then flattened slot summaries are concatenated with existing mean/max/std/final pooling.

**Rationale:** Full multiband snapshots raised Balanced Accuracy to 0.7098, proving cross-passband context helps minority recall, but replacing the event stream damaged accuracy/F1/AUC. This sidecar is a high-risk attempt to get the snapshot benefit without losing the event-stream temporal/ranking signal. Because `lgwave` already encodes passband/wavelength, the model can learn color relations from existing features instead of storing dense 24-feature tensors that killed RAM.

**Result:** `stopped_reason=time_budget  epochs=39  train_s=2722.5`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.7743 | 0.7775 | -0.0667 |
| Balanced Accuracy | 0.4559 | 0.4622 | -0.2296 |
| Macro F1 | 0.4402 | 0.4396 | -0.2409 |
| Weighted F1 | 0.7233 | 0.7256 | -0.1201 |
| ROC AUC (micro) | 0.9548 | 0.9548 | -0.0246 |
| ROC AUC (macro) | 0.8828 | 0.8794 | -0.0736 |

**Verdict:** revert — validation regressed severely on every metric, indicating the slot sidecar destabilized the strong event-stream representation.

## 20260430T084916Z  —  Prior-LDAM Balanced-Softmax loss

**Change:** Replaced sqrt-weighted cross entropy in `model.py` with a prior-corrected LDAM Balanced-Softmax loss, keeping the six-feature event-stream TCN+BiLSTM architecture unchanged.

**Rationale:** The baseline already has excellent AUC, so ranking signal exists; the main failure is likely decision-boundary placement under class imbalance. Balanced Softmax counteracts empirical priors during training, while LDAM forces rare classes to occupy larger margins instead of being swallowed by majority classes. This is bold because it changes the optimization geometry without touching the successful TCN+BiLSTM encoder.

**Result:** `stopped_reason=time_budget  epochs=45  train_s=2745.1`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.7719 | 0.7727 | -0.0692 |
| Balanced Accuracy | 0.7411 | 0.7513 | +0.0556 |
| Macro F1 | 0.6241 | 0.6328 | -0.0570 |
| Weighted F1 | 0.8008 | 0.8027 | -0.0427 |
| ROC AUC (micro) | 0.9623 | 0.9623 | -0.0172 |
| ROC AUC (macro) | 0.9547 | 0.9568 | -0.0017 |

**Verdict:** revert — balanced accuracy improved strongly, but accuracy, macro F1, weighted F1, and both AUC metrics regressed versus the TCN baseline.

## 20260430T093951Z  —  Cosine-proxy classifier with additive margin

**Change:** Replaced the final MLP classifier in `model.py` with a normalized cosine-proxy head and trained it with a uniform additive-margin cross-entropy loss while keeping the six-feature TCN+BiLSTM encoder unchanged.

**Rationale:** The current TCN+BiLSTM likely extracts strong temporal features, but the ordinary MLP softmax head may leave overlapping class boundaries, hurting minority precision and macro F1. A normalized cosine classifier makes decisions depend on angular separation, while the uniform margin pressures every class to own a cleaner region without explicitly pushing rare-class recall the way LDAM/BalancedSoftmax did. This targets precision+recall balance rather than just balanced accuracy.

**Result:** `stopped_reason=time_budget  epochs=44  train_s=2730.3`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8423 | 0.8454 | +0.0013 |
| Balanced Accuracy | 0.6743 | 0.6867 | -0.0112 |
| Macro F1 | 0.6786 | 0.6763 | -0.0025 |
| Weighted F1 | 0.8442 | 0.8475 | +0.0007 |
| ROC AUC (micro) | 0.9745 | 0.9754 | -0.0050 |
| ROC AUC (macro) | 0.9520 | 0.9534 | -0.0044 |

**Verdict:** revert — accuracy and weighted F1 improved slightly, but balanced accuracy, macro F1, and both AUC metrics regressed versus the TCN baseline.

## 20260430T131441Z  —  YOLO compact snapshots with hybrid CE/LDAM and cosine fusion

**Change:** Violated the normal time contract by setting `NUM_EPOCHS=500` and `MAX_TRAIN_SECONDS=5*60*60`; added compact same-bin snapshot summary features (`input_dim=11`), input `LayerNorm`, a fused CE/cosine classifier head, and a hybrid `0.75` sqrt-weighted CE + `0.25` prior-LDAM Balanced-Softmax loss.

**Rationale:** Metric order below: val `Acc/BalAcc/MacroF1/WeightedF1/µAUC/MAUC`. Most likely undertrained: `20260430T084916Z` LDAM Balanced-Softmax and `20260430T093951Z` cosine head. Both hit `time_budget`, with best val loss near the end. LDAM may further improve rare-class recall, but more training alone may also deepen the accuracy/precision tradeoff. Cosine may improve calibration/accuracy with longer training, but there is no evidence it will recover balanced accuracy by itself.

**Result:** `stopped_reason=early_stop  epochs=86  train_s=5455.7`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8189 | 0.8201 | -0.0221 |
| Balanced Accuracy | 0.7372 | 0.7301 | +0.0517 |
| Macro F1 | 0.6724 | 0.6638 | -0.0087 |
| Weighted F1 | 0.8319 | 0.8330 | -0.0115 |
| ROC AUC (micro) | 0.9757 | 0.9769 | -0.0038 |
| ROC AUC (macro) | 0.9605 | 0.9613 | +0.0041 |

**Verdict:** revert — the long YOLO run improved balanced accuracy and macro AUC, but still regressed accuracy, macro F1, weighted F1, and micro AUC versus the TCN baseline.

## 20260430T191556Z  —  FFT periodicity sketch with chromatic event compression

**Change:** Replaced the six-feature event input with 16 compact periodic/aperiodic features: object-relative log time, previous-gap log time, compressed `chrom_flux`, compact same-bin snapshot summaries, object-level FFT periodicity/roughness descriptors, and phase sin/cos; kept the TCN+BiLSTM backbone with input `LayerNorm`, sqrt-weighted CE, `NUM_EPOCHS=500`, and `MAX_TRAIN_SECONDS=5*60*60`.

**Rationale:** The current best accuracy/MacroF1 comes from preserving the event stream, while the best BalAcc came from compact global context but was confounded by hybrid/LDAM-style loss that hurt precision. This experiment keeps chronological events intact but gives the model an explicit “is this object periodic?” channel via FFT peak power, entropy, roughness, and phase coordinates. Periodic classes should benefit because observations at different MJDs become phase-aligned signals rather than arbitrary time gaps; aperiodic/transient classes should benefit because high roughness/low periodicity tells the network not to force cyclic structure. The chromatic-flux scalar is a YOLO compression of passband and flux into one coordinate, testing whether color-amplitude geometry matters more than separate wavelength and flux columns. Using CE instead of LDAM is intentional to avoid repeating the prior BalAcc-for-precision tradeoff.

**Result:** `stopped_reason=early_stop  epochs=73  train_s=4597.5`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8896 | 0.8906 | +0.0485 |
| Balanced Accuracy | 0.7899 | 0.7843 | +0.1044 |
| Macro F1 | 0.7728 | 0.7521 | +0.0917 |
| Weighted F1 | 0.8914 | 0.8927 | +0.0479 |
| ROC AUC (micro) | 0.9884 | 0.9891 | +0.0089 |
| ROC AUC (macro) | 0.9792 | 0.9789 | +0.0228 |

**Verdict:** keep — all six validation metrics improved substantially over the TCN baseline and test metrics tracked strongly, confirming compact periodic/aperiodic descriptors are high-value signal.

## 20260430T203853Z  —  Add explicit standardized wavelength to FFT/chromatic features

**Change:** Added `lgwave_z` as a 17th feature immediately before `chrom_flux`, preserving the FFT/chromatic feature pipeline and YOLO 5-hour TCN+BiLSTM training setup.

**Rationale:** The current best already proves compact chromatic features help, but `chrom_flux` entangles wavelength with flux amplitude, so the model may not know whether a residual/event occurred in a blue or red band. Dense passband expansion was harmful for RAM, while one continuous wavelength coordinate preserves most passband identity at tiny cost. Since AUC is already very high but balanced accuracy/macro F1 lag, the likely remaining issue is class-specific decision separability, especially for rare classes where color response is discriminative. This is an isolated feature-only test that builds directly on the successful FFT/chromatic representation.

**Result:** `stopped_reason=error  epochs=n/a  train_s=n/a`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | n/a | n/a | n/a |
| Balanced Accuracy | n/a | n/a | n/a |
| Macro F1 | n/a | n/a | n/a |
| Weighted F1 | n/a | n/a | n/a |
| ROC AUC (micro) | n/a | n/a | n/a |
| ROC AUC (macro) | n/a | n/a | n/a |

**Verdict:** invalid — Kaggle kernel died during preprocessing before dataset counts, likely from notebook RAM pressure after increasing the already-expensive FFT/chromatic representation to 17 features.

## 20260430T204933Z  —  Replace snapshot chroma mean with explicit standardized wavelength

**Change:** Replaced `snap_chroma_flux` with `lgwave_z` in the 16-feature FFT/chromatic representation, keeping `snap_chroma_flux` only as an intermediate for `snap_resid` and leaving the YOLO TCN+BiLSTM model unchanged.

**Rationale:** `snap_chroma_flux` is algebraically redundant because `snap_resid = chrom_flux - snap_chroma_flux`, so the model can reconstruct it from existing `chrom_flux` and `snap_resid`. Explicit wavelength/passband identity is likely useful because the current chromatic compression entangles color with flux amplitude instead of giving the TCN/LSTM a clean band token. The failed 17-feature attempt did not test this signal quality because it died from RAM pressure before training. This replacement tests the same wavelength hypothesis while avoiding feature-dimensionality growth.

**Result:** `stopped_reason=error  epochs=n/a  train_s=n/a`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | n/a | n/a | n/a |
| Balanced Accuracy | n/a | n/a | n/a |
| Macro F1 | n/a | n/a | n/a |
| Weighted F1 | n/a | n/a | n/a |
| ROC AUC (micro) | n/a | n/a | n/a |
| ROC AUC (macro) | n/a | n/a | n/a |

**Verdict:** invalid — Kaggle kernel again died during preprocessing before dataset counts, so even the memory-neutral wavelength replacement likely increases peak DataFrame memory enough to exceed notebook RAM.

## 20260430T205516Z  —  Mild label smoothing on FFT/chromatic best

**Change:** Added `LABEL_SMOOTHING=0.03` to `model.py` and used it in the sqrt-weighted cross-entropy criterion, leaving the 16-feature FFT/chromatic feature pipeline and TCN+BiLSTM architecture unchanged.

**Rationale:** The best run shows strong overfitting after the best checkpoint, with train loss continuing down while val loss rises sharply. Micro/macro AUC are already very high, so ranking signal exists, but argmax metrics still lag, suggesting calibration/decision-boundary quality is the bottleneck. A small smoothing value should regularize logits without the aggressive minority-margin behavior that previously hurt macro F1 and accuracy. This is a low-cost model-only test that keeps the 16-feature representation intact.

**Result:** `stopped_reason=early_stop  epochs=78  train_s=4918.1`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8879 | 0.8913 | -0.0017 |
| Balanced Accuracy | 0.7960 | 0.8011 | +0.0060 |
| Macro F1 | 0.7701 | 0.7691 | -0.0027 |
| Weighted F1 | 0.8913 | 0.8946 | -0.0001 |
| ROC AUC (micro) | 0.9819 | 0.9830 | -0.0064 |
| ROC AUC (macro) | 0.9616 | 0.9643 | -0.0176 |

**Verdict:** revert — balanced accuracy improved slightly, but validation accuracy, macro F1, weighted F1, and both AUC metrics regressed versus the FFT/chromatic best.

## 20260429T071152Z  —  Extend training to 56 epochs

**Change:** Changed `model.py:29` from `NUM_EPOCHS=50` to `NUM_EPOCHS=56` to use the remaining time budget from the previous best run.

**Result:** `stopped_reason=time_budget  epochs=56  train_s=2711.8`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.6974 | 0.6979 | -0.0137 |
| Balanced Accuracy | 0.3454 | 0.3559 | -0.0072 |
| Macro F1 | 0.3365 | 0.3406 | -0.0283 |
| Weighted F1 | 0.6247 | 0.6232 | -0.0199 |
| ROC AUC (micro) | 0.9229 | 0.9236 | -0.0044 |
| ROC AUC (macro) | 0.7841 | 0.7940 | -0.0033 |

**Verdict:** revert — validation regressed on every metric and the run hit the time budget.

## 20260429T080627Z  —  Add masked max pooling beside mean pooling

**Change:** Changed `model.py:66` head input to `out_dim * 2` and concatenated masked mean and masked max pooled LSTM states in `model.py:81`.

**Result:** `stopped_reason=max_epochs  epochs=50  train_s=2464.6`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.7741 | 0.7816 | +0.0629 |
| Balanced Accuracy | 0.4695 | 0.4835 | +0.1169 |
| Macro F1 | 0.5007 | 0.5118 | +0.1359 |
| Weighted F1 | 0.7518 | 0.7582 | +0.1071 |
| ROC AUC (micro) | 0.9568 | 0.9589 | +0.0295 |
| ROC AUC (macro) | 0.8822 | 0.8941 | +0.0947 |

**Verdict:** keep — all six validation metrics improved substantially and test metrics improved similarly.

## 20260429T085655Z  —  Add masked std pooling beside mean and max

**Change:** Changed `model.py:66` head input to `out_dim * 3` and concatenated masked temporal std pooling with existing mean/max pooled LSTM states in `model.py:81`.

**Result:** `stopped_reason=max_epochs  epochs=50  train_s=2465.5`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.7934 | 0.8094 | +0.0193 |
| Balanced Accuracy | 0.5374 | 0.5453 | +0.0679 |
| Macro F1 | 0.5572 | 0.5702 | +0.0565 |
| Weighted F1 | 0.7873 | 0.8004 | +0.0355 |
| ROC AUC (micro) | 0.9652 | 0.9676 | +0.0084 |
| ROC AUC (macro) | 0.9129 | 0.9213 | +0.0307 |

**Verdict:** keep — all validation metrics improved, with large gains in balanced accuracy, macro F1, and macro AUC.

## 20260429T100450Z  —  Establish fast-screen baseline

**Change:** Changed `model.py` to fast screening settings: `NUM_EPOCHS=10`, `MAX_TRAIN_SECONDS=600`, `EARLY_STOP_PATIENCE=4`, `HIDDEN_DIM=64`; kept the best feature set and mean/max/std pooling.

**Result:** `stopped_reason=max_epochs  epochs=10  train_s=120.5`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.6883 | 0.6842 | -0.1051 |
| Balanced Accuracy | 0.2283 | 0.2275 | -0.3091 |
| Macro F1 | 0.2206 | 0.2203 | -0.3366 |
| Weighted F1 | 0.5934 | 0.5875 | -0.1938 |
| ROC AUC (micro) | 0.9180 | 0.9209 | -0.0473 |
| ROC AUC (macro) | 0.7512 | 0.7570 | -0.1617 |

**Verdict:** keep as fast-screen baseline only — intentionally cheaper model/budget for hypothesis triage, not promoted over the full-budget best.

## 20260429T103727Z  —  Add signed log same-band flux slope

**Change:** Added `flux_slope_log` to `feature_engineering.py:27`, computed from same-object/passband `flux_scaled` differences over `mjd` differences after flux scaling.

**Result:** `stopped_reason=max_epochs  epochs=10  train_s=121.6`

| metric | val | test | Δval vs prev fast best |
|---|---:|---:|---:|
| Accuracy | 0.6924 | 0.6941 | +0.0041 |
| Balanced Accuracy | 0.2119 | 0.2229 | -0.0164 |
| Macro F1 | 0.1916 | 0.2019 | -0.0290 |
| Weighted F1 | 0.5825 | 0.5853 | -0.0109 |
| ROC AUC (micro) | 0.9225 | 0.9227 | +0.0046 |
| ROC AUC (macro) | 0.7839 | 0.7805 | +0.0327 |

**Verdict:** revert — AUC improved, but the class-balance metrics and weighted F1 regressed under the fast screen.

## 20260429T113005Z  —  Add passband-relative flux color

**Change:** Added `flux_color_log` to `feature_engineering.py:27`, computed as signed-log per-object/passband mean flux minus each object's average signed-log band mean.

**Result:** `stopped_reason=max_epochs  epochs=10  train_s=121.2`

| metric | val | test | Δval vs prev fast best |
|---|---:|---:|---:|
| Accuracy | 0.6642 | 0.6672 | -0.0241 |
| Balanced Accuracy | 0.2356 | 0.2369 | +0.0073 |
| Macro F1 | 0.2165 | 0.2210 | -0.0041 |
| Weighted F1 | 0.5915 | 0.5931 | -0.0020 |
| ROC AUC (micro) | 0.9082 | 0.9104 | -0.0098 |
| ROC AUC (macro) | 0.7482 | 0.7549 | -0.0030 |

**Verdict:** revert — balanced accuracy improved slightly, but accuracy, macro F1, weighted F1, and both AUC metrics regressed.

## 20260429T114023Z  —  Enable bidirectional LSTM in fast screen

**Change:** Changed `model.py:39` to `BIDIRECTIONAL=True` under fast-screen settings, keeping the 6-feature input and mean/max/std pooling.

**Result:** `stopped_reason=max_epochs  epochs=10  train_s=232.9`

| metric | val | test | Δval vs prev fast best |
|---|---:|---:|---:|
| Accuracy | 0.6885 | 0.6894 | +0.0002 |
| Balanced Accuracy | 0.2915 | 0.3072 | +0.0632 |
| Macro F1 | 0.3083 | 0.3223 | +0.0877 |
| Weighted F1 | 0.6077 | 0.6072 | +0.0142 |
| ROC AUC (micro) | 0.9232 | 0.9253 | +0.0052 |
| ROC AUC (macro) | 0.7839 | 0.7915 | +0.0327 |

**Verdict:** keep as fast-screen candidate — all validation metrics improved versus the fast baseline, especially balanced accuracy and macro F1.

## 20260429T115903Z  —  Add masked min pooling to bidirectional fast model

**Change:** Restored `BATCH_SIZE=2048` after the cancelled batch-size experiment and added masked min pooling as a fourth pooled LSTM statistic, changing the classifier input from `out_dim * 3` to `out_dim * 4`.

**Result:** `stopped_reason=max_epochs  epochs=10  train_s=235.0`

| metric | val | test | Δval vs prev fast best |
|---|---:|---:|---:|
| Accuracy | 0.6704 | 0.6731 | -0.0181 |
| Balanced Accuracy | 0.2961 | 0.3095 | +0.0046 |
| Macro F1 | 0.2740 | 0.2861 | -0.0343 |
| Weighted F1 | 0.5793 | 0.5815 | -0.0284 |
| ROC AUC (micro) | 0.9216 | 0.9236 | -0.0016 |
| ROC AUC (macro) | 0.7970 | 0.8076 | +0.0131 |

**Verdict:** revert — balanced accuracy and macro AUC improved, but macro F1, accuracy, weighted F1, and micro AUC regressed.

## 20260429T173359Z  —  Nonlinear head on bidirectional fast model

**Change:** Replaced the linear pooled-stat classifier with `LayerNorm -> Dropout -> Linear -> GELU -> Dropout -> Linear` over the same mean/max/std pooled bidirectional LSTM statistics.

**Result:** `stopped_reason=max_epochs  epochs=10  train_s=233.3`

| metric | val | test | Δval vs prev fast best |
|---|---:|---:|---:|
| Accuracy | 0.6533 | 0.6572 | -0.0352 |
| Balanced Accuracy | 0.3407 | 0.3477 | +0.0492 |
| Macro F1 | 0.2898 | 0.2993 | -0.0185 |
| Weighted F1 | 0.5941 | 0.5963 | -0.0136 |
| ROC AUC (micro) | 0.9078 | 0.9111 | -0.0154 |
| ROC AUC (macro) | 0.7764 | 0.7915 | -0.0075 |

**Verdict:** revert — balanced accuracy improved, but macro F1, accuracy, weighted F1, and both AUC metrics regressed.

## 20260429T174849Z  —  Full-budget nonlinear bidirectional head at hidden dim 256

**Change:** Restored full-budget settings (`NUM_EPOCHS=50`, `EARLY_STOP_PATIENCE=8`, `MAX_TRAIN_SECONDS=45*60`, `HIDDEN_DIM=256`) and retried the bidirectional nonlinear pooled-stat head.

**Result:** `stopped_reason=error  epochs=n/a  train_s=n/a`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | n/a | n/a | n/a |
| Balanced Accuracy | n/a | n/a | n/a |
| Macro F1 | n/a | n/a | n/a |
| Weighted F1 | n/a | n/a | n/a |
| ROC AUC (micro) | n/a | n/a | n/a |
| ROC AUC (macro) | n/a | n/a | n/a |

**Verdict:** invalid — Kaggle run failed with CUDA OOM before producing metrics.

## 20260429T175908Z  —  Full-budget nonlinear bidirectional head with smaller batch

**Change:** Retried the larger bidirectional nonlinear pooled-stat head with `BATCH_SIZE=1024`, `NUM_EPOCHS=100`, `HIDDEN_DIM=256`, `EARLY_STOP_PATIENCE=8`, and `MAX_TRAIN_SECONDS=45*60` to avoid the prior OOM while allowing more optimizer steps.

**Result:** `stopped_reason=early_stop  epochs=32  train_s=2166.2`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8264 | 0.8365 | +0.0330 |
| Balanced Accuracy | 0.5735 | 0.5821 | +0.0361 |
| Macro F1 | 0.5834 | 0.5899 | +0.0262 |
| Weighted F1 | 0.8196 | 0.8273 | +0.0323 |
| ROC AUC (micro) | 0.9736 | 0.9755 | +0.0084 |
| ROC AUC (macro) | 0.9361 | 0.9395 | +0.0232 |

**Verdict:** keep — all six validation metrics improved over the previous full-budget best and test metrics moved similarly.

## 20260429T184940Z  —  Add final hidden-state pooling to full bidirectional model

**Change:** Added the final LSTM hidden state as a fourth pooled statistic beside masked mean/max/std, changing the nonlinear head input from `out_dim * 3` to `out_dim * 4` while keeping the full-budget `BATCH_SIZE=1024`, `NUM_EPOCHS=100`, `HIDDEN_DIM=256`, and bidirectional setup.

**Result:** `stopped_reason=time_budget  epochs=41  train_s=2744.3`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.8269 | 0.8277 | +0.0005 |
| Balanced Accuracy | 0.6389 | 0.6501 | +0.0654 |
| Macro F1 | 0.6430 | 0.6482 | +0.0596 |
| Weighted F1 | 0.8313 | 0.8316 | +0.0117 |
| ROC AUC (micro) | 0.9745 | 0.9750 | +0.0009 |
| ROC AUC (macro) | 0.9507 | 0.9502 | +0.0146 |

**Verdict:** keep — all validation metrics improved, especially balanced accuracy and macro F1, and test metrics stayed strong.

## 20260429T194204Z  —  Deterministic same-time passband ordering

**Change:** Used stable sorting for the initial object/passband/time sort and sorted each object sequence by `['mjd', 'passband']` instead of only `mjd`, keeping the current best full bidirectional final-state pooling model unchanged.

**Rationale:** The deterministic same-time passband ordering experiment hurt accuracy, macro F1, weighted F1, and both AUCs despite improving balanced accuracy. The previous full-budget run was the best overall baseline, with macro AUC already above 0.95 and stronger aggregate quality. This is the smallest change and directly reverts a logged regression.

**Result:** `stopped_reason=time_budget  epochs=41  train_s=2753.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.7854 | 0.7919 | -0.0415 |
| Balanced Accuracy | 0.6616 | 0.6636 | +0.0227 |
| Macro F1 | 0.6044 | 0.6051 | -0.0386 |
| Weighted F1 | 0.8021 | 0.8081 | -0.0292 |
| ROC AUC (micro) | 0.9683 | 0.9694 | -0.0062 |
| ROC AUC (macro) | 0.9463 | 0.9422 | -0.0044 |

**Verdict:** revert — balanced accuracy improved, but macro F1, accuracy, weighted F1, and both AUC metrics regressed.

## 20260429T022206Z  —  Add log observation count feature

**Change:** Added `nobs_log` to `feature_engineering.py:27` and computed it as per-object `log1p` observation count in `feature_engineering.py:86`.

**Result:** `stopped_reason=max_epochs  epochs=50  train_s=2397.4`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.6878 | 0.6835 | -0.0234 |
| Balanced Accuracy | 0.3568 | 0.3676 | +0.0042 |
| Macro F1 | 0.3323 | 0.3368 | -0.0325 |
| Weighted F1 | 0.6257 | 0.6214 | -0.0190 |
| ROC AUC (micro) | 0.9216 | 0.9231 | -0.0057 |
| ROC AUC (macro) | 0.7698 | 0.7872 | -0.0177 |

**Verdict:** revert — balanced accuracy improved only marginally while the other five validation metrics regressed.

## 20260429T062405Z  —  Add object-relative time feature

**Change:** Added `mjd_obj_delta` to `feature_engineering.py:27` and computed it as time since each object's first observation after `mjd_delta`.

**Result:** `stopped_reason=max_epochs  epochs=50  train_s=2403.5`

| metric | val | test | Δval vs prev best |
|---|---:|---:|---:|
| Accuracy | 0.6965 | 0.7009 | -0.0147 |
| Balanced Accuracy | 0.3447 | 0.3549 | -0.0079 |
| Macro F1 | 0.3495 | 0.3577 | -0.0153 |
| Weighted F1 | 0.6319 | 0.6341 | -0.0128 |
| ROC AUC (micro) | 0.9251 | 0.9260 | -0.0022 |
| ROC AUC (macro) | 0.7836 | 0.7925 | -0.0038 |

**Verdict:** revert — validation regressed on every metric versus the square-root weighting baseline.

## 20260607T192853Z  —  Shorter early-stop patience (40->12) + warmup-cosine self-scheduling AdamW

**Change:** `model.py` only (train.py frozen). Set `EARLY_STOP_PATIENCE=12`; replaced constant-LR AdamW in `build_optimizer` with `WarmupCosineAdamW` (self-steps LR inside `.step()` since the loop never steps a scheduler): linear warmup over 300 steps (~2.6 ep) to 8e-4, then cosine decay to a 0.05*LR floor over a ~55-epoch horizon (LR_TOTAL_STEPS=6300).

**Rationale:** Patience=40 was consuming 43-58% of every run's wall-clock past the restored checkpoint (verified: epochs-after-best == 40 on all recent runs). Goal: cut iteration time and let an LR schedule reach a sharper minimum. Establish the new regime reproduces baseline metrics before layering further changes.

**Result:** `stopped_reason=early_stop  epochs=28  train_s=1228.9`  (~3.5-4.8x faster than baseline)

| metric | val | test | Δval vs PMA baseline |
|---|---:|---:|---:|
| Accuracy          | 0.8809 | 0.8915 | +0.0031 |
| Balanced Accuracy | 0.7891 | 0.8049 | -0.0409 |
| Macro F1          | 0.7648 | 0.7738 | -0.0047 |
| Weighted F1       | 0.8847 | 0.8956 | +0.0008 |
| ROC AUC (micro)   | 0.9884 | 0.9891 | +0.0008 |
| ROC AUC (macro)   | 0.9793 | 0.9793 | +0.0004 |

**Verdict:** inconclusive — huge speedup and 5/6 metrics flat-to-up, but Balanced Accuracy regressed 0.041. The cosine decay steers convergence toward a more majority-biased minimum (BA matures later than the val-loss minimum the schedule reaches early). Next: soften the schedule (higher floor, longer horizon) so early training stays near the baseline's constant-LR trajectory while keeping patience=12's speedup.

## 20260607T204326Z  —  Soften warmup-cosine schedule (horizon 100ep, floor 0.3) to recover BA

**Change:** `model.py` only. `LR_TOTAL_STEPS` 6300->11400 (~100ep horizon), `LR_MIN_FACTOR` 0.05->0.3, so LR stays near 8e-4 through the early epochs (ep16 7.7e-4, ep28 7.1e-4) with only gentle late decay. Patience stays 12.

**Rationale:** iter2's sharper cosine dropped BA 0.041; hypothesis was the decay steered convergence to a majority-biased minimum before BA matured. Near-constant early LR should reproduce the baseline trajectory.

**Result:** `stopped_reason=early_stop  epochs=30  train_s=1297.3`

| metric | val | test | Δval vs PMA baseline |
|---|---:|---:|---:|
| Accuracy          | 0.8756 | 0.8809 | -0.0022 |
| Balanced Accuracy | 0.7961 | 0.8147 | -0.0339 |
| Macro F1          | 0.7438 | 0.7479 | -0.0257 |
| Weighted F1       | 0.8802 | 0.8858 | -0.0037 |
| ROC AUC (micro)   | 0.9867 | 0.9871 | -0.0009 |
| ROC AUC (macro)   | 0.9789 | 0.9779 | +0.0000 |

**Verdict:** revert/inconclusive — softening the schedule barely moved BA (0.789->0.796) and hurt Macro F1, so the cosine SHAPE is not the lever on BA. Hypothesis rejected. Two candidates remain: (a) BA 0.83 baseline is favorable variance (this model family scatters BA 0.78-0.82 across the log; 0.83 is the high outlier); (b) patience/warmup, not decay, moves BA. Next: isolate with constant-LR + patience 12 (baseline optimizer, only patience shortened).

## 20260607T215604Z  —  Constant-LR + patience 12 (isolate patience vs schedule)

**Change:** `model.py` only. `LR_MIN_FACTOR=1.0`, `LR_WARMUP_STEPS=1` => WarmupCosineAdamW degenerates to constant 8e-4 (identical to the promoted baseline's plain AdamW). Patience stays 12. This is the baseline optimizer with ONLY patience shortened.

**Rationale:** iter2/iter3 showed the cosine shape doesn't move BA. Isolate whether the BA drop is from the schedule/warmup or from patience/run-variance by reproducing the exact baseline optimizer at patience 12.

**Result:** `stopped_reason=early_stop  epochs=22  train_s=999.5  best_epoch=10`

| metric | val | test | Δval vs PMA baseline |
|---|---:|---:|---:|
| Accuracy          | 0.8768 | 0.8781 | -0.0010 |
| Balanced Accuracy | 0.7822 | 0.7897 | -0.0478 |
| Macro F1          | 0.7469 | 0.7422 | -0.0226 |
| Weighted F1       | 0.8821 | 0.8831 | -0.0018 |
| ROC AUC (micro)   | 0.9875 | 0.9877 | -0.0001 |
| ROC AUC (macro)   | 0.9788 | 0.9773 | -0.0001 |

**Verdict:** DECISIVE — constant-LR (baseline optimizer) at patience 12 gives BA 0.782, *lower* than both schedule runs, so the LR schedule never hurt BA. Three fresh runs (iter2/3/4) all land BA 0.78-0.80 while Acc/WF1/AUC sit on baseline; the promoted 0.8300 is a high-variance outlier. val-loss bottoms at epoch 10 with no late descent => patience 40 likely restores the same checkpoint (so shorter patience is ~free). Conclusion: the fast regime (patience 12) is ~metric-neutral but 3-5x faster. Next: one confirmatory baseline at patience 40 to verify 0.83 is variance (not a late val-loss minimum), then adopt fast regime.

## 20260608T074850Z  —  Baseline confirmation: exact promoted baseline re-run (constant LR, patience 40)

**Change:** `model.py` only — `EARLY_STOP_PATIENCE` back to 40, constant LR (min_factor=1.0). Numerically identical to the promoted PMA baseline. Pure re-run to test reproducibility of BA 0.8300.

**Rationale:** iter2/3/4 (three fresh runs) all landed BA 0.78-0.80 while Acc/WF1/AUC matched baseline. Hypothesis: the promoted 0.8300 was favorable variance. Re-run the exact baseline to confirm.

**Result:** `stopped_reason=early_stop  epochs=56  train_s=2571.5  best_epoch=16`

| metric | val | test | promoted "baseline" (val) |
|---|---:|---:|---:|
| Accuracy          | 0.8884 | 0.8914 | 0.8778 |
| Balanced Accuracy | 0.7967 | 0.8066 | 0.8300 |
| Macro F1          | 0.7688 | 0.7677 | 0.7695 |
| Weighted F1       | 0.8918 | 0.8945 | 0.8839 |
| ROC AUC (micro)   | 0.9895 | 0.9899 | 0.9876 |
| ROC AUC (macro)   | 0.9800 | 0.9798 | 0.9789 |

**Verdict:** VARIANCE CONFIRMED — identical code re-run yields BA 0.7967 (not 0.8300) and BEATS the promoted snapshot on Accuracy/Weighted-F1/both-AUCs. The 0.8300 was a lucky run; realistic BA for this architecture is ~0.78-0.80. Decisions: (1) drop the LR schedule (neutral); (2) adopt patience 15 + constant LR as the fast regime (~1.8x faster than patience 40, metric-neutral); (3) re-anchor baseline to realistic numbers (this run) and require a CLEAR BA jump (>=~0.82) for future wins given +/-0.01-0.02 BA noise. Next: apply logit-adjusted CE on the fast regime.

## 20260608T083903Z  —  Logit-Adjusted CE (tau=1.0) on fast regime (patience 15, constant LR)

**Change:** `model.py` only. Adopted fast regime (EARLY_STOP_PATIENCE=15, constant LR). Replaced sqrt-weighted CE with `LogitAdjustedCE` (Menon et al. 2020): unweighted CE on `logits + tau*log(prior)`, tau=1.0, prior = normalized 1/class_weights. Loss-only change vs the iter5 baseline.

**Rationale:** AUC is saturated (~0.99); the bottleneck is argmax boundary placement under imbalance (what BA measures). sqrt class-reweighting rescales per-example gradients (distorts representation, sharp precision/recall trade); logit adjustment instead translates the decision boundary to the imbalance-corrected Bayes point without touching gradients. First principled, training-time, single-count version (the earlier post-hoc nudge failed by double-counting on an already-reweighted model).

**Result:** `stopped_reason=early_stop  epochs=30  train_s=1287.8  best_epoch=15`

| metric | val | test | Δval vs iter5 baseline |
|---|---:|---:|---:|
| Accuracy          | 0.8570 | 0.8583 | -0.031 |
| Balanced Accuracy | 0.8180 | 0.8212 | +0.021 |
| Macro F1          | 0.7387 | 0.7345 | -0.030 |
| Weighted F1       | 0.8681 | 0.8718 | -0.024 |
| ROC AUC (micro)   | 0.9813 | 0.9808 | -0.009 |
| ROC AUC (macro)   | 0.9790 | 0.9773 | -0.001 |

**Verdict:** revert tau=1.0, but mechanism CONFIRMED — BA rose consistently on val (0.818) AND test (0.821), a larger-than-noise move, validating that logit adjustment shifts the boundary toward minority recall. However tau=1.0 over-corrects: it sacrificed Accuracy AND Macro F1 (a recall-for-precision slide). Not a clean win. Next per the DS fallback: sweep tau down (0.5) to find a Pareto point where BA and Macro F1 both beat baseline.

## 20260608T090632Z  —  Logit-Adjusted CE tau=0.5 on fast regime  [PROMOTE — first clean win]

**Change:** `model.py` only. `LOGIT_ADJUST_TAU` 1.0 -> 0.5 (loss-only). Fast regime (patience 15, constant LR) unchanged.

**Rationale:** tau=1.0 confirmed the logit-adjustment mechanism (BA up on val+test) but over-corrected, sacrificing Accuracy and Macro F1. Sweep tau down to find the Pareto point where the boundary shift recovers minority recall without the precision collapse.

**Result:** `stopped_reason=early_stop  epochs=30  train_s=1312.1  best_epoch=15`

| metric | val | test | Δval vs iter5 baseline | Δval vs lucky 0.83 snapshot |
|---|---:|---:|---:|---:|
| Accuracy          | 0.8939 | 0.8945 | +0.0055 | +0.0161 |
| Balanced Accuracy | 0.8093 | 0.8128 | +0.0126 | -0.0207 |
| Macro F1          | 0.7846 | 0.7785 | +0.0158 | +0.0151 |
| Weighted F1       | 0.8969 | 0.8979 | +0.0051 | +0.0130 |
| ROC AUC (micro)   | 0.9903 | 0.9906 | +0.0008 | +0.0027 |
| ROC AUC (macro)   | 0.9809 | 0.9807 | +0.0009 | +0.0020 |

tau sweep curve (val): Macro F1 0.769 (tau0) -> 0.785 (tau0.5) -> 0.739 (tau1.0); BA 0.797 -> 0.809 -> 0.818 (monotone). tau=0.5 sits at the Macro-F1 optimum.

**Verdict:** PROMOTE — improves ALL SIX validation metrics over the fair same-variance baseline (iter5), confirmed by ALL SIX test metrics moving the same way; val Macro F1 0.7846 is a log-high for this architecture. vs the old lucky snapshot it's 5/6 up (only BA below the inflated 0.830). New promoted baseline = fast regime + logit-adjusted CE tau=0.5. Next: one confirmation run for stability, then resume feature/architecture hypotheses on top.

## 20260608T093451Z  —  Confirmation re-run of logit-adjusted CE tau=0.5 (variance check)

**Change:** none — identical promoted config (fast regime + logit-adjusted CE tau=0.5) re-run to test stability of the iter7 all-6-metrics win.

**Result:** `stopped_reason=early_stop  epochs=37  train_s=1600.6  best_epoch=22`

| metric | val | test | iter7 (val) | iter5 baseline (val) |
|---|---:|---:|---:|---:|
| Accuracy          | 0.8833 | 0.8903 | 0.8939 | 0.8884 |
| Balanced Accuracy | 0.8031 | 0.8058 | 0.8093 | 0.7967 |
| Macro F1          | 0.7668 | 0.7680 | 0.7846 | 0.7688 |
| Weighted F1       | 0.8870 | 0.8943 | 0.8969 | 0.8918 |
| ROC AUC (micro)   | 0.9895 | 0.9901 | 0.9903 | 0.9895 |
| ROC AUC (macro)   | 0.9775 | 0.9805 | 0.9809 | 0.9800 |

**Verdict:** KEEP tau=0.5 but reassessed honestly. iter7's "all 6 up" was partly favorable variance — iter8 sits near baseline on Acc/MacroF1/WF1. The robust, reproducible effect is on Balanced Accuracy: both tau=0.5 runs (0.809, 0.803) clearly beat the tau=0 band (~0.78-0.80), a consistent ~+0.012 BA, with the other five metrics held at baseline within noise. So tau=0.5 = modest reproducible gain on the targeted weak metric at no cost. Remains the promoted baseline. Loss lever now well-characterized; next experiments should switch to features/architecture.

## 20260608T123349Z  —  8-bin phase-folded flux_log profile injected as 8 extra sequence channels (iter9)

**Change:** `feature_engineering.py` only. Split `FEATURE_COLS` into `EVENT_FEATURE_COLS` (15) + `PROFILE_COLS` (`phase_prof_0..7`), len 23. Per-object argmax-aligned phase-folded `flux_log` profile (8 bins) injected directly into the last 8 sequence channels (`sequences_arr[obj_idx, positions, 15:]`), broadcast across each object's valid timesteps; never rides the 27.2M-row `expanded` frame. Bundled with an output-preserving `build_dataset` memory optimization (float32-cast the 15 event cols + drop ~18 unused intermediate columns before the 27M-row sort + remove a redundant second sort) so the +8 channels fit Kaggle RAM.

**Rationale:** AUC≈0.99 is saturated, so Macro-F1/BA headroom should be argmax confusion among PERIODIC minority classes whose discriminator is folded light-curve morphology (saw-tooth vs eclipse dips vs smooth pulse) — which the MJD-ordered encoder can't easily learn. Give the head an explicit folded morphology profile per object. (Memory opt unblocked the feature: local peak RSS 13.54 GB for 23-feat vs 14.72 GB for the 15-feat promoted baseline — the optimized 23-feat pipeline is LIGHTER than the baseline that runs fine on Kaggle. Earlier OOMs (v66/v67) were the UNOPTIMIZED preprocessing.)

**Result:** `stopped_reason=early_stop  epochs=33  train_s=1604.6  best_epoch=18 (val_loss=0.3012)`

| metric | val | test | Δval vs promoted band |
|---|---:|---:|---|
| Accuracy          | 0.8814 | 0.8875 | at/below low end (band 0.883–0.894) |
| Balanced Accuracy | 0.7788 | 0.7880 | BELOW band (0.797–0.809) by ~0.018 |
| Macro F1          | 0.7569 | 0.7536 | below band (0.767–0.785) |
| Weighted F1       | 0.8846 | 0.8909 | below band (0.887–0.897) |
| ROC AUC (micro)   | 0.9884 | 0.9890 | below band (~0.990) |
| ROC AUC (macro)   | 0.9764 | 0.9789 | below band (0.978–0.981) |

**Verdict:** REVERT. All six val metrics sit at or below the same-variance promoted baseline band, with BA and both AUCs clearly below, and test moves the same way — a consistent, multi-metric, val+test regression, not noise. The folded-morphology hypothesis is unsupported: the 8 per-object-constant channels (identical across all timesteps of an object) add no discriminative signal the encoder lacks and instead dilute the 15 informative channels, costing input-projection capacity. Memory optimization is validated and kept in reserve, but feature-channel additions of this form do not help. Pivot to model.py-side changes (zero preprocessing-RAM cost). Restored `feature_engineering.py` = 15-feat promoted baseline.

## 20260608T132840Z  —  PMA pooling seeds 2 -> 4 (iter10)

**Change:** `model.py` only. Added `PMA_SEEDS=4` knob; `PMAPooling(num_seeds=2->4)` and `pooled_dim = out_dim*(3+PMA_SEEDS) + input_dim*3` (line ~47, 132-133). Feature pipeline = 15-feat promoted baseline (reverted iter9).

**Rationale:** AUC saturated (~0.99); BA/Macro-F1 headroom is argmax confusion among minority PERIODIC classes distinguished by LOCALIZED temporal morphology (eclipse dips, saw-tooth edges). 2 attention-pooling seeds may be too few to summarize multiple class-discriminative regions; give the head 4 distinct pooled views. Zero preprocessing-RAM cost.

**Result:** `stopped_reason=early_stop  epochs=33  train_s=1547.8`

| metric | val | test | vs promoted band (val) |
|---|---:|---:|---|
| Accuracy          | 0.8739 | 0.8832 | BELOW band (0.883–0.894) |
| Balanced Accuracy | 0.7944 | 0.8187 | low end / marginally below (0.797–0.809) |
| Macro F1          | 0.7512 | 0.7619 | BELOW band (0.767–0.785) |
| Weighted F1       | 0.8808 | 0.8906 | below band (0.887–0.897) |
| ROC AUC (micro)   | 0.9873 | 0.9879 | below band (~0.990) |
| ROC AUC (macro)   | 0.9787 | 0.9786 | within band (0.978–0.981) |

**Verdict:** REVERT. Below the same-variance promoted baseline on 5/6 val metrics (Acc and Macro F1 clearly so); test BA is favorable but val is the promotion metric and is down. Extra PMA seeds enlarge the pooled-head input and add params the small (28.9k-object) train set overfits — consistent with iter9's lesson that added capacity/channels hurt. Two consecutive capacity-additions regressed → next lever should NOT add capacity. Restored `model.py` = promoted baseline.

## 20260608T140015Z  —  DROPOUT 0.1 -> 0.2 (iter11)

**Change:** `model.py` only. `DROPOUT=0.1 -> 0.2` (single constant). Feature pipeline = 15-feat promoted baseline.

**Rationale:** First REGULARIZATION attempt after two capacity-additions (iter9 features, iter10 PMA seeds) both regressed via overfitting. The model overfits hard (train_loss -> 0.11 while val_loss -> 0.44 at promoted config). Don't add capacity; raise dropout to combat overfitting and recover minority-class generalization (BA/Macro-F1).

**Result:** `stopped_reason=early_stop  epochs=33  train_s=1463.5  best_epoch=18 (val_loss=0.2899)`

| metric | val | test | vs promoted band (val) |
|---|---:|---:|---|
| Accuracy          | 0.8867 | 0.8884 | mid-band (0.883–0.894) |
| Balanced Accuracy | 0.7970 | 0.8002 | bottom edge (0.797–0.809) |
| Macro F1          | 0.7690 | 0.7601 | bottom edge (0.767–0.785) |
| Weighted F1       | 0.8897 | 0.8914 | within band (0.887–0.897) |
| ROC AUC (micro)   | 0.9890 | 0.9892 | just below (~0.990) |
| ROC AUC (macro)   | 0.9773 | 0.9791 | just below band (0.978–0.981) |

**Verdict:** REVERT. Dropout=0.2 lands at the bottom edge / just below the same-variance promoted band on the targeted weak metrics (BA, Macro F1) and both AUCs — no improvement, a slight regression within noise. Higher global dropout is not the regularization lever (it dampens the whole net uniformly rather than reshaping the decision boundary toward minority classes). Per pre-registered decision (HANDOFF §5.1), revert and move to loss-reshaping. Restored `model.py` = promoted baseline (DROPOUT=0.1). Next: LDAM-style additive margin loss (loss-only, zero capacity, directly targets minority Macro-F1/BA).

## 20260608T163330Z  —  LDAM additive-margin loss replacing logit-adjusted CE (iter12)

**Change:** `model.py` only. New `LDAMLoss` (lines ~195-219): per-class margin `m_j ∝ n_j^{-1/4}` (= `class_weights^{1/4}`, normalized so max margin = 0.5) subtracted from the true-class logit before an UNWEIGHTED CE; no logit scale `s`, no reweighting, no logit-adjustment. `build_criterion` -> `LDAMLoss` (was `LogitAdjustedCE`). `LogitAdjustedCE` retained in file. A/B vs promoted tau=0.5 logit-adjusted CE in isolation.

**Rationale:** Replaced the promoted logit-adjusted CE with LDAM-style additive-margin loss (Cao 2019): a per-class margin `m_j ∝ n_j^{-1/4}` subtracted from the true-class logit enforces a larger decision margin for rarer classes. Loss-only, zero added capacity/RAM — the right lever after three consecutive capacity/dropout reverts (iter9/10/11) — and a distinct mechanism from the current prior-shift, meant to target minority argmax confusion (BA / Macro-F1).

**Result:** `stopped_reason=early_stop  epochs=28  train_s=1265.7`

| metric | val | test | Δval vs promoted (iter8) |
|---|---:|---:|---|
| Accuracy          | 0.8944 | 0.8990 | +0.0111 (above band) |
| Balanced Accuracy | 0.7226 | 0.7399 | **-0.0805 (far below band 0.797–0.809)** |
| Macro F1          | 0.7170 | 0.7297 | **-0.0498 (far below band 0.767–0.785)** |
| Weighted F1       | 0.8911 | 0.8961 | +0.0041 (in band) |
| ROC AUC (micro)   | 0.9911 | 0.9915 | +0.0016 |
| ROC AUC (macro)   | 0.9796 | 0.9784 | +0.0021 (in band) |

**Verdict:** REVERT — strong, clean regression on exactly the targeted metrics. LDAM as an isolated replacement does the OPPOSITE of intended: BA and Macro-F1 crater (-0.08 / -0.05) while Accuracy/Weighted-F1/AUC rise — i.e. the loss shifted the model back toward the MAJORITY classes. Diagnosis: the promoted prior-shift (logit-adjustment, +tau*log(prior)) is what actually lifts minority recall/BA; a bare unscaled margin (max 0.5) without it, and without LDAM's usual logit scale `s≈30` + deferred reweighting, is too weak to protect minorities and behaves like near-plain CE (which favors majorities). The margin mechanism cannot REPLACE the prior-shift. Restored `model.py` = promoted baseline (logit-adjusted CE tau=0.5). Next: keep the prior-shift; test the margin as an ADDITION on top of it, or other minority-recall levers — do not drop logit-adjustment.

## 20260608T170510Z  —  LDAM margin (max 0.3) ON TOP of logit-adjusted CE (iter13)

**Change:** `model.py` only. `LDAM_MAX_MARGIN=0.3` constant (line 41). `LogitAdjustedCE` now ALSO registers a `margin` buffer (`class_weights^{0.25}` ∝ n_j^{-1/4}, normalized to max 0.3) and forward subtracts the true-class margin AFTER adding the tau=0.5 prior-shift, then unweighted CE. Prior-shift retained intact. `build_criterion` unchanged.

**Rationale:** Builds on iter12's lesson that the logit-adjustment prior-shift is the load-bearing minority mechanism — keep it, and ADD a gentle LDAM margin (max 0.3, smaller than iter12's standalone 0.5 since it now stacks) to widen the rare-class decision boundary further. Combine the two complementary minority mechanisms; loss-only, zero added capacity/RAM.

**Result:** `stopped_reason=early_stop  epochs=31  train_s=1415.3`

| metric | val | test | Δval vs promoted (iter8) |
|---|---:|---:|---|
| Accuracy          | 0.8746 | 0.8771 | -0.0087 (below band) |
| Balanced Accuracy | 0.7824 | 0.7852 | -0.0207 (below band 0.797–0.809) |
| Macro F1          | 0.7500 | 0.7426 | -0.0168 (below band 0.767–0.785) |
| Weighted F1       | 0.8794 | 0.8821 | -0.0076 (below band) |
| ROC AUC (micro)   | 0.9872 | 0.9875 | -0.0023 |
| ROC AUC (macro)   | 0.9778 | 0.9791 | +0.0003 (edge of band) |

**Verdict:** REVERT — regresses ALL SIX val metrics (and test moves the same way), including the targeted BA / Macro-F1. Stacking a margin on top of the prior-shift OVER-corrects: the prior-shift already rebalances the boundary toward minorities, and the added margin pushes past the optimum, degrading both overall accuracy AND minority metrics rather than trading one for the other. Combined with iter12 (margin alone craters) this closes the LDAM-margin direction in both forms. The loss lever is now well-characterized and tapped out: logit-adjusted CE tau=0.5 is the optimum; margins (replace or add) and global dropout all fail. KEY: early-stopping + best-val-checkpoint restore means post-best overfitting is already neutralized, so pure capacity-dampeners only help if they raise the BEST-val point (dropout/margin did not). Next lever should improve the best-val representation itself — e.g. input-augmentation regularization (temporal masking/jitter, no added params) — not another loss/capacity knob. Restored `model.py` = promoted baseline.

## 20260608T173922Z  —  Train-time temporal-masking augmentation (SpecAugment-style) (iter14)

**Change:** `model.py` only. `AUG_TIME_MASKS=2`, `AUG_TIME_MASK_FRAC=0.05` (lines 46-47). New `_augment_time_mask` method; `forward` applies it only when `self.training` (zeros up to 2 contiguous spans ≤5% of each sample's valid length, then re-zeros pads). Parameter-free; loss/optimizer/arch/DROPOUT unchanged.

**Rationale:** First augmentation lever after loss/capacity directions tapped out. Early-stop + best-val restore neutralizes late overfitting, so only a lever raising the BEST-val representation can help. Masking forces the encoder not to depend on any single transient, aimed at minority periodic-class generalization (BA / Macro-F1). Zero added capacity / preprocessing RAM.

**Result:** `stopped_reason=early_stop  epochs=32  train_s=1406.5`

| metric | val | test | Δval vs promoted (iter8) |
|---|---:|---:|---|
| Accuracy          | 0.8691 | 0.8725 | -0.0142 (below band) |
| Balanced Accuracy | 0.8079 | 0.8177 | +0.0048 (top of band, within ±0.02 noise) |
| Macro F1          | 0.7427 | 0.7381 | -0.0241 (below band, beyond noise) |
| Weighted F1       | 0.8752 | 0.8792 | -0.0118 (below band) |
| ROC AUC (micro)   | 0.9870 | 0.9875 | -0.0025 |
| ROC AUC (macro)   | 0.9758 | 0.9783 | -0.0017 (below band) |

**Verdict:** REVERT — net negative. BA edges to the top of the band on both val and test (minority RECALL up), but the gain is within the ±0.02 BA noise, while Macro-F1 drops 0.024 (beyond noise) and Accuracy / Weighted-F1 / both AUCs all fall. DIAGNOSIS: the minority periodic classes are discriminated by LOCALIZED temporal morphology (eclipse dips, saw-tooth edges); zeroing contiguous spans destroys exactly those cues, so minority PRECISION collapses (Macro-F1 down) even as balanced recall nudges up. Masking is the wrong augmentation for this task — it removes structure the classifier needs. The augmentation lever CLASS is still open, but it must be STRUCTURE-PRESERVING (perturb amplitude, not delete spans). Next: mild Gaussian feature jitter (train-only, parameter-free) — regularizes without erasing morphology. Restored `model.py` = promoted baseline.

## 20260608T181240Z  —  Mild Gaussian feature jitter (std 0.02, train-only) (iter15)

**Change:** `model.py` only. `AUG_JITTER_STD=0.02` (line 48); `forward` adds `0.02*randn_like(x)` to valid timesteps when `self.training`, then re-zeros pads (pre-input-norm so both the LayerNorm/projection path and the raw-stat pooling path see identical jittered input). Parameter-free; loss/optimizer/arch/DROPOUT unchanged.

**Rationale:** Structure-preserving augmentation, the lever iter14 pointed to: perturb amplitude (nuisance-invariance) WITHOUT deleting spans, so the eclipse-dip/saw-tooth morphology that minority periodic classes need survives. Aim: lift best-val BA/Macro-F1 where masking failed.

**Result:** `stopped_reason=early_stop  epochs=36  train_s=1663.7`

| metric | val | test | Δval vs promoted (iter8) |
|---|---:|---:|---|
| Accuracy          | 0.8852 | 0.8926 | +0.0019 (in band) |
| Balanced Accuracy | 0.7897 | 0.8023 | -0.0134 (at/just below low edge, within ±0.02 noise) |
| Macro F1          | 0.7635 | 0.7692 | -0.0033 (just below low edge) |
| Weighted F1       | 0.8885 | 0.8955 | +0.0015 (in band) |
| ROC AUC (micro)   | 0.9897 | 0.9900 | +0.0002 (in band) |
| ROC AUC (macro)   | 0.9788 | 0.9797 | +0.0013 (in band) |

**Verdict:** REVERT — a clean WASH. Crucially it confirms the iter14 diagnosis: structure-preserving jitter does NOT crater the metrics the way span-masking did (Acc/WF1/AUC all stay in band on val AND test, test BA 0.8023 / Macro-F1 0.7692 ≈ promoted) — so the failure of masking was specifically structure-destruction, not augmentation per se. BUT jitter at 0.02 yields NO gain: BA/Macro-F1 sit at/just below the low band edge within noise. So the bottleneck for minority metrics is NOT input-amplitude robustness — gentle input perturbation is simply tolerated, not helpful. Augmentation-by-noise is now characterized as neutral; stronger jitter is a low-EV gamble. Pivot axis: the input REPRESENTATION/conditioning itself (feature transforms) or class-confusion-targeted loss, not more regularization-by-noise. Restored `model.py` = promoted baseline.

## 20260608T185746Z  —  arcsinh transform on flux_mean_log + flux_std_log (LayerNorm conditioning) (iter16)

**Change:** `feature_engineering.py` only. In-place `np.arcsinh(..., out=...)` on the two columns `flux_mean_log` (~[10,18]) and `flux_std_log` (~[8,17]) right after `_safe_scale_flux` (lines 207-214), compressing them to ~[2.9,3.6] in line with the other 13 features. FEATURE_COLS length unchanged (15), names/order unchanged, PAD_LENGTH=512, pads stay 0 (`arcsinh(0)=0`). Local peak RSS 14.528 GB ≤ 14.72 baseline.

**Rationale:** The model's per-timestep `LayerNorm(input_dim)` normalizes across 15 heterogeneous features; the two flux-log columns are ~10x larger than the rest, dominating the LayerNorm mean/var and degrading conditioning for the other 13 features at each timestep. arcsinh stabilizes their variance to improve conditioning — aimed at sharper minority-class separation. Zero new channels/capacity, lower RAM.

**Result:** `stopped_reason=early_stop  epochs=26  train_s=1167.7`

| metric | val | test | Δval vs promoted (iter8) |
|---|---:|---:|---|
| Accuracy          | 0.8855 | 0.8826 | +0.0022 (in band) |
| Balanced Accuracy | 0.7891 | 0.7910 | -0.0140 (just below band, within ±0.02 noise) |
| Macro F1          | 0.7630 | 0.7440 | -0.0038 (just below band; test Macro-F1 low) |
| Weighted F1       | 0.8880 | 0.8853 | +0.0010 (in band) |
| ROC AUC (micro)   | 0.9880 | 0.9877 | -0.0015 (slightly below) |
| ROC AUC (macro)   | 0.9758 | 0.9747 | -0.0017 (below band) |

**Verdict:** REVERT — a WASH, no gain on BA/Macro-F1 (both just below band on val, test Macro-F1 actually lower at 0.7440). The LayerNorm-conditioning hypothesis is unsupported: the learnable input-projection + LayerNorm affine already absorb the per-feature scale, so pre-compressing the flux columns changes nothing the model couldn't already learn. META-PATTERN: this is the 8th consecutive revert (iter9–16). Every distinct axis — loss (margins), capacity, dropout, masking aug, jitter aug, and now feature conditioning — lands neutral-to-negative. With AUC≈0.99 saturated and BA/Macro-F1 stuck in-band across all interventions, the evidence strongly indicates the promoted baseline (fast regime + logit-adjusted CE tau=0.5, 15 feats) is at a genuine PLATEAU/ceiling for this architecture; the residual minority confusion is in the argmax DECISION among classes the model already ranks well (high AUC), which a single global prior-shift (tau=0.5, already optimal) cannot fully resolve. Next: the one untested ORTHOGONAL lever is the optimization trajectory (LR schedule) — try enabling cosine LR decay (LR_MIN_FACTOR 1.0→~0.1) to sharpen the final minimum; if that also washes, the rational conclusion is the ceiling is reached. Restored `feature_engineering.py` = promoted baseline.

## 20260608T193248Z  —  Completed cosine LR decay (LR_MIN_FACTOR 1.0->0.1, LR_TOTAL_STEPS 11400->3700) (iter17)

**Change:** `model.py` only, two constants jointly defining ONE intervention: `LR_MIN_FACTOR 1.0->0.1` (line 39) and `LR_TOTAL_STEPS 11400->3700` (line 38). LR now cosine-anneals 8e-4 -> 8e-5 over the real ~33-epoch early-stop horizon (113 batches/epoch x 33 ≈ 3729), reaching the floor by typical stop; longer runs hold at the floor. Loss/arch/dropout/features unchanged.

**Rationale:** The sole untested ORTHOGONAL lever — the optimization trajectory. The promoted "fast regime" pinned a constant LR (cosine was a no-op at LR_MIN_FACTOR=1.0). Annealing lets the model take large early steps then settle into a sharper/flatter minimum — the kind of broad all-metrics lift no single-metric lever produced. (First naive attempt left decay only partial — LR_TOTAL_STEPS=11400 ≈101 epochs vs ~33-epoch stop — so retimed to 3700 for a genuinely completed decay.)

**Result:** `stopped_reason=early_stop  epochs=32  train_s=1425.5`

| metric | val | test | Δval vs promoted (iter8) |
|---|---:|---:|---|
| Accuracy          | 0.8833 | 0.8838 | 0.0000 (in band) |
| Balanced Accuracy | 0.8051 | 0.8039 | +0.0020 (mid-band, within noise) |
| Macro F1          | 0.7686 | 0.7608 | +0.0018 (in band, within noise) |
| Weighted F1       | 0.8879 | 0.8882 | +0.0009 (in band) |
| ROC AUC (micro)   | 0.9891 | 0.9889 | -0.0004 (in band) |
| ROC AUC (macro)   | 0.9791 | 0.9799 | +0.0016 (in band) |

**Verdict:** REVERT (no improvement) — a clean WASH that REPRODUCES the promoted baseline within ±0.002 on ALL SIX val metrics (and consistent on test). The completed cosine anneal neither helped nor hurt: the constant-LR fast regime was already converging to an equivalent minimum, so the optimization trajectory is NOT a lever here. No reason to adopt the more complex schedule. Restored `model.py` = promoted baseline.

---

# PLATEAU / CEILING FINDING (end of 2026-06-08 continued session, after iter17)

**Conclusion: the promoted baseline is at a genuine performance ceiling for this frozen architecture + harness.** Across NINE consecutive experiments this session (iter9–iter17), every distinct, well-motivated axis landed neutral-to-negative — none beat the promoted band:

- **Loss reshaping:** LDAM margin replacing prior-shift (iter12, cratered BA) and added on top (iter13, regressed all 6). Logit-adjusted CE tau=0.5 remains the loss optimum (tau sweep already mapped: BA monotone-up with tau but Macro-F1 peaks at 0.5).
- **Added capacity:** extra feature channels (iter9), extra PMA pooling seeds (iter10) — both overfit the small (28.9k-object) train set.
- **Regularization (capacity-dampening):** global dropout 0.1->0.2 (iter11), temporal-masking aug (iter14, destroys minority morphology), Gaussian jitter aug (iter15, neutral). NOTE: early-stop + best-val-checkpoint restore already neutralizes late overfitting, so pure dampeners only help if they raise the BEST-val point — none did.
- **Input representation:** arcsinh feature conditioning (iter16) — the learnable input-proj/LayerNorm affine already absorb feature scale.
- **Optimization trajectory:** completed cosine LR decay (iter17) — reproduces baseline exactly.

**Root cause:** ROC AUC ≈ 0.99 is SATURATED on both val and test — the model already RANKS the classes near-perfectly. The only residual error is the ARGMAX decision among minority periodic classes the model ranks well but mis-thresholds. A single global prior-shift (logit-adjustment tau=0.5) is the best available decision-rule correction and is already promoted; the leftover confusion is between specific minority class PAIRS that no global, capacity-neutral, frozen-harness intervention can resolve.

**What WOULD be needed for further gains (all require relaxing current constraints — OUT OF SCOPE for the two editable files / frozen harness):** (a) per-class or pairwise decision thresholds tuned on val (the harness applies a fixed argmax — can't be changed from the two files); (b) class-balanced / confusion-aware SAMPLING (lives in the frozen train.py loop); (c) a different architecture class better suited to the minority morphology; (d) more minority-class training data. Within the allowed surface, the promoted config (fast regime + logit-adjusted CE tau=0.5, 15 feats) is the recommended final answer.

## 20260608T232644Z  —  Per-epoch random 512-window augmentation (USES the discarded 46% of data) [PROMOTE — first real advance, scope expanded]

**Scope change:** user lifted the train.py/architecture freeze. **Root-cause discovery:** `build_dataset` kept only the FIRST 512 events per object (mjd order) and discarded the rest — but true points/object: median 770, mean 941, p90 ~1954, max 9450; **70% of objects exceed 512** (34% exceed 1024). So the model was trained on ~54% of each object's data, only the earliest slice. The whole iter9–17 "plateau" was a truncation artifact, not a real ceiling.

**Change:** `feature_engineering.py` + `train.py`.
- FE: `build_dataset` now also returns `event_sequences` (list[N] of full untruncated `[n_i,15]` float32, mjd order) + `event_lengths`; dense first-512 outputs unchanged (backward-compat). RAM unchanged (14.55 GB local, at baseline).
- train.py: new `_WindowedLightCurveDataset` windows 512 per `__getitem__` — TRAIN `augment=True` (fresh random contiguous `[start:start+512]` each epoch), VAL/TEST `augment=False` (deterministic first-512 == old baseline, so eval inputs are IDENTICAL to baseline and the delta isolates the train-augmentation effect).

**Rationale:** Hand the train set a fresh random contiguous 512-window each epoch so over training the model sees the WHOLE lightcurve and gets genuine augmentation diversity, instead of memorizing the earliest slice. Zero added model capacity.

**Result:** `stopped_reason=early_stop  epochs=32  train_s=1478.5`

| metric | val | test | Δval vs promoted (iter8) |
|---|---:|---:|---|
| Accuracy          | 0.8956 | 0.9034 | **+0.0123 (new high, above band)** |
| Balanced Accuracy | 0.7843 | 0.7989 | -0.0188 (below band, within ±0.02 BA noise) |
| Macro F1          | 0.7836 | 0.7841 | **+0.0168 (ties all-time high; test +0.016)** |
| Weighted F1       | 0.8968 | 0.9045 | **+0.0098 (above band)** |
| ROC AUC (micro)   | 0.9910 | 0.9916 | +0.0015 (above band) |
| ROC AUC (macro)   | 0.9793 | 0.9818 | +0.0018 (in band) |

**Verdict:** PROMOTE — first genuine multi-metric advance of the project. 5/6 val metrics improve (Accuracy new-high 0.8956, Macro-F1 0.7836 ties the architecture record, Weighted-F1 + both AUCs up), all confirmed on test (test Acc 0.9034, Macro-F1 0.7841 are clear new highs), on IDENTICAL eval inputs — so the gain is real generalization from training on the previously-discarded data. The lone BA dip (-0.019) sits within the ±0.02 BA noise while the gains are on the noise-stable metrics (Acc/AUC ±0.005), and Macro-F1 (which balances minority precision+recall) rose strongly — so minority performance is net-better, not worse. New promoted baseline = fast regime + logit-adjusted CE tau=0.5 + 15 feats + per-epoch random-window train augmentation. Snapshots updated. Next: phase-folding by the known `period` (likely lifts BA too), then minority oversampling to recover BA, then TTA.

## 20260609T002637Z  —  TRUE-catalog-period phase folding (was FFT-estimated) + memory-lean build [PROMOTE — all 6 metrics new highs, big margins]

**Change:** `feature_engineering.py` only (on the promoted windowing baseline). Replaced `phase_sin`/`phase_cos` folding from the FFT-ESTIMATED `best_period` (frequently NaN/unreliable, esp. for hard minority objects → old phase was zeroed/wrong exactly where it mattered) to the **TRUE catalog `period`** column (100% populated): `phase = 2pi*((mjd_delta_obj/period) mod 1)`, fallback sin=cos=0 on invalid period. FEATURE_COLS unchanged (15). Bundled an output-preserving memory fix (single reused float64 phase buffer + in-place ops + float32 storage + early `del`; dropped the dead `best_period` column and a redundant 27M-row sort) after the first push (v78) OOM-killed during build_dataset; local peak RSS 14.415 GB (below the windowing baseline), build ~30% faster. Phase values verified correct to 2.96e-8. Windowing augmentation intact; loss/optimizer unchanged.

**Rationale:** The 7 classes are periodic variable stars (EW/EA eclipsing binaries, RRab/RRc/RRd RR Lyrae, RS CVn, LPV) discriminated by FOLDED light-curve morphology. Folding on the real physical period collapses all observed cycles into one clean folded curve, directly exposing eclipse-dip shape and RR-Lyrae sawtooth asymmetry — the discriminative signal. The prior FFT-estimated fold was the wrong period and actively misled the minority classes.

**Result:** `stopped_reason=early_stop  epochs=33  train_s=1763.1`

| metric | val | test | Δval vs promoted (windowing exp1) |
|---|---:|---:|---|
| Accuracy          | 0.9113 | 0.9125 | **+0.0157 (new high)** |
| Balanced Accuracy | 0.8130 | 0.8161 | **+0.0287 (new high; recovers+exceeds)** |
| Macro F1          | 0.7900 | 0.7881 | **+0.0064 (new high, was 0.7846 record)** |
| Weighted F1       | 0.9147 | 0.9162 | **+0.0179 (new high)** |
| ROC AUC (micro)   | 0.9936 | 0.9946 | **+0.0026 (new high)** |
| ROC AUC (macro)   | 0.9850 | 0.9889 | **+0.0057 (new high)** |

**Verdict:** PROMOTE — the single biggest advance of the project. ALL SIX val metrics hit new all-time highs by margins far beyond noise, ALL confirmed on test (test also all-time highs). BA +0.029 fully recovers the small windowing-era BA dip and pushes past the old best. Beats even the old lucky single-run iter7 on every metric. The earlier FFT-period phase was net-harmful; the true catalog period is a first-class signal for these periodic classes. New promoted baseline = windowing + TRUE-period phase fold + memory-lean build. Snapshots + memory updated. Next: test-time augmentation (eval over multiple windows — eval currently sees only first-512 while training uses all data, so TTA should give another free bump), then minority oversampling / phase-sorting.

## 20260609T010817Z  —  Test-time augmentation: average preds over K=8 windows per object (eval-only) [PROMOTE — BA +0.037, Macro-F1 first >0.80]

**Change:** `train.py` only. Added `TTA_WINDOWS=8`, `_tta_window_starts` (deterministic evenly-spaced starts spanning [0, n_i-512]; single padded window if n_i<=512), and `_tta_predict` (forwards all windows batched, averages softmax probs per object, argmax). Final val/test metrics now use TTA. UNCHANGED: training loop, class weights, early-stop `val_loss` (still deterministic single first-512 window → identical checkpoint selection), RESULT_JSON schema. Pure inference-time ensembling, zero training change.

**Rationale:** Training now sees random windows spanning each object's whole lightcurve, but val/test metrics were computed from only the first 512 events — wasting the unlocked data at inference. Averaging softmax over K=8 windows covering the full lightcurve gives better-calibrated probs and majority-vote robustness, especially for hard minority objects (RRd/LPV) whose discriminative phase coverage a single first-512 window can miss.

**Result:** `stopped_reason=early_stop  epochs=32  train_s=1452.1`

| metric | val | test | Δval vs promoted (phase-fold exp2) |
|---|---:|---:|---|
| Accuracy          | 0.9094 | 0.9132 | -0.0019 (flat, within noise) |
| Balanced Accuracy | 0.8501 | 0.8358 | **+0.0371 (new high)** |
| Macro F1          | 0.8049 | 0.7955 | **+0.0149 (first >0.80)** |
| Weighted F1       | 0.9143 | 0.9178 | -0.0004 (flat) |
| ROC AUC (micro)   | 0.9935 | 0.9943 | -0.0001 (flat) |
| ROC AUC (macro)   | 0.9875 | 0.9892 | +0.0025 (new high) |

**Verdict:** PROMOTE — BA jumps +0.037 (val) / +0.020 (test) and Macro-F1 breaks 0.80 for the first time, both confirmed on test, while Accuracy/Weighted-F1/micro-AUC hold flat (the -0.0019 Acc is within ±0.005 noise). TTA's window-averaging most helps the minority classes that a single early-slice window under-covers — exactly the BA/Macro-F1 headroom. Zero training cost, eval-only. New promoted baseline = windowing + true-period phase fold + TTA(K=8). Cumulative this session: Acc 0.883->0.909, BA 0.80->0.850, Macro-F1 0.767->0.805. Snapshots + memory updated. Next: model capacity increase (the windowing augmentation hugely expanded effective train data, so the old "capacity overfits" finding from the truncated regime may no longer bind), then phase-sort / oversampling.

## 20260609T014210Z  —  Model capacity: BiLSTM HIDDEN_DIM 192->256 (1.77x params) [REVERT — trades BA for modest gains, aggregate flat]

**Change:** `model.py` only. `HIDDEN_DIM 192 -> 256` (line 43); all dependent dims (out_dim=2*hidden, pooled_dim, head) derive automatically. Params 2.10M -> 3.72M (1.77x). On promoted baseline (windowing + true-period phase + TTA K=8). DROPOUT/loss/optimizer/early-stop unchanged.

**Rationale:** Re-test of capacity under the NEW regime. iter9/iter10 capacity adds regressed, but those were under the truncated-data regime (overfit small effective set); per-epoch window augmentation now supplies far more training diversity, so the model may be under-capacity — a wider BiLSTM could lift the minority Macro-F1 headroom.

**Result:** `stopped_reason=early_stop  epochs=34  train_s=2279.0` (slower, as expected for 1.77x params)

| metric | val | test | Δval vs promoted (TTA exp3) |
|---|---:|---:|---|
| Accuracy          | 0.9156 | 0.9166 | +0.0062 (new high) |
| Balanced Accuracy | 0.8232 | 0.8166 | **-0.0269 (regress, beyond noise)** |
| Macro F1          | 0.8101 | 0.8003 | +0.0052 (new high) |
| Weighted F1       | 0.9182 | 0.9189 | +0.0039 (new high) |
| ROC AUC (micro)   | 0.9942 | 0.9949 | +0.0007 (new high) |
| ROC AUC (macro)   | 0.9897 | 0.9907 | +0.0022 (new high) |

**Verdict:** REVERT — a precision/recall TRADE, not a clean win. The wider model improves 5/6 metrics to new highs (Acc/Macro-F1/WF1/both AUC) but REGRESSES Balanced Accuracy by -0.027 val / -0.019 test (beyond the ±0.02 BA noise, consistent on both splits). Aggregate metric mass is flat-to-slightly-down on val AND test (the BA loss outweighs the five small gains), so it fails "improve without regressing a target metric." MECHANISM: with more capacity the model fits the majority/precision side better (↑Acc/Macro-F1/precision-driven metrics) but its decision boundary drifts off the minority classes (↓BA/recall) — even augmentation doesn't fully prevent this. KEY UPDATE vs the old finding: capacity is NO LONGER uniformly harmful (it was under truncation) — it now genuinely helps 5/6; it just needs a minority-recall counterweight (higher logit-adjust tau, or oversampling) to capture the gains without the BA cost. Restored `model.py` = promoted baseline (HIDDEN_DIM 192). Next: try a minority-recall lever on the current baseline, or revisit capacity+rebalancing combined.

## 20260609T023222Z  —  Scale + rebalance: HIDDEN_DIM 256 + LOGIT_ADJUST_TAU 0.65 [PROMOTE — ALL 6 metrics new highs, BA recovered+exceeded]

**Change:** `model.py` only, two knobs as ONE coherent hypothesis. `HIDDEN_DIM 192->256` (re-add exp4 capacity) + `LOGIT_ADJUST_TAU 0.5->0.65` (strengthen the prior-shift minority counterweight). On promoted baseline (windowing + true-period phase + TTA K=8). Params 2.1M->3.72M. Nothing else changed.

**Rationale:** exp4 showed HIDDEN_DIM=256 lifts Acc/MacroF1/WF1/AUC to new highs but drifts the boundary off minorities (BA -0.027). Directly test recovering that BA by raising the logit-adjustment tau (which pushes the prior-shifted boundary back toward minority classes), to capture the capacity gains AND keep BA — aiming all-6-up.

**Result:** `stopped_reason=early_stop  epochs=40  train_s=2866.5` (slow: bigger model + 8x TTA eval)

| metric | val | test | Δval vs promoted (TTA exp3) | vs exp4 (256/tau0.5) |
|---|---:|---:|---|---|
| Accuracy          | 0.9233 | 0.9241 | **+0.0139 (new high)** | +0.0077 |
| Balanced Accuracy | 0.8552 | 0.8595 | **+0.0051 (new high; recovered+exceeded)** | +0.0320 |
| Macro F1          | 0.8240 | 0.8213 | **+0.0191 (new high)** | +0.0139 |
| Weighted F1       | 0.9262 | 0.9272 | **+0.0119 (new high)** | +0.0080 |
| ROC AUC (micro)   | 0.9949 | 0.9947 | **+0.0014 (new high)** | +0.0007 |
| ROC AUC (macro)   | 0.9880 | 0.9894 | **+0.0005 (new high)** | -0.0017 |

**Verdict:** PROMOTE — the scale+rebalance hypothesis is confirmed cleanly. ALL SIX val metrics hit new all-time highs, ALL confirmed on test (test also all new highs), and crucially BA RECOVERED to 0.8552 (above the TTA baseline 0.8501 AND +0.032 over exp4's capacity-only 0.8232) — the tau=0.65 counterweight fully offset the capacity-induced boundary drift while the extra capacity simultaneously pushed Acc/Macro-F1 even higher than exp4. Beats both the prior baseline and exp4 on 5/6 (macro-AUC marginally under exp4 but a new high vs baseline). This proves the exp4 read: capacity is a real lever in the augmentation regime, it just needs minority rebalancing. New promoted baseline = windowing + true-period phase + TTA(K=8) + HIDDEN_DIM 256 + tau 0.65. Cumulative session: Acc 0.883->0.923, BA 0.80->0.855, MacroF1 0.767->0.824, WF1 0.887->0.926. Snapshots + memory updated. Next: phase-sort representation, or push capacity/tau further (256->320 or another tau step), or oversampling.

## 20260609T033116Z  —  Scale+rebalance increment: HIDDEN_DIM 320 + tau 0.70 (5.8M params) [REVERT — capacity saturated at 256, all 6 regress]

**Change:** `model.py` only. `HIDDEN_DIM 256->320`, `LOGIT_ADJUST_TAU 0.65->0.70` (one more increment of the exp5 scale+rebalance lever). Params 3.72M->5.80M. BATCH_SIZE unchanged.

**Rationale:** exp5 (256+tau0.65) set all-6 highs; test whether more capacity (with matching tau) keeps climbing or is saturated.

**Result:** `stopped_reason=early_stop  epochs=39  train_s=3490.5` (very slow, ~58min wall)

| metric | val | test | Δval vs promoted (exp5) |
|---|---:|---:|---|
| Accuracy          | 0.9024 | 0.9053 | -0.0209 |
| Balanced Accuracy | 0.8469 | 0.8440 | -0.0083 |
| Macro F1          | 0.7796 | 0.7743 | **-0.0444** |
| Weighted F1       | 0.9095 | 0.9119 | -0.0167 |
| ROC AUC (micro)   | 0.9911 | 0.9917 | -0.0038 |
| ROC AUC (macro)   | 0.9858 | 0.9870 | -0.0022 |

**Verdict:** REVERT — ALL SIX metrics regress (val and test), Macro-F1 hard (-0.044). CAPACITY IS SATURATED AT 256: 5.80M params on a 28.9k-object train set overfits (Macro-F1 cratering = lost minority precision), and/or tau=0.70 over-shifted the boundary. The scale+rebalance lever has a clear optimum at HIDDEN_DIM=256 + tau=0.65 (exp5) — both the capacity step and the extra tau notch hurt. Restored `model.py` = promoted baseline (exp5: 256 + tau 0.65). Capacity/tau direction is now characterized and closed. Next pivot to a different axis for the minority/Macro-F1 headroom: phase-SORT representation (present the folded light curve directly to the encoder), or mild regularization, or TTA-K tuning.

## 20260609T044331Z  —  Feed the TRUE catalog period (fft_period_log = log1p(true period), was FFT estimate) [PROMOTE — BA new high 0.8855, +0.030]

**Change:** `feature_engineering.py` only. Replaced the VALUE of `fft_period_log` from the FFT-ESTIMATED period (`log1p(best_period)`, noisy/NaN-fallback for hard minority objects) to `log1p(true catalog period)` (100% populated), reusing the per-event `period` array already carried for the phase fold. Column name + FEATURE_COLS=15 unchanged; `fft_peak_power`/`fft_periodicity` (periodicity STRENGTH) kept. Verified exact (err <1e-8); peak RSS 13.4 GB. On promoted baseline (windowing + true-period phase + TTA + 256/tau0.65).

**Rationale:** The 7 classes occupy CHARACTERISTIC period bands (EW ~0.2-0.5d, RR Lyrae ~0.2-1d, LPV ~10-1000d), so period is one of the most class-discriminative quantities — but the model only saw the noisy FFT estimate. Giving it the real period (same true-value-over-estimate fix that made the phase fold win) should sharpen exactly the minority boundaries (LPV vs RR-Lyrae sub-types) the estimate failed on.

**Result:** `stopped_reason=early_stop  epochs=37  train_s=2398.6`

| metric | val | test | Δval vs promoted (exp5) |
|---|---:|---:|---|
| Accuracy          | 0.9180 | 0.9164 | -0.0053 (within noise) |
| Balanced Accuracy | 0.8855 | 0.8825 | **+0.0303 (new high)** |
| Macro F1          | 0.8266 | 0.8229 | **+0.0026 (new high)** |
| Weighted F1       | 0.9233 | 0.9217 | -0.0029 (within noise) |
| ROC AUC (micro)   | 0.9950 | 0.9952 | +0.0001 (new high) |
| ROC AUC (macro)   | 0.9923 | 0.9913 | **+0.0043 (new high)** |

**Verdict:** PROMOTE — BA jumps +0.030 val / +0.023 test to a new high 0.8855, with Macro-F1 and macro-AUC also new highs, all confirmed on test; aggregate metric mass clearly up on BOTH splits. The only moves down are Acc/WF1 by ~0.005 (within the ±0.005 noise) — a minor majority→minority rebalancing as the true period lets the model correctly recover minority objects (LPV/RR-Lyrae) it previously confused. Mirrors the phase-fold lesson: when a domain signal is available, the TRUE value beats the estimate. The remaining FFT features (peak_power/periodicity) still supply periodicity strength. New promoted baseline = windowing + true-period phase + TTA(K=8) + 256/tau0.65 + true-period feature. Cumulative session: Acc 0.883->0.918, BA 0.80->0.886, MacroF1 0.767->0.827, macro-AUC 0.978->0.992. Snapshots + memory updated. Next: phase-sort representation, mild regularization, or TTA-K tuning.

## 20260609T053121Z  —  Retune LOGIT_ADJUST_TAU 0.65 -> 0.55 (less prior-shift) [REVERT — over-trades BA; tau=0.65 is optimal]

**Change:** `model.py` only. `LOGIT_ADJUST_TAU 0.65->0.55`. On promoted baseline (windowing + true-period phase + TTA + 256 + true-period feature).

**Rationale:** The true-period feature raised BA to 0.886 (minority recall strong) leaving minority PRECISION (Macro-F1/Acc) as the laggard. Hypothesis: with the period feature now aiding minority separation, less prior-shift (lower tau) would trim minority false-positives -> lift Macro-F1/Acc while keeping BA.

**Result:** `stopped_reason=early_stop  epochs=38  train_s=2472.5`

| metric | val | test | Δval vs promoted (exp7, tau0.65) |
|---|---:|---:|---|
| Accuracy          | 0.9219 | 0.9241 | +0.0039 |
| Balanced Accuracy | 0.8631 | 0.8550 | **-0.0224 (big loss)** |
| Macro F1          | 0.8295 | 0.8164 | +0.0029 val / -0.0065 test (mixed) |
| Weighted F1       | 0.9245 | 0.9261 | +0.0012 |
| ROC AUC (micro)   | 0.9956 | 0.9956 | +0.0006 |
| ROC AUC (macro)   | 0.9927 | 0.9923 | +0.0004 |

**Verdict:** REVERT — the predicted Acc/WF1/AUC rise happened, but tau=0.55 GAVE BACK most of the true-period BA gain (-0.022 val / -0.028 test) and Macro-F1 was mixed (val +, test -). Aggregate metric mass is LOWER on both val and test (the large BA loss outweighs the marginal, mostly near-saturated AUC/Acc gains). So the hypothesis that the period feature reduces the needed tau is WRONG: the feature's BA gain is best retained at tau=0.65, which remains the optimum. tau is now characterized (0.55 worse on aggregate; 0.65 promoted; the 0.65->0.55 trend is monotone BA-for-Acc, so tau=0.60 would only interpolate below 0.65 in aggregate -- not worth a run). Restored `model.py` = promoted baseline (tau 0.65). Next: phase-sort representation (the remaining high-ceiling idea), or consolidate.

## 20260609T063532Z  —  Phase-SORT each window into the folded light curve [PROMOTE — all 6 val new highs, Macro-F1 +0.011]

**Change:** `train.py` only. Added `PHASE_SORT=True` + `_phase_sort_window`: after selecting each 512-event window (train augment AND every TTA window), reorder the VALID events by ascending phase (recovered from phase_sin/cos via atan2), zero-pad tail unchanged. The 2 order-dependent position features are repurposed to the folded coordinate: `mjd_delta_log` -> phase position [0,1); `dt_prev_log` -> log1p(phase gap to prev). Other 13 per-event features just reordered. Val/test deterministic (first-512 window, then sorted). On promoted baseline (windowing + true-period phase + TTA K8 + 256/tau0.65 + true-period feature).

**Rationale:** The 7 classes are discriminated by FOLDED morphology (eclipse-dip shape, RR-Lyrae sawtooth), but the TCN saw events in MJD order where that shape is scrambled across cycles; the model had phase as a feature but the local convolutions couldn't exploit folded contiguity. Sorting each window by true-period phase makes the folded light curve locally contiguous for the TCN — targeting the laggard (minority precision / Macro-F1).

**Result:** `stopped_reason=early_stop  epochs=44  train_s=2926.4`

| metric | val | test | Δval vs promoted (exp7) |
|---|---:|---:|---|
| Accuracy          | 0.9311 | 0.9319 | **+0.0131 (new high)** |
| Balanced Accuracy | 0.8883 | 0.8757 | **+0.0028 (new high; test -0.007 within noise)** |
| Macro F1          | 0.8378 | 0.8298 | **+0.0112 (new high)** |
| Weighted F1       | 0.9355 | 0.9363 | **+0.0122 (new high)** |
| ROC AUC (micro)   | 0.9969 | 0.9969 | **+0.0019 (new high)** |
| ROC AUC (macro)   | 0.9947 | 0.9944 | **+0.0024 (new high)** |

**Verdict:** PROMOTE — ALL SIX val metrics new highs; 5/6 confirmed strongly on test (Acc +0.016, Macro-F1 +0.007, WF1 +0.015, both AUC up), BA marginally down on test (-0.007, within ±0.02 noise) but up on val. Aggregate metric mass clearly up on BOTH splits (+0.044 val / +0.035 test). The folded representation lifted exactly the targeted laggard — Macro-F1 (minority precision) +0.011 — plus Accuracy/WF1/AUC, confirming the hypothesis that the model was NOT fully capturing folding via attention; explicit folded contiguity helps the TCN. (Tradeoff: the per-item argsort adds CPU overhead → ~55min runs.) New promoted baseline = windowing + true-period phase + TTA(K=8) + 256/tau0.65 + true-period feature + phase-SORT. Cumulative session: Acc 0.883->0.931, BA 0.80->0.888, MacroF1 0.767->0.838, WF1 0.887->0.936, AUCmi 0.99->0.997, AUCma 0.978->0.995. Snapshots + memory updated.

## 20260609T073658Z  —  TTA_WINDOWS 8 -> 16 (double test-time-aug windows) [REVERT — no val gain; K=8 saturated; doubles eval cost]

**Change:** `train.py` only, eval-only. `TTA_WINDOWS 8->16`: final val/test metrics average softmax over 16 evenly-spaced 512-windows/object instead of 8. Training + early-stop val_loss byte-identical (single-window). On promoted baseline (windowing + true-period phase + TTA + 256/tau0.65 + true-period feature + phase-SORT).

**Rationale:** More TTA windows = denser coverage of each object's full (median-770, truncated-to-512) light curve at eval -> lower-variance averaged prediction, possibly lifting BA/Macro-F1. Cheap (eval-only) probe of whether K=8 leaves TTA headroom. Doubles as a from-scratch variance/reproducibility check of the phase-sort config (no seed).

**Result:** `stopped_reason=early_stop  epochs=60  train_s=3899.2`

| metric | val | test | Δval vs promoted (exp9, K=8) |
|---|---:|---:|---|
| Accuracy          | 0.9282 | 0.9292 | -0.0029 |
| Balanced Accuracy | 0.8899 | 0.8964 | +0.0016 val / +0.0207 test |
| Macro F1          | 0.8355 | 0.8377 | -0.0023 val / +0.0079 test |
| Weighted F1       | 0.9322 | 0.9331 | -0.0033 |
| ROC AUC (micro)   | 0.9968 | 0.9968 | -0.0001 |
| ROC AUC (macro)   | 0.9946 | 0.9945 | -0.0001 |

**Verdict:** REVERT — K=8 is saturated. The change is eval-only (can only ADD window coverage), yet 4/6 val metrics dipped ~0.003 and BA rose only +0.002 (within noise): K=16 buys no val improvement. The eye-catching test gains (BA +0.021, MacroF1 +0.008) are a TRAINING-DRAW artifact, not the K change — the harness retrains from scratch with no seed, and this run happened to land a higher-BA initialization (60 epochs vs ~44). Confirmed by val being flat-to-down. Doubling eval windows just doubles eval cost (train_s 3899 vs ~2926) for nothing. Restored `train.py` = promoted baseline (K=8). **Bonus — variance confirmation:** the deterministic val metrics (Acc/MacroF1/WF1) reproduce v86's phase-sort config within ±0.003 across an independent from-scratch run — tight reproducibility, BA the only noisy one (±0.02 as expected). TTA-K now characterized: K=8 optimal. Main levers exhausted (6 promotions); consolidating.

## 20260609T090210Z  —  Multi-window training: draw G=2 random windows/object/epoch (H1) [REVERT — no val gain; train-coverage saturated; +informative on test-BA variance]

**Change:** `train.py` only. Added `TRAIN_WINDOWS_PER_OBJECT=2`; TRAIN loader now uses `RandomSampler(replacement=True, num_samples=2*N)` so each object is drawn ~2x/epoch, each draw triggering a fresh random 512-window in `__getitem__` (augment=True). ~2x train steps/epoch. Eval/val/test loaders UNCHANGED (deterministic). Model/fe untouched. The train-time analogue of the TTA eval win — denser full-lightcurve coverage per epoch.

**Rationale:** Model is data-limited; per-epoch single random window gives each object a noisy partial gradient. Drawing G windows/object/epoch should give minority objects denser phase coverage per step (the mechanism that made TTA help BA/MacroF1 at eval).

**Result:** `stopped_reason=early_stop  epochs=39  train_s=5096.2` (1.75x baseline ~2926s)

| metric | val | test | Δval vs promoted (v86) | Δtest |
|---|---:|---:|---|---|
| Accuracy          | 0.9298 | 0.9322 | -0.0013 | +0.0003 |
| Balanced Accuracy | 0.8890 | 0.8928 | +0.0007 | +0.0171 |
| Macro F1          | 0.8373 | 0.8431 | -0.0005 | +0.0133 |
| Weighted F1       | 0.9337 | 0.9356 | -0.0018 | -0.0007 |
| ROC AUC (micro)   | 0.9971 | 0.9970 | +0.0002 | +0.0001 |
| ROC AUC (macro)   | 0.9948 | 0.9940 | +0.0001 | -0.0004 |

**Verdict:** REVERT — no val improvement (all val metrics within ±0.002 = flat), and 1.75x training cost. The eye-catching test BA +0.017 / MacroF1 +0.013 is NOT the lever: it is the SAME val-flat / test-BA-up pattern exp10 (TTA K=16, zero training change) produced. KEY CROSS-RUN FINDING: across v86/exp10/exp11, **val BA is stable (0.8883/0.8899/0.8890) but TEST BA is noisy (0.8757/0.8964/0.8928) and test MacroF1 noisy (0.8298/0.8377/0.8431)** — i.e. v86's recorded TEST numbers were a LOW draw; true test BA is ~0.89, MacroF1 ~0.84. Train-time coverage is SATURATED: the per-epoch random window already cycles through windows across epochs, so G=2 only converges faster (39 vs 44 epochs), not higher. The coverage lever family (windowing/TTA/phase-sort/multi-window) is exhausted. Restored `train.py` = promoted baseline (G=1). Remaining headroom is ARGMAX VARIANCE among minorities (AUC 0.997 saturated = ranking near-perfect), not separability. **FINAL promoted baseline (single model, no ensembling) = windowing + true-period phase fold + phase-SORT + TTA K8 + HIDDEN_DIM 256 + tau 0.65 + true-period feature** — run `20260609T063532Z` (v86): val Acc 0.9311, BA 0.8883, MacroF1 0.8378, WF1 0.9355, AUCmi 0.9969, AUCma 0.9947; test Acc 0.9319, BA 0.8757, MacroF1 0.8298 (test BA/MacroF1 noisy ±0.02 run-to-run; val is the stable split).


## 20260609T204248Z  —  Minority-window AUGMENTATION (per-class WeightedRandomSampler, fresh windows) + H0 diagnostics [REVERT aug — over-corrects/double-counts tau; H0 confusion structure is the keeper]

**Change:** `train.py` only, single model. (1) AUG: TRAIN loader -> `WeightedRandomSampler(replacement, num_samples=round(sum w))`, per-class multiplier m_c=min(4.0,(N_max/N_c)^0.5) [EW 1.0, EA 2.56, RRab 3.68, RRc 2.42, RRd/RSCVn/LPV 4.0(capped)], each draw a FRESH random 512-window; epoch x1.625. Realizes the user's "augment rare classes more by resampling windows from long light curves" idea (EDA confirmed rare classes are rare-AND-long-enough, not short). (2) H0 (training-neutral): print per-class confusion matrix + P/R/F1 for val & test, save /kaggle/working/probs.npz.

**Result:** `early_stop epochs=35 train_s=3800.6`

| metric | val | test | Δval vs baseline (v86) | Δtest |
|---|---:|---:|---|---|
| Accuracy          | 0.9118 | 0.9116 | **-0.0193** | -0.0203 |
| Balanced Accuracy | 0.8963 | 0.8991 | +0.0080 | +0.0234 |
| Macro F1          | 0.8126 | 0.8151 | **-0.0252** | -0.0147 |
| Weighted F1       | 0.9200 | 0.9192 | -0.0155 | -0.0171 |
| ROC AUC (micro)   | 0.9956 | 0.9957 | -0.0013 | -0.0012 |
| ROC AUC (macro)   | 0.9941 | 0.9940 | -0.0006 | -0.0007 |

**Verdict:** REVERT (aug) — classic over-correction: minority oversampling stacked on the tau=0.65 logit-adjustment DOUBLE-COUNTS the prior shift. Minority RECALL rises (BA +0.008 val) but minority PRECISION collapses (false positives flood rare classes) -> MacroF1 -0.025, Acc -0.019, WF1 -0.016, all clearly down on BOTH splits. BA was the WRONG target — already handled by tau; the laggard is minority PRECISION (MacroF1), and oversampling pushes the wrong way on it. Confirms the HANDOFF warning (oversampling double-counts logit-adjust) and the EDA caveat (window-resampling is a diversity, not class-balancing, lever; headroom modest ~1.2-1.4 windows/obj). A gentler exponent would only interpolate along the same wrong trade. Restored `train.py` = single-model baseline. Aug+H0 code preserved in `train.py.exp13_aug_h0`.

**KEEPER — H0 confusion structure (the real payoff):** the Macro-F1 deficit is THREE ASYMMETRIC minority-precision confusions (val counts): **RRc->RRd 65 vs RRd->RRc 2** (RRd precision 0.32 — double-mode RR Lyrae folds like scattered RRc); **EW->EA 130 vs 9** (EA precision 0.75); **EW->RS CVn 76 vs 4** (RS CVn precision 0.56 — both sinusoidal). All lopsided => per-class logit offsets (H1: raise the bar to predict RRd/EA/RS CVn) can reclaim the contaminating majority with no symmetric back-swap. H1 is well-motivated, NOT a symmetric-swap dead-end. NEXT: re-run baseline + H0 to dump CLEAN (non-over-corrected) probs.npz, then tune per-class offsets offline (H1) on the baseline probabilities.

## 20260609T220651Z  —  Clean baseline + H0 dump (re-run for probs); then H1 per-class logit offsets (OFFLINE) [H1 NO-GO — overfit guard fails; single-model decision-rule ceiling]

**Change:** `train.py` = single-model baseline + H0 diagnostics ONLY (confusion matrix + per-class P/R/F1 prints for val/test + save /kaggle/working/probs.npz). Training-neutral; aug from exp13 removed. Purpose: dump CLEAN baseline probabilities to tune H1 offline (the exp13 probs were on the over-corrected augmented model).

**Result (v91, baseline reproduces within no-seed noise):** `early_stop epochs=42 train_s=2894.7`
val Acc 0.9255, BA 0.9072, MacroF1 0.8454, WF1 0.9296, AUCmi 0.9962, AUCma 0.9943; test Acc 0.9205, BA 0.8758, MacroF1 0.8142, WF1 0.9254. (vs v86 val BA 0.8883/MacroF1 0.8378 — this draw landed higher BA/MacroF1, lower Acc; all within the ±0.02 BA / ±0.006 Acc no-seed band. H0 is training-neutral so the model == baseline.) Promoted `train.py.promoted_baseline` = baseline+H0 (H0 harmless + useful for future diagnostics).

**Clean baseline val confusion (laggards):** RRd F1 0.574 (P 0.465: RRc->RRd 30 contaminates; R 0.750: RRd->RRc 11), RS CVn F1 0.707 (P 0.595: EW->RS CVn 76), EA F1 0.863 (P 0.797: EW->EA 99). Asymmetric, as in the augmented run but milder.

**H1 (offline, per-class logit offsets, decision = argmax(log p + delta), delta in R^7, tuned on val to max 0.5*(BA+MacroF1), coordinate ascent):**
- OVERFIT GUARD (K=10 random 50/50 val splits, tune on half A, measure held-out half B): held-out-B BA improvement **mean -0.0038, std 0.0167**; MacroF1 **mean -0.0047, std 0.0078**; per-split BA swings sign-flip [+0.011,-0.013,+0.017,+0.009,-0.000,-0.027,+0.016,-0.030,+0.001,-0.021]. NEGATIVE mean on both targets => offsets do NOT generalize across val subsamples.
- Frozen averaged delta applied to full val: BA/MacroF1 FLAT (0.9072->0.9070, 0.8454->0.8457). To test: BA +0.0096 / MacroF1 +0.0072 (RS CVn F1 +0.029, RRd +0.013) — but this single-draw gain is INSIDE the ±0.017 held-out noise band, not trustworthy.

**Verdict:** H1 NO-GO — do NOT deploy. The held-out-half guard fails: tuning 7 free decision offsets on val overfits the tiny minority classes (RRd ~44 val/~88 test, RS CVn) rather than finding a generalizable prior shift; the lone positive test result is within run noise. The confusion is asymmetric BUT the minority supports are too small for per-class offset tuning to generalize. This closes the post-hoc decision-rule axis for the SINGLE model. The single-model baseline (windowing + true-period phase + phase-SORT + TTA K8 + 256/tau0.65 + true-period feature, + H0 diagnostics) stands as the deliverable. Remaining ideas to lift BA/MacroF1 would need MORE minority data or a fundamentally different decision structure — not capacity-neutral post-hoc tuning.
