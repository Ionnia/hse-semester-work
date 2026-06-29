# Results — 4074344_transformer_starembed

| Model | Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 | ROC AUC (micro) | ROC AUC (macro) |
|---|---|---|---|---|---|---|
| **1. Transformer+Linear** | **0.5516** | **0.5485** | **0.4158** | **0.6037** | **0.8889** | **0.8800** |
| 2. Deep Transformer | 0.0338 | 0.1429 | 0.0093 | 0.0022 | 0.6194 | 0.4972 |
| 3. Deep Transformer GELU | 0.0338 | 0.1429 | 0.0093 | 0.0022 | 0.5003 | 0.5063 |
| 4. Deep Transformer wide-head | 0.0338 | 0.1429 | 0.0093 | 0.0022 | 0.5386 | 0.5069 |
| 5. Deep Transformer GELU wide-head | 0.6760 | 0.1429 | 0.1152 | 0.5453 | 0.8676 | 0.5119 |
| 6. Conv1d+Transformer | 0.0338 | 0.1429 | 0.0093 | 0.0022 | 0.5237 | 0.5018 |
| 7. Conv1d+Transformer +features | 0.0338 | 0.1429 | 0.0093 | 0.0022 | 0.5474 | 0.4920 |
| 8. Conv1d+Transformer @1024 | 0.0338 | 0.1429 | 0.0093 | 0.0022 | 0.6280 | 0.5016 |
| 9. Conv1d+Transformer +features @1024 | 0.0499 | 0.1429 | 0.0136 | 0.0047 | 0.3328 | 0.4990 |
