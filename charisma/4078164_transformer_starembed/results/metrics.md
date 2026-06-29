# Results — 4078164_transformer_starembed

| Model | Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 | ROC AUC (micro) | ROC AUC (macro) |
|---|---|---|---|---|---|---|
| 1. Transformer+Linear | 0.5169 | 0.5235 | 0.3743 | 0.5615 | 0.8777 | 0.8570 |
| 2. Deep Transformer | 0.5287 | 0.5948 | 0.4421 | 0.5839 | 0.8636 | 0.8778 |
| 3. Deep Transformer GELU | 0.5998 | 0.6090 | 0.4774 | 0.6432 | 0.8975 | 0.8952 |
| 4. Deep Transformer wide-head | 0.5952 | 0.6287 | 0.4945 | 0.6424 | 0.9110 | 0.9066 |
| 5. Deep Transformer GELU wide-head | 0.6162 | 0.6308 | 0.4879 | 0.6663 | 0.9135 | 0.9088 |
| 6. Conv1d+Transformer | 0.1666 | 0.4023 | 0.1942 | 0.1774 | 0.7583 | 0.7650 |
| 7. Conv1d+Transformer +features | 0.3573 | 0.5480 | 0.3482 | 0.4139 | 0.8335 | 0.8360 |
| **8. Conv1d+Transformer @1024** | **0.6832** | **0.6414** | **0.5245** | **0.7150** | **0.9433** | **0.9271** |
| 9. Conv1d+Transformer +features @1024 | 0.4462 | 0.5566 | 0.4046 | 0.5202 | 0.8716 | 0.8708 |
