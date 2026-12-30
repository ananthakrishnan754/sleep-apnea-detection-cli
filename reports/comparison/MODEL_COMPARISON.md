# Model Comparison Report

- Test set: patients ['a10', 'a11'] (inter-patient, unseen during training)
- Validation: patients ['a09']
- Train: patients ['a01', 'a02', 'a03', 'a04', 'a05', 'a06', 'a07', 'a08']
- Config: seed=42, epochs=15, batch=32, device=cuda

| Algorithm | Accuracy | Precision | Recall | F1 | AUC | Params |
|---|---|---|---|---|---|---|
| Random Forest | 0.6273 | 0.4344 | 0.4642 | 0.4488 | 0.6228 | n/a (trees) |
| Grad.Boosting | 0.5652 | 0.3795 | 0.5202 | 0.4389 | 0.5656 | n/a (trees) |
| 1D-CNN | 0.3971 | 0.3441 | 0.9315 | 0.5025 | 0.6111 | 56706 |
| BiLSTM | 0.3269 | 0.3269 | 1.0000 | 0.4927 | 0.4632 | 142018 |
| CNN+BiLSTM | 0.6018 | 0.4294 | 0.6636 | 0.5214 | 0.6334 | 90050 |
| CNN+BiLSTM+Attn | 0.6385 | 0.3819 | 0.1713 | 0.2366 | 0.5352 | 90179 |
| Fusion (proposed) | 0.6731 | 0.5000 | 0.3396 | 0.4045 | 0.6608 | 11540035 |

**Best by AUC: Fusion (proposed)**
