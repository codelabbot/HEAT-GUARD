# HeatGuard AI — Model Accuracy & Noise-Robustness Optimization Report

> **CRITICAL DISCLAIMER (Rule 3):** This dataset is **synthetically generated, not clinically measured**. High accuracy (`99%+`) reflects tight synthetic cluster separation — **not** real-world or medical performance.
>
> **Leakage Note:** All grids, multi-seed selections, ensembles, and thresholds were evaluated strictly via **5-fold `GroupKFold` on the 20 development users**. The 5 held-out test users are shown below solely as a **secondary post-hoc diagnostic** (they were already inspected in `reports/model_card.md`).

## 1. 20-User Dev-CV Results (Clean vs. Realistic Sensor Noise)

| Model | Clean Acc | Clean Rec | Clean F1 | Clean Brier | Clean FP/FN | Noisy (±0.3°C, ±5 bpm) Acc / F1 / Rec | Noisy (±0.3°C, ±10 bpm) F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rule_baseline` | 0.9799 | 0.9550 | 0.9654 | 0.0201 | 27/52 | 0.9609 / 0.9334 / 0.9351 | 0.9300 |
| `logreg_tuned` | 0.9957 | 0.9957 | 0.9927 | 0.0041 | 12/5 | 0.9914 / 0.9854 / 0.9922 | 0.9747 |
| `svc_rbf_tuned` | 0.9959 | 0.9948 | 0.9931 | 0.0033 | 10/6 | 0.9911 / 0.9849 / 0.9896 | 0.9759 |
| `rf_200_d12` | 0.9957 | 0.9913 | 0.9926 | 0.0046 | 7/10 | 0.9853 / 0.9749 / 0.9740 | 0.9710 |
| `extra_trees_200_d12` | 0.9959 | 0.9913 | 0.9931 | 0.0041 | 6/10 | 0.9865 / 0.9770 / 0.9749 | 0.9758 |
| `hist_gb_tuned` | 0.9959 | 0.9948 | 0.9931 | 0.0037 | 10/6 | 0.9870 / 0.9779 / 0.9766 | 0.9725 |
| `cloud_soft_ensemble` | 0.9959 | 0.9948 | 0.9931 | 0.0032 | 10/6 | 0.9896 / 0.9823 / 0.9861 | 0.9758 |
| `edge_mlp_clean_ms` | 0.9954 | 0.9965 | 0.9922 | 0.0034 | 14/4 | 0.9891 / 0.9815 / 0.9887 | 0.9743 |
| `edge_mlp_noise_aug_ms` | 0.9947 | 0.9965 | 0.9910 | 0.0037 | 17/4 | 0.9914 / 0.9854 / 0.9913 | 0.9743 |

## 2. Tuned Configurations (Dev CV Only)
- **Logistic Regression:** `{'C': 1.0, 'class_weight': 'balanced'}`
- **SVC-RBF:** `{'C': 3.0, 'class_weight': 'balanced'}`
- **Random Forest:** `{'n_estimators': 200, 'max_depth': 12, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'class_weight': None}`
- **ExtraTrees:** `{'n_estimators': 200, 'max_depth': 12, 'min_samples_leaf': 2, 'max_features': None, 'class_weight': None}`
- **HistGradientBoosting:** `{'learning_rate': 0.08, 'max_iter': 300, 'max_depth': 6, 'min_samples_leaf': 20, 'l2_regularization': 0.1}`
- **Cloud Soft Ensemble:** `0.35*LogReg + 0.30*SVC-RBF + 0.20*HistGB + 0.15*RF` (dev OOF best threshold `thr=0.6`)
- **Noise-augmented Edge MLP beats clean-trained Edge MLP on noisy dev CV?** `True` (clean within 0.5%: `True`)

## 3. Secondary Post-Hoc Comparison on 5 Held-Out Test Users

| Model | Clean Acc | Clean Rec | Clean F1 | Clean Brier | FP/FN | Noisy (±0.3°C, ±5 bpm) Acc / F1 / Rec |
| --- | --- | --- | --- | --- | --- | --- |
| `rule_baseline` | 0.9831 | 0.9492 | 0.9708 | 0.0169 | 2/16 | 0.9614 / 0.9354 / 0.9429 |
| `logreg_tuned` | 0.9962 | 0.9905 | 0.9936 | 0.0035 | 1/3 | 0.9878 / 0.9793 / 0.9778 |
| `svc_rbf_tuned` | 0.9981 | 0.9937 | 0.9968 | 0.0027 | 0/2 | 0.9896 / 0.9825 / 0.9778 |
| `cloud_soft_ensemble` | 0.9953 | 0.9841 | 0.9920 | 0.0030 | 0/5 | 0.9887 / 0.9809 / 0.9778 |
| `edge_mlp_existing` | 0.9925 | 0.9968 | 0.9874 | 0.0056 | 7/1 | 0.9821 / 0.9704 / 0.9873 |
| `edge_mlp_noise_aug` | 0.9972 | 0.9937 | 0.9952 | 0.0030 | 1/2 | 0.9849 / 0.9746 / 0.9746 |

## 4. Saved Candidate Artifacts
- [cloud_ensemble.joblib](../models/cloud_ensemble.joblib)
- [edge_mlp_noise_aug.json](../models/edge_mlp_noise_aug.json)
- [optimization_summary.json](optimization_summary.json)

> **Bottom line for real hardware:** Further tuning on this synthetic dataset yields negligible gain (<0.5%). The single largest lever for **real** accuracy is collecting calibrated data from your `MAX30205`, `SHT31-D`, `MAX30101`, and `GSR` hardware against reference instruments (see `docs/validation_plan.md`).
