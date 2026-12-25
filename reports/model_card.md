# HeatGuard AI — Model Card

> **CRITICAL DISCLAIMER (Rule 1 — SYNTHETIC DATA):** This dataset is **synthetically generated, not clinically measured**. All scores below — including near-100% CV and test scores — **do not show real-world or medical performance** and must **not** be used for clinical decisions or safety claims.
>
> **No "10 Minutes Ahead" Claim:** Per-user time gaps are irregular and sparse (median `138.0` min; only `3.60%` ≤ 10 min; sequence viable=`False`). This dataset **cannot** support a 10-minute-ahead prediction claim. The target `elevated_risk = 1 if heat_stroke_risk_label >= 2 else 0` is a **same-timestamp stand-in**. `body_temp_c` is already an estimated core temperature — no skin-to-core formula was applied again.
>
> **Patent PDF Status (Rule 2):** `docs/patent_application.pdf` is **not present** in this repository; patent-tied constants remain **`PROVISIONAL`** in `docs/traceability.md` and `configs/default.yaml`.
>
> **Runtime / Optional Package Note:** `lightgbm` is **not installed** in this environment; `HistGradientBoostingClassifier` was used as the gradient-boosted tree stand-in (d). `xgboost`, `optuna`, `shap`, `torch`, `tensorflow`, and `pytest` are not installed here. Exact local implementations were used transparently: seeded random search (dev users only), exact 2⁵=32 coalition marginal Shapley, and pure-NumPy `EdgeMLP` (5-24-12-1, ReLU, sigmoid, wBCE, early stopping).

## 1. Inputs, Exclusions & Split Protocol

- **Exact 5 model inputs:** `['body_temp_c', 'ambient_temp_c', 'temp_rise_rate_c_per_min', 'heart_rate_bpm', 'hr_delta_bpm']`
- **Excluded columns:** `['record_id', 'timestamp', 'user_id', 'risk_category', 'vibration_motor_mode', 'display_message', 'gps_sos_triggered', 'gps_latitude', 'gps_longitude', 'gps_satellites', 'battery_voltage_v', 'battery_percent', 'is_charging', 'gps_speed_kmh', 'activity_state', 'hr_baseline_bpm']`
- **Primary target:** `1 if heat_stroke_risk_label >= 2 else 0` (positive rate dev: `29.33%`, test: `29.66%`)
- **Secondary target (comparison only):** original 4 classes `heat_stroke_risk_label` (`0..3`)
- **User-grouped split (seed `42`):** 20 development users (`3938` rows, 5-fold `GroupKFold`) | 5 held-out test users (`1062` rows, `['USER_10', 'USER_16', 'USER_17', 'USER_20', 'USER_21']`)
- **EdgeMLP final internal split (within dev users only):** 16 train / 4 val (`['USER_08', 'USER_09', 'USER_11', 'USER_24']`)
- **Scaler policy:** `StandardScaler` fit on training folds only (`models/scalers.json`).
- **Split artifact:** `data/processed/splits.json` (verified disjoint by `assert_no_user_leakage`).
- **Model selection rule (dev CV only):** max(F2 - 0.05*FPR); within 1 fold-to-fold std of top score prefer simplest model, then lowest Brier, smallest size, fastest latency. Top raw score: `logistic_regression` (`0.9943`, std `0.0035`); within 1 std: `['logistic_regression', 'random_forest', 'hist_gradient_boosting', 'edge_mlp']` -> **Selected: b) Logistic Regression**.

| Model | F2 - 0.05*FPR (CV) | ≤1 Std of Top | Complexity | Brier (CV) | Artifact Size | Latency/Row |
| --- | --- | --- | --- | --- | --- | --- |
| b) Logistic Regression | 0.9943 ± 0.0035 | Yes | 1 | 0.0041 | 1,506 B | 0.00015 ms |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | 0.9943 ± 0.0035 | Yes | 2 | 0.0041 | 15,099 B | 0.00018 ms |
| d) Gradient Boosting (`HistGradientBoosting`) | 0.9934 ± 0.0018 | Yes | 3 | 0.0038 | 522,580 B | 0.00358 ms |
| c) Random Forest (200 trees, depth 12) | 0.9917 ± 0.0042 | Yes | 4 | 0.0046 | 1,008,749 B | 0.00927 ms |

## 2. 5-Fold GroupKFold Cross-Validation Results (20 Dev Users, Mean ± Std)

| Model | Recall | Precision | F1 | PR-AUC | ROC-AUC | Brier | FPR (Total FP) | Summed CM [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a) Rule baseline (`body_temp_c >= 38.5`) | 0.9550 ± 0.0085 | 0.9760 ± 0.0078 | 0.9654 ± 0.0062 | 0.9453 ± 0.0102 | 0.9727 ± 0.0047 | 0.0201 ± 0.0034 | 0.0097 (27 FP) | [[2756, 27], [52, 1103]] |
| b) Logistic Regression | 0.9957 ± 0.0030 | 0.9899 ± 0.0075 | 0.9928 ± 0.0047 | 0.9996 ± 0.0003 | 0.9998 ± 0.0001 | 0.0041 ± 0.0014 | 0.0043 (12 FP) | [[2771, 12], [5, 1150]] |
| c) Random Forest (200 trees, depth 12) | 0.9913 ± 0.0061 | 0.9940 ± 0.0048 | 0.9926 ± 0.0020 | 0.9984 ± 0.0023 | 0.9995 ± 0.0005 | 0.0046 ± 0.0006 | 0.0025 (7 FP) | [[2776, 7], [10, 1145]] |
| d) Gradient Boosting (`HistGradientBoosting`) | 0.9939 ± 0.0025 | 0.9923 ± 0.0062 | 0.9931 ± 0.0028 | 0.9994 ± 0.0004 | 0.9998 ± 0.0002 | 0.0038 ± 0.0015 | 0.0032 (9 FP) | [[2774, 9], [7, 1148]] |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | 0.9974 ± 0.0024 | 0.9838 ± 0.0074 | 0.9906 ± 0.0049 | 0.9996 ± 0.0004 | 0.9998 ± 0.0002 | 0.0041 ± 0.0027 | 0.0068 (19 FP) | [[2764, 19], [3, 1152]] |

### Comparison vs. Rule Baseline (`body_temp_c >= 38.5`)

- On 5-fold CV, **b) Logistic Regression** vs. Rule baseline: Recall delta = `+0.0407`, F1 delta = `+0.0274`, FP delta = `-15` (12 vs 27 false alarms; 5 vs 52 missed elevated-risk events).
- **Honest assessment:** The learned models beat the single-threshold rule baseline (`body_temp_c >= 38.5`) by a **small margin in F1/accuracy** (because `body_temp_c` alone separates the synthetic classes strongly), though they reduce both false alarms and missed elevated-risk cases.

## 3. Single Final Evaluation on 5 Held-Out Test Users (Evaluated ONCE)

| Model | Recall | Precision | F1 | PR-AUC | ROC-AUC | Brier | FPR (FP) | CM [[TN,FP],[FN,TP]] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| a) Rule baseline (`body_temp_c >= 38.5`) | 0.9492 | 0.9934 | 0.9708 | 0.9580 | 0.9733 | 0.0169 | 0.0027 (2 FP) | [[745, 2], [16, 299]] |
| b) Logistic Regression | 0.9905 | 0.9968 | 0.9936 | 0.9999 | 1.0000 | 0.0035 | 0.0013 (1 FP) | [[746, 1], [3, 312]] |
| c) Random Forest (200 trees, depth 12) | 0.9841 | 0.9968 | 0.9904 | 0.9998 | 0.9999 | 0.0048 | 0.0013 (1 FP) | [[746, 1], [5, 310]] |
| d) Gradient Boosting (`HistGradientBoosting`) | 0.9841 | 0.9968 | 0.9904 | 0.9994 | 0.9997 | 0.0044 | 0.0013 (1 FP) | [[746, 1], [5, 310]] |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | 0.9968 | 0.9782 | 0.9874 | 0.9997 | 0.9999 | 0.0056 | 0.0094 (7 FP) | [[740, 7], [1, 314]] |

- Held-out delta (**b) Logistic Regression** vs Rule baseline): Recall `+0.0413`, F1 `+0.0229`, FP `-1`.

## 4. Near-100% Score & Leakage Investigation

- **Feature/exclusion overlap:** `[]`
- **User overlap (dev vs test / across folds):** `False`
- **Scaler fit on train only:** `True`
- **Why scores are near 100%:** `No target/actuator or user leakage is present. Near-100% scores occur because the synthetic dataset generates tightly separated class-conditioned clusters across all 5 physiological inputs.` Specifically, on the full dataset, `elevated_risk == 0` has `body_temp_c` max `38.97°C` (p95 `38.22°C`) while `elevated_risk == 1` has `body_temp_c` min `37.68°C` (p05 `38.51°C`). When combined with correlated synthetic draws for `ambient_temp_c`, `temp_rise_rate_c_per_min`, and `hr_delta_bpm`, linear and nonlinear models separate the two classes nearly perfectly. **High scores reflect synthetic data separability — NOT real-world accuracy.**

## 5. Selected Hyperparameters (Tuned on 20 Dev Users Only)

| Model | Trials | Best Dev-CV Params |
| --- | --- | --- |
| b) Logistic Regression | 12 | {'C': 1.0, 'class_weight': 'balanced'} |
| c) Random Forest (200 trees, depth 12) | 12 | {'n_estimators': 200, 'max_depth': 12, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'class_weight': None} |
| d) Gradient Boosting (`HistGradientBoosting`) | 12 | {'learning_rate': 0.08864264658380516, 'max_iter': 300, 'max_depth': 6, 'min_samples_leaf': 20, 'l2_regularization': 0.06781860446017514, 'class_weight': None} |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | 10 | {'hidden1': 24, 'hidden2': 12, 'learning_rate': 0.005244776469848395, 'weight_decay': 0.0005880932653897838, 'batch_size': 32, 'max_epochs': 200, 'patience': 20, 'pos_weight_scale': 1.5} |

- **Patent RF un-tuned reference** (`n_estimators=200, max_depth=12, min_samples_leaf=1, max_features='sqrt', class_weight='balanced'`): CV Recall `0.9913`, F1 `0.9914`, PR-AUC `0.9986`, Brier `0.0045`.
- **EdgeMLP (`5-24-12-1`) parameter count:** `457` trainable parameters (final checkpoint stopped at epoch `4`, val wBCE `0.01696`).

## 6. Calibration & `SFinal` Alert-Band Distribution (0.40 / 0.65 / 0.85)

| Model | Brier | ECE (10-bin) | [0, 0.40) | [0.40, 0.65) | [0.65, 0.85) | [0.85, 1.00] | <0.05 or >0.95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| b) Logistic Regression | 0.0041 | 0.0079 | 70.3% | 0.4% | 0.7% | 28.7% | 94.5% |
| c) Random Forest (200 trees, depth 12) | 0.0046 | 0.0086 | 70.4% | 0.8% | 0.7% | 28.1% | 94.0% |
| d) Gradient Boosting (`HistGradientBoosting`) | 0.0038 | 0.0033 | 70.5% | 0.1% | 0.2% | 29.1% | 99.1% |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | 0.0041 | 0.0055 | 70.1% | 0.4% | 0.3% | 29.2% | 97.2% |

> **Alert-band finding:** Almost all `SFinal` probabilities collapse near **0 or 1** (see `<0.05 or >0.95` column above), leaving the intermediate warning bands `[0.40, 0.65)` and `[0.65, 0.85)` nearly empty. That is a direct consequence of strongly separated synthetic clusters, so the patent's multi-tier alert thresholds (`0.40 / 0.65 / 0.85`) cannot be meaningfully validated on this dataset.

## 7. Permutation Importance & Exact 5-Feature Shapley (SHAP)

| Feature | Perm ΔF1 (logistic_regression) | Perm ΔRecall | Perm ΔPR-AUC | Exact Mean |φ| (logistic_regression) |
| --- | --- | --- | --- | --- |
| `body_temp_c` | 0.3069 ± 0.0218 | 0.3171 | 0.2148 | 0.2142 |
| `ambient_temp_c` | 0.0517 ± 0.0091 | 0.0829 | 0.0082 | 0.0615 |
| `temp_rise_rate_c_per_min` | 0.0454 ± 0.0060 | 0.0429 | 0.0101 | 0.0552 |
| `heart_rate_bpm` | 0.0107 ± 0.0046 | 0.0133 | 0.0010 | 0.0284 |
| `hr_delta_bpm` | 0.0378 ± 0.0065 | 0.0422 | 0.0063 | 0.0526 |

## 8. Per-User Results (5 Held-Out Test Users)

| Model | User | Rows | Pos | Recall | Precision | F1 | FPR (FP, FN) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| a) Rule baseline (`body_temp_c >= 38.5`) | `USER_10` | 195 | 66 | 0.9091 | 1.0000 | 0.9524 | 0.0000 (0 FP, 6 FN) |
| a) Rule baseline (`body_temp_c >= 38.5`) | `USER_16` | 222 | 62 | 0.9677 | 1.0000 | 0.9836 | 0.0000 (0 FP, 2 FN) |
| a) Rule baseline (`body_temp_c >= 38.5`) | `USER_17` | 211 | 72 | 0.9444 | 1.0000 | 0.9714 | 0.0000 (0 FP, 4 FN) |
| a) Rule baseline (`body_temp_c >= 38.5`) | `USER_20` | 211 | 50 | 0.9600 | 0.9796 | 0.9697 | 0.0062 (1 FP, 2 FN) |
| a) Rule baseline (`body_temp_c >= 38.5`) | `USER_21` | 223 | 65 | 0.9692 | 0.9844 | 0.9767 | 0.0063 (1 FP, 2 FN) |
| b) Logistic Regression | `USER_10` | 195 | 66 | 0.9848 | 1.0000 | 0.9924 | 0.0000 (0 FP, 1 FN) |
| b) Logistic Regression | `USER_16` | 222 | 62 | 1.0000 | 1.0000 | 1.0000 | 0.0000 (0 FP, 0 FN) |
| b) Logistic Regression | `USER_17` | 211 | 72 | 0.9861 | 1.0000 | 0.9930 | 0.0000 (0 FP, 1 FN) |
| b) Logistic Regression | `USER_20` | 211 | 50 | 1.0000 | 0.9804 | 0.9901 | 0.0062 (1 FP, 0 FN) |
| b) Logistic Regression | `USER_21` | 223 | 65 | 0.9846 | 1.0000 | 0.9922 | 0.0000 (0 FP, 1 FN) |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | `USER_10` | 195 | 66 | 1.0000 | 0.9706 | 0.9851 | 0.0155 (2 FP, 0 FN) |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | `USER_16` | 222 | 62 | 1.0000 | 0.9841 | 0.9920 | 0.0063 (1 FP, 0 FN) |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | `USER_17` | 211 | 72 | 0.9861 | 1.0000 | 0.9930 | 0.0000 (0 FP, 1 FN) |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | `USER_20` | 211 | 50 | 1.0000 | 0.9804 | 0.9901 | 0.0062 (1 FP, 0 FN) |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | `USER_21` | 223 | 65 | 1.0000 | 0.9559 | 0.9774 | 0.0190 (3 FP, 0 FN) |

## 9. Sensor Noise, Missing-Sensor & No-`body_temp_c` Ablations

| Perturbation | logistic_regression (Rec / F1 / FPR) | edge_mlp (Rec / F1 / FPR) |
| --- | --- | --- |
| Clean test | 0.9905 / 0.9936 / 0.0013 | 0.9968 / 0.9874 / 0.0094 |
| Body temp noise (±0.3°C) | 0.9810 / 0.9810 / 0.0080 | 0.9873 / 0.9704 / 0.0201 |
| Both temps noise (±0.3°C) | 0.9778 / 0.9778 / 0.0094 | 0.9873 / 0.9719 / 0.0187 |
| Body temp bias (-0.3°C) | 0.9714 / 0.9855 / 0.0000 | 0.9810 / 0.9904 / 0.0000 |
| HR + ΔHR noise (±5 bpm) | 0.9968 / 0.9937 / 0.0040 | 0.9968 / 0.9890 / 0.0080 |
| HR + ΔHR noise (±10 bpm) | 0.9873 / 0.9889 / 0.0040 | 0.9937 / 0.9781 / 0.0161 |
| Missing `body_temp_c` (train median) | 0.6698 / 0.8023 / 0.0000 | 0.7429 / 0.8525 / 0.0000 |
| Missing `ambient_temp_c` (train median) | 0.9556 / 0.9773 / 0.0000 | 0.9587 / 0.9773 / 0.0013 |
| Missing `temp_rise_rate_c_per_min` (train median) | 0.9524 / 0.9756 / 0.0000 | 0.9810 / 0.9904 / 0.0000 |
| Missing `heart_rate_bpm` (train median) | 0.9873 / 0.9920 / 0.0013 | 0.9937 / 0.9874 / 0.0080 |
| Missing `hr_delta_bpm` (train median) | 0.9714 / 0.9855 / 0.0000 | 0.9810 / 0.9856 / 0.0040 |

### Retrained Without `body_temp_c` (4 Features, 5-Fold GroupKFold)

| Model (4 features) | Recall | F1 | PR-AUC | Brier |
| --- | --- | --- | --- | --- |
| b) Logistic Regression | 0.9765 ± 0.0107 | 0.9595 ± 0.0042 | 0.9955 ± 0.0009 | 0.0170 |
| c) Random Forest (200 trees, depth 12) | 0.9540 ± 0.0128 | 0.9613 ± 0.0047 | 0.9934 ± 0.0014 | 0.0180 |
| d) Gradient Boosting (`HistGradientBoosting`) | 0.9505 ± 0.0097 | 0.9527 ± 0.0019 | 0.9930 ± 0.0012 | 0.0222 |
| e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE) | 0.9861 ± 0.0038 | 0.9574 ± 0.0056 | 0.9956 ± 0.0007 | 0.0190 |

## 10. Secondary 4-Class Target Comparison (Comparison Only)

| Model | CV Acc | CV Macro-F1 | CV HS Recall | Test Macro-F1 | Test HS Recall |
| --- | --- | --- | --- | --- | --- |
| b) Logistic Regression | 0.9749 ± 0.0062 | 0.9731 ± 0.0054 | 0.9779 ± 0.0165 | 0.9783 | 0.9833 |
| c) Random Forest (200 trees, depth 12) | 0.9789 ± 0.0053 | 0.9758 ± 0.0055 | 0.9730 ± 0.0191 | 0.9757 | 0.9667 |
| d) Gradient Boosting (`HistGradientBoosting`) | 0.9772 ± 0.0029 | 0.9743 ± 0.0018 | 0.9752 ± 0.0162 | 0.9807 | 0.9833 |

## 11. Skin Temperature Stand-In Failure Test (DO NOT Silently Substitute)

> **DO NOT substitute peripheral skin temperature for core body_temp_c without a validated skin-to-core estimator.**

| Simulated Skin−Core Offset | Recall | F1 | FPR | Missed (FN) | Brier |
| --- | --- | --- | --- | --- | --- |
| +0.0 °C | 0.9905 | 0.9936 | 0.0013 | 3 | 0.0035 |
| -1.5 °C | 0.6667 | 0.8000 | 0.0000 | 105 | 0.0808 |
| -2.5 °C | 0.4000 | 0.5714 | 0.0000 | 189 | 0.1651 |
| -3.0 °C | 0.3778 | 0.5484 | 0.0000 | 196 | 0.1814 |

**External unlabeled 10 km running check (`X-data1-1km.csv`, 700 rows, `skin_temp` only — NOT core temp):**

| Probe Input | Mean P(elevated) All | km 1 | km 10 | % Flagged ≥ 0.50 |
| --- | --- | --- | --- | --- |
| Raw `skin_temp` (**INVALID proxy**) | 0.0033 | 0.0000 | 0.0181 | 0.1% |
| Held `body_temp_c = 38.5 °C` (control) | 0.9214 | 0.7424 | 0.9900 | 97.0% |

## 12. INT8 Edge Model Export & Verification

- **Header exported:** `firmware/model_data.h` (`568` B raw INT8 weights+biases, `<10 kB`: `True`)
- **Calibration users:** 16 train users only (`0` test users)
- **Float32 vs. INT8 binary agreement (5 held-out test users):** `100.00%`
- **Mean / Max |p_float − p_int8|:** `0.00065` / `0.05083`
- **Float32 F1 / Recall vs INT8 F1 / Recall:** `0.9874 / 0.9968` vs `0.9874 / 0.9968`
- **TFLite Micro tensor arena (< 20 kB):** **`UNVERIFIED — TensorFlow Lite Micro & physical ESP32 not present in sandbox`**

## 13. Saved Artifacts & Diagnostic Figures

- [cv_model_comparison.png](figures/cv_model_comparison.png)
- [calibration_curve.png](figures/calibration_curve.png)
- [feature_importance_and_shap.png](figures/feature_importance_and_shap.png)
- [sfinal_alert_bands.png](figures/sfinal_alert_bands.png)
- [robustness_noise_missing.png](figures/robustness_noise_missing.png)
- [per_user_test_results.png](figures/per_user_test_results.png)
- Splits: `data/processed/splits.json`
- Scalers: `models/scalers.json`
- Active models: `models/logistic_regression.joblib`, `models/edge_mlp.json` *(unused candidate files not persisted)*
- Metrics JSON: `reports/metrics_summary.json`
- Edge export summary: `reports/edge_export_summary.json`

> **Reminder:** Synthetic dataset only — none of these metrics indicate real-world or clinical performance.
