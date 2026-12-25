# HeatGuard AI — Data Audit Report

> **IMPORTANT DISCLAIMER (Rule 3):** This dataset shows strong evidence of being **synthetically generated, not clinically measured**. All metrics, correlations, single-feature scores, and rule diagnostics in this report **do not demonstrate real-world or medical performance**.
>
> **Patent Alignment Note:** `docs/patient_application_base_.pdf` was not yet provided in the project workspace during this audit. Patent-to-dataset traceability will be recorded in `docs/traceability.md` once the patent specification PDF is supplied.

- **Source file:** `data/raw/heat_stroke_band__GOOD_dataset.xlsx`
- **Rows / Columns:** `5000` rows × `22` columns
- **Unique users:** `25`
- **Timestamp span:** `2026-05-01 07:02:00` to `2026-05-29 01:33:00`
- **Random seed:** `42`
- **Python runtime used:** `3.13.5` *(target in Rule 4 is Python 3.11)*
- **Overall validation status (ERROR checks):** `PASS`

## 1. Schema, Types, Missing Values, Duplicates & Identity Checks

| Check | Severity | Status | Detail |
| --- | --- | --- | --- |
| exact_schema_columns | ERROR | PASS | Expected 22 cols; got 22. |
| expected_row_count | ERROR | PASS | Expected 5000 rows; got 5000. |
| expected_user_count | ERROR | PASS | Expected 25 unique users; got 25. |
| no_missing_values | ERROR | PASS | No missing/blank values found. |
| no_duplicate_rows | ERROR | PASS | Duplicate full rows: 0. |
| unique_contiguous_record_id | ERROR | PASS | Duplicate record_id: 0; range: [1, 5000]. |
| timestamp_parseable_and_monotonic | ERROR | PASS | Raw dtype=str; unparseable=0; monotonic=True. |
| numeric_dtypes | ERROR | PASS | All numeric columns match expected types. |
| valid_categories | ERROR | PASS | All categorical columns contain only allowed values. |
| numeric_ranges_within_bounds | ERROR | PASS | All numeric columns within configured bounds. |
| hr_delta_identity | ERROR | PASS | max |heart_rate_bpm - hr_baseline_bpm - hr_delta_bpm| = 0.00000000 (mismatches > 1e-06: 0). |
| constant_hr_baseline_per_user | ERROR | PASS | Max distinct hr_baseline_bpm values per user: 1. |
| exact_label_actuator_mapping | ERROR | PASS | Observed 4 unique label-actuator tuples (exact 1-to-1: True). Must exclude actuator columns from ML inputs. |
| class_summary_sheet_matches_data | ERROR | PASS | Class_Summary matches recomputed Sensor_Dataset statistics. |
| data_dictionary_covers_all_columns | ERROR | PASS | Dictionary entries: 22; dataset columns: 22. |
| synthetic_data_warning | WARNING | PASS | Dataset shows strong synthetic i.i.d. generation signatures (consec same user=4.14% vs 4.00% random; consec same label=31.47% vs 31.54% i.i.d.). |

- **Missing / blank values:** `0` columns affected (`{}`).
- **Duplicate full rows:** `0`; duplicate `record_id`: `0`.
- **`hr_delta_bpm == heart_rate_bpm - hr_baseline_bpm`:** max abs error = `0.00000000`, mismatches > `1e-06` = `0`.

## 2. Observed Ranges vs. Configured Bounds

| Column | Config Bounds | Observed Min–Max | Mean | Std | Below | Above | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `body_temp_c` | 35.0 – 43.0 | 35.66 – 42.02 | 37.94 | 1.33 | 0 | 0 | PASS |
| `ambient_temp_c` | 15.0 – 55.0 | 18 – 50 | 34.27 | 6.259 | 0 | 0 | PASS |
| `temp_rise_rate_c_per_min` | -0.2 – 0.5 | -0.05 – 0.296 | 0.05738 | 0.0638 | 0 | 0 | PASS |
| `heart_rate_bpm` | 40.0 – 220.0 | 48.2 – 202.2 | 108.9 | 30.12 | 0 | 0 | PASS |
| `hr_baseline_bpm` | 45.0 – 100.0 | 58 – 75 | 67.26 | 5.257 | 0 | 0 | PASS |
| `hr_delta_bpm` | -30.0 – 160.0 | -14.8 – 136.4 | 41.6 | 29.7 | 0 | 0 | PASS |
| `gps_latitude` | -90.0 – 90.0 | 22.49 – 22.65 | 22.57 | 0.04586 | 0 | 0 | PASS |
| `gps_longitude` | -180.0 – 180.0 | 88.28 – 88.44 | 88.36 | 0.04611 | 0 | 0 | PASS |
| `gps_speed_kmh` | 0.0 – 30.0 | 0 – 15.06 | 2.389 | 2.338 | 0 | 0 | PASS |
| `gps_satellites` | 4.0 – 11.0 | 4 – 11 | 7.5 | 2.275 | 0 | 0 | PASS |
| `battery_voltage_v` | 3.25 – 4.2 | 3.36 – 4.2 | 3.791 | 0.2366 | 0 | 0 | PASS |
| `battery_percent` | 0.0 – 100.0 | 10 – 100 | 54.54 | 26.28 | 0 | 0 | PASS |
| `is_charging` | 0.0 – 1.0 | 0 – 1 | 0.0876 | 0.2827 | 0 | 0 | PASS |
| `heat_stroke_risk_label` | 0.0 – 3.0 | 0 – 3 | 0.9542 | 1.046 | 0 | 0 | PASS |
| `gps_sos_triggered` | 0.0 – 1.0 | 0 – 1 | 0.1156 | 0.3197 | 0 | 0 | PASS |

### Data Dictionary vs. Observed Data Discrepancies

| Column | `Data_Dictionary` Claim | Observed in `Sensor_Dataset` |
| --- | --- | --- |
| `timestamp` | Datetime | Stored in Excel as str string values |
| `battery_voltage_v` | 3.25V–4.20V | 3.36V–4.20V |
| `battery_percent` | 0–100% | 10–100% |

## 3. Class Balance & `Class_Summary` Sheet Verification

| Label | Category | Calc Count (%) | Sheet Count | Mean Body Temp (°C) | Mean Ambient (°C) | Mean HR (BPM) | Mean HR Delta (BPM) | Mean Speed (km/h) | Sheet Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | `Normal` | 2277 (45.54%) | 2277 | 36.84 | 28.99 | 85.46 | 18.21 | 2.50 | PASS |
| 1 | `Caution` | 1253 (25.06%) | 1253 | 37.89 | 35.47 | 109.60 | 42.24 | 3.30 | PASS |
| 2 | `Heat_Exhaustion` | 892 (17.84%) | 892 | 39.09 | 40.22 | 134.96 | 67.89 | 1.90 | PASS |
| 3 | `Heat_Stroke` | 578 (11.56%) | 578 | 40.63 | 43.27 | 159.17 | 91.79 | 0.72 | PASS |

### Label-to-Actuator Exact Leakage Check

| Label | `risk_category` | `vibration_motor_mode` | `display_message` | `gps_sos_triggered` | Count |
| --- | --- | --- | --- | --- | --- |
| 0 | `Normal` | `OFF` | `SAFE` | 0 | 2277 |
| 1 | `Caution` | `PULSE_LOW` | `HYDRATE` | 0 | 1253 |
| 2 | `Heat_Exhaustion` | `PULSE_HIGH` | `REST_SHADE` | 0 | 892 |
| 3 | `Heat_Stroke` | `CONTINUOUS_SOS` | `SOS_HEAT_STROKE` | 1 | 578 |

All three actuator columns (`vibration_motor_mode`, `display_message`, `gps_sos_triggered`) and `risk_category` map **1-to-1** onto `heat_stroke_risk_label` and must **never** be used as model inputs.

## 4. Per-User Time-Gap Analysis & Sequence-Modeling Decision

> **Modeling Constraint:** **Do NOT build sequence models or "risk in the next 10 minutes" labels from these readings.** Consecutive readings for the same user are irregular and far apart.

| Series | Min (min) | Median (min) | Max (min) |
| --- | --- | --- | --- |
| Global consecutive row delta (all users mixed) | 4.0 | 8.0 | 12.0 |
| Per-user consecutive delta (n = 4975) | 4.0 | 138.0 | 1621.0 |

- **Per-user gap percentiles (minutes):** p10=`24.0`, p25=`59.0`, median=`138.0`, mean=`198.9`, std=`195.5`, p75=`271.0`, p90=`456.0`, p95=`598.0`, max=`1621.0`.
- **Gaps ≤ 10 min:** `179` / `4975` (`3.60%`).
- **Gaps ≤ 15 min:** `286` / `4975` (`5.75%`).
- **Gaps > 60 min:** `3711` / `4975` (`74.59%`).
- **Gaps > 180 min (3 hours):** `2012` / `4975` (`40.44%`).
- **`temp_rise_rate_c_per_min` vs. actual per-user `Δbody_temp_c / Δt`:** median abs err = `0.0456 °C/min`, mean abs err = `0.0652 °C/min`, max abs err = `0.7335 °C/min`, Pearson r = `0.3252`, within `0.01 °C/min`: `664` / `4975` (`13.35%`). This confirms `temp_rise_rate_c_per_min` was generated independently rather than computed from a sliding window on this table.

#### Per-User Gap Summary (Top 5 Shortest and Longest Median Gaps)

| User | Gaps | Min | Median | Mean | p95 | Max | ≤10 min | >60 min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `USER_21` | 222 | 4.0 | 109.0 | 179.1 | 522.0 | 1034.0 | 9.0% | 68.5% |
| `USER_15` | 215 | 5.0 | 118.0 | 183.9 | 570.5 | 888.0 | 4.2% | 75.8% |
| `USER_20` | 210 | 6.0 | 120.5 | 188.5 | 577.1 | 937.0 | 2.4% | 76.7% |
| `USER_16` | 221 | 7.0 | 124.0 | 174.6 | 544.0 | 1348.0 | 1.8% | 74.2% |
| `USER_04` | 205 | 5.0 | 126.0 | 193.6 | 577.8 | 1144.0 | 4.4% | 72.2% |
| `USER_05` | 186 | 5.0 | 148.0 | 214.9 | 658.5 | 936.0 | 3.8% | 77.4% |
| `USER_19` | 194 | 4.0 | 148.0 | 203.4 | 621.0 | 810.0 | 3.6% | 78.4% |
| `USER_01` | 183 | 4.0 | 155.0 | 217.2 | 626.7 | 1261.0 | 3.8% | 73.8% |
| `USER_11` | 163 | 7.0 | 156.0 | 244.5 | 738.2 | 1240.0 | 1.8% | 77.3% |
| `USER_25` | 180 | 7.0 | 166.0 | 221.1 | 641.0 | 1138.0 | 2.2% | 81.7% |

## 5. Synthetic-Data & Plausibility Diagnostics

| Diagnostic | Observed Value | Interpretation |
| --- | --- | --- |
| Consecutive rows same `user_id` | 207 (4.14%) | Uniform random expected: 4.00% |
| Consecutive rows same label | 1573 (31.47%) | i.i.d. random expected: 31.54% |
| Hourly mean `ambient_temp_c` range | 33.66°C (hr 00) – 35.15°C (hr 16) | Nearly flat — no diurnal heating/cooling cycle |
| `Heat_Stroke` rows during 00:00–05:59 | 139 / 578 | High overnight prevalence inconsistent with typical outdoor heat |
| `Heat_Stroke` counts by activity | {'Resting': 206, 'Outdoor_Work': 203, 'Running': 95, 'Walking': 74} | `Resting` has the highest Heat_Stroke count |
| `is_charging == 1` by activity | {'Resting': 172, 'Walking': 144, 'Outdoor_Work': 73, 'Running': 49} | 34 occur during `Heat_Stroke` |
| `Resting` with `gps_speed_kmh > 1.0` | 137 | Physically inconsistent speed/activity pairs |
| `Running` with `gps_speed_kmh < 2.0` | 214 | Physically inconsistent speed/activity pairs |
| `hr_delta_bpm < 0` | 222 | HR below assigned resting baseline |
| `body_temp_c < 36.0 °C` | 25 | Possible sensor/Gaussian tail artifact |
| Hard clipping (`ambient_temp_c`, `temp_rise_rate`) | 18°C: 2, 50°C: 3, -0.05°C/min: 4 | Boundary clipping in generator |
| GPS latitude std vs. uniform | 0.04586 vs 0.04616 | [22.492662, 22.652575] |
| GPS longitude std vs. uniform | 0.04611 vs 0.04618 | [88.283901, 88.443890] |
| `battery_percent` std vs. uniform | 26.281 vs 25.981 | Matches Uniform[10, 100] |
| `gps_satellites` distribution | {4: 614, 5: 640, 6: 589, 7: 654, 8: 622, 9: 644, 10: 647, 11: 590} | Approximately uniform across 4–11 |

## 6. Single-Feature Predictiveness (Leak-Free 5-Fold CV)

Each feature is evaluated alone with a shallow Decision Tree (`max_depth=3`) and Logistic Regression under 5-fold `GroupKFold` (grouped by `user_id`) and 5-fold `StratifiedKFold`. Telemetry columns are included solely as noise controls.

| Feature | Role | GKF Tree Acc | GKF Tree Macro-F1 | GKF Tree HS Recall | GKF LR Macro-F1 | SKF Tree Macro-F1 | Spearman r | ANOVA F | Mutual Info |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `body_temp_c` | ML_Numeric | 0.9256 | 0.9256 | 0.9550 | 0.9225 | 0.9240 | +0.9300 | 19509.3 | 1.0805 |
| `hr_delta_bpm` | ML_Numeric | 0.7660 | 0.7389 | 0.6817 | 0.7246 | 0.7378 | +0.8512 | 5067.8 | 0.7054 |
| `temp_rise_rate_c_per_min` | ML_Numeric | 0.7580 | 0.7181 | 0.6280 | 0.7235 | 0.7218 | +0.8624 | 6296.2 | 0.7006 |
| `heart_rate_bpm` | ML_Numeric | 0.7458 | 0.7174 | 0.7197 | 0.7016 | 0.7155 | +0.8396 | 4536.9 | 0.6637 |
| `ambient_temp_c` | ML_Numeric | 0.7114 | 0.6485 | 0.5277 | 0.6515 | 0.6583 | +0.8633 | 4592.1 | 0.6457 |
| `gps_speed_kmh` | ML_Numeric | 0.5146 | 0.4197 | 0.3685 | 0.1549 | 0.3630 | -0.0749 | 198.0 | 0.2709 |
| `activity_state` | ML_Categorical | 0.5084 | 0.2829 | 0.0000 | 0.2829 | 0.2829 | N/A | N/A | 0.0938 |
| `gps_latitude` | Telemetry_Control | 0.4502 | 0.1623 | 0.0035 | 0.1565 | 0.1562 | +0.0330 | 2.5 | 0.0000 |
| `battery_voltage_v` | Telemetry_Control | 0.4538 | 0.1613 | 0.0000 | 0.1565 | 0.1595 | +0.0086 | 0.6 | 0.0049 |
| `hr_baseline_bpm` | ML_Numeric | 0.4554 | 0.1565 | 0.0000 | 0.1565 | 0.1565 | -0.0004 | 0.7 | 0.0000 |
| `is_charging` | Telemetry_Control | 0.4554 | 0.1565 | 0.0000 | 0.1565 | 0.1565 | -0.1162 | 31.3 | 0.0114 |
| `gps_satellites` | Telemetry_Control | 0.4554 | 0.1565 | 0.0000 | 0.1565 | 0.1565 | +0.0269 | 1.4 | 0.0092 |
| `battery_percent` | Telemetry_Control | 0.4534 | 0.1564 | 0.0000 | 0.1565 | 0.1605 | +0.0079 | 0.6 | 0.0000 |
| `gps_longitude` | Telemetry_Control | 0.4520 | 0.1563 | 0.0000 | 0.1565 | 0.1573 | -0.0130 | 2.0 | 0.0061 |

## 7. Rule-Generated Label Probe & Class Separability

Multi-feature shallow models on allowed ML inputs (`ml_numeric_features` + `activity_state`, excluding metadata, telemetry, and actuator columns) under 5-fold `GroupKFold`:

| Model | GKF Accuracy | GKF Macro-F1 | GKF Heat_Stroke Recall |
| --- | --- | --- | --- |
| DecisionTree (depth=2) | 0.8180 | 0.6341 | 0.0000 |
| DecisionTree (depth=3) | 0.9392 | 0.9353 | 0.9550 |
| DecisionTree (depth=4) | 0.9440 | 0.9378 | 0.9550 |
| LogisticRegression (linear) | 0.9800 | 0.9785 | 0.9792 |

### Class Ranges & Adjacent-Class Overlap

| Feature | Class 0 (Normal) | Class 1 (Caution) | Class 2 (Heat_Exh.) | Class 3 (Heat_Stroke) | C2 p95 < C3 p05 |
| --- | --- | --- | --- | --- | --- |
| `body_temp_c` | 35.66–37.99 | 36.83–38.97 | 37.68–40.29 | 39.32–42.02 | True |
| `ambient_temp_c` | 18.00–41.61 | 22.10–44.98 | 31.77–48.64 | 35.63–50.00 | False |
| `temp_rise_rate_c_per_min` | -0.05–0.10 | -0.04–0.13 | 0.01–0.23 | 0.03–0.30 | False |
| `heart_rate_bpm` | 48.20–168.00 | 64.70–151.20 | 86.70–181.40 | 108.70–202.20 | False |
| `hr_delta_bpm` | -14.80–93.00 | 5.70–79.50 | 24.70–106.40 | 46.70–136.40 | False |

### Single-Threshold Heat_Stroke (`label == 3`) Rules

| Rule | Pred Pos | TP | FP | FN | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| `body_temp_c >= 39.5` | 717 | 574 | 143 | 4 | 0.8006 | 0.9931 |
| `body_temp_c >= 39.8` | 606 | 560 | 46 | 18 | 0.9241 | 0.9689 |
| `body_temp_c >= 40.0` | 549 | 537 | 12 | 41 | 0.9781 | 0.9291 |
| `temp_rise_rate_c_per_min >= 0.12` | 837 | 506 | 331 | 72 | 0.6045 | 0.8754 |
| `temp_rise_rate_c_per_min >= 0.15` | 529 | 414 | 115 | 164 | 0.7826 | 0.7163 |
| `ambient_temp_c >= 40.0` | 1085 | 519 | 566 | 59 | 0.4783 | 0.8979 |
| `hr_delta_bpm >= 75.0` | 787 | 508 | 279 | 70 | 0.6455 | 0.8789 |
| `heart_rate_bpm >= 145.0` | 692 | 473 | 219 | 105 | 0.6835 | 0.8183 |

- body_temp_c >= 40.0 captures 537 of 578 Heat_Stroke rows with 12 non-Heat_Stroke rows above 40.0 °C.
- **Boundary check:** `body_temp_c >= 40.0` with label < 3 = `12` rows; `body_temp_c < 39.0` with label == 3 = `0` rows.
- **Interpretation:** Class ranges overlap between adjacent classes rather than cutting at one exact deterministic step threshold, **yet** each class has tightly separated Gaussian-like clusters across `body_temp_c`, `ambient_temp_c`, `temp_rise_rate_c_per_min`, and `hr_delta_bpm` simultaneously. This is consistent with **class-conditioned synthetic generation** (sample class label first, then draw each sensor value from class-specific distributions with additive noise) rather than a single hard `if/else` labeling rule — and it explains why even single features achieve very high CV scores.

### Fitted Depth-3 Decision Tree (All Allowed ML Features, Full Data — Inspection Only)

```text
|--- num__body_temp_c <= 37.455
|   |--- num__temp_rise_rate_c_per_min <= 0.049
|   |   |--- num__ambient_temp_c <= 35.165
|   |   |   |--- class: 0
|   |   |--- num__ambient_temp_c >  35.165
|   |   |   |--- class: 0
|   |--- num__temp_rise_rate_c_per_min >  0.049
|   |   |--- num__hr_delta_bpm <= 28.800
|   |   |   |--- class: 0
|   |   |--- num__hr_delta_bpm >  28.800
|   |   |   |--- class: 1
|--- num__body_temp_c >  37.455
|   |--- num__body_temp_c <= 38.425
|   |   |--- num__ambient_temp_c <= 29.245
|   |   |   |--- class: 0
|   |   |--- num__ambient_temp_c >  29.245
|   |   |   |--- class: 1
|   |--- num__body_temp_c >  38.425
|   |   |--- num__body_temp_c <= 39.915
|   |   |   |--- class: 2
|   |   |--- num__body_temp_c >  39.915
|   |   |   |--- class: 3
```

## 8. Generated Diagnostic Figures

- [class_balance.png](figures/class_balance.png)
- [feature_distributions_by_class.png](figures/feature_distributions_by_class.png)
- [correlation_heatmap.png](figures/correlation_heatmap.png)
- [per_user_counts.png](figures/per_user_counts.png)
- [user_time_gaps.png](figures/user_time_gaps.png)
- [single_feature_predictiveness.png](figures/single_feature_predictiveness.png)

> **Reminder:** Do not report any metrics in this audit as evidence of real-world or clinical heat-stroke detection capability.
