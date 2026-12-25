# HeatGuard AI — Hardware-Capable Model Benchmark & Stress Report

> **CRITICAL DISCLAIMER (Rule 1):** SYNTHETIC DATASET ONLY — Scores below verify software and noise-robustness behavior on synthetic data, NOT real-world or clinical performance.
>
> **Selection Hygiene (Rule 3):** All candidates, augmentations, and multi-seed restarts were selected strictly on the **20 dev users** (5-fold `GroupKFold` / 16-train 4-val). The **5 held-out test users** (`USER_10, USER_16, USER_17, USER_20, USER_21`) were evaluated solely for the stress-test tables below.

## 1. Dev-CV Hardware Candidate Comparison (20 Dev Users)

| Candidate | Raw Size | HW Robust Score | Clean F1 | Mod Noise F1 | Heavy Noise F1 | Combined Worst F1 / Rec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny_logreg_clean` | `24 B` | `0.9784` | `0.9927` | `0.9790` | `0.9537` | `0.9721 / 0.9662` |
| `tiny_logreg_noise_aug` | `24 B` | `0.9788` | `0.9914` | `0.9782` | `0.9505` | `0.9739 / 0.9697` |
| `edge_mlp_16_8_noise_aug` | `316 B` | `0.9789` | `0.9918` | `0.9795` | `0.9529` | `0.9730 / 0.9671` |
| `edge_mlp_24_12_clean` | `568 B` | `0.9770` | `0.9901` | `0.9740` | `0.9505` | `0.9716 / 0.9636` |
| `edge_mlp_24_12_noise_aug` | `568 B` | `0.9792` | `0.9918` | `0.9795` | `0.9501` | `0.9735 / 0.9688` |
| `edge_mlp_24_12_robust_full` | `568 B` | `0.9794` | `0.9910` | `0.9774` | `0.9513` | `0.9744 / 0.9706` |

- **Selected best overall tiny model (CV):** `edge_mlp_24_12_robust_full`
- **Selected & exported EdgeMLP (`firmware/model_data.h`):** `edge_mlp_24_12_robust_full` (`568 B` raw INT8 weights+biases, host Python latency `0.00017 ms/row`)
- **Clean Test Float32 vs INT8 agreement:** `100.00%` (max diff `0.03285`)
- **TFLM tensor arena (< 20 kB):** `UNVERIFIED — TensorFlow Lite Micro & physical ESP32 not present in sandbox`

## 2. 14-Scenario Stress Test on 5 Held-Out Test Users

| Scenario | Clean EdgeMLP F1 / Rec | **Promoted Robust EdgeMLP INT8 F1 / Rec** | Tiny LogReg Robust F1 / Rec | INT8 Agree % |
| --- | ---: | ---: | ---: | ---: |
| `clean` | `0.9874 / 0.9968` | **`0.9921 / 0.9968`** | `0.9936 / 0.9905` | `100.00%` |
| `light_noise` | `0.9859 / 0.9968` | **`0.9843 / 0.9968`** | `0.9905 / 0.9905` | `100.00%` |
| `moderate_noise` | `0.9795 / 0.9873` | **`0.9827 / 0.9905`** | `0.9856 / 0.9810` | `100.00%` |
| `heavy_noise` | `0.9331 / 0.9524` | **`0.9385 / 0.9683`** | `0.9464 / 0.9524` | `99.81%` |
| `combined_worst_case` | `0.9683 / 0.9683` | **`0.9795 / 0.9841`** | `0.9840 / 0.9778` | `99.91%` |
| `ppg_motion_burst_spikes` | `0.9637 / 0.9683` | **`0.9625 / 0.9778`** | `0.9730 / 0.9714` | `100.00%` |
| `body_temp_bias_minus_0_5c` | `0.9839 / 0.9683` | **`0.9839 / 0.9683`** | `0.9739 / 0.9492` | `99.91%` |
| `body_temp_bias_plus_0_5c` | `0.9265 / 1.0000` | **`0.9361 / 1.0000`** | `0.9589 / 1.0000` | `100.00%` |
| `ambient_bias_plus_2_0c` | `0.9736 / 0.9968` | **`0.9692 / 1.0000`** | `0.9905 / 0.9968` | `100.00%` |
| `missing_ambient_temp` | `0.9758 / 0.9587` | **`0.9822 / 0.9651`** | `0.9723 / 0.9460` | `100.00%` |
| `missing_temp_rise_rate` | `0.9888 / 0.9778` | **`0.9920 / 0.9841`** | `0.9806 / 0.9619` | `100.00%` |
| `missing_heart_rate` | `0.9874 / 0.9937` | **`0.9921 / 0.9968`** | `0.9921 / 0.9905` | `99.91%` |
| `missing_hr_delta` | `0.9856 / 0.9810` | **`0.9807 / 0.9683`** | `0.9707 / 0.9460` | `99.81%` |
| `missing_body_temp_critical` | `0.8525 / 0.7429` | **`0.9194 / 0.8508`** | `0.8566 / 0.7492` | `99.91%` |

## 3. Monotonicity Check (INT8 Body Temp Sweep 36.5 → 41.0 °C)

- **Monotonic non-decreasing:** `True`
- **INT8 probabilities:** `[0.003, 0.0079, 0.0416, 0.2757, 0.8734, 0.9899, 0.9973, 0.9992, 0.9998, 0.9999]`

> **Hardware note:** Missing `body_temp_c` drops recall severely across ALL models — never deploy without a calibrated `MAX30205` skin-to-core estimator.
