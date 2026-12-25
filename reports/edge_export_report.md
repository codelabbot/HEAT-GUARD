# HeatGuard AI — Edge Export & INT8 Quantization Report

> **DISCLAIMER (Rule 3):** Quantization accuracy figures below come from the **synthetically generated** dataset and do **not** show real-world or medical performance.
>
> **TFLite / Tensor Arena Status (Rule 1):** `tensorflow`, `tflite_runtime`, and `ai_edge_litert` are **not installed** in this sandbox (`tensorflow_available=False`). Therefore:
> - No binary `.tflite` flatbuffer was generated in this sandbox.
> - **TFLite Micro tensor arena (< 20 kB target): `UNVERIFIED`** — must be measured via `interpreter->arena_used_bytes()` on the target ESP32 device after converting with TensorFlow locally.
> - A true post-training **INT8 affine quantized model** (`int8` weights/activations, `int32` biases) calibrated strictly on training-user data **was** exported to `firmware/model_data.h` and evaluated against float32 on the 5 held-out test users.

## 1. Size & Budget Summary

| Metric | Value | Requirement | Status |
| --- | --- | --- | --- |
| Model architecture | `5-24-12-1` (ReLU, sigmoid) | Edge MLP | PASS |
| Trainable parameters | `457` | Compact | PASS |
| Raw INT8 weights + INT32 biases | `568` bytes (`0.555` kB) | < 10 kB | `PASS` |
| Pure ANSI-C activation scratch | `36` bytes (`int8`) + `144` bytes (`int32`) | Minimal | PASS |
| TFLite Micro tensor arena | Not measured (no TF/ESP32) | < 20 kB | **UNVERIFIED** |
| Binary `.tflite` flatbuffer | Not emitted (no TensorFlow) | < 10 kB | **UNVERIFIED** |

## 2. Representative Dataset Verification

- Source: **16 internal training users only** (`['USER_01', 'USER_02', 'USER_03', 'USER_04', 'USER_05', 'USER_06', 'USER_07', 'USER_12', 'USER_13', 'USER_14', 'USER_15', 'USER_18', 'USER_19', 'USER_22', 'USER_23', 'USER_25']`)
- Overlap with 5 held-out test users (`['USER_10', 'USER_16', 'USER_17', 'USER_20', 'USER_21']`): **0 users**
- Samples used for calibration: `400`
- Scaling constants exported in `firmware/model_data.h`: `HG_SCALER_MEAN[5]`, `HG_SCALER_STD[5]`, `HG_TRAIN_MEDIANS[5]` (from training users only).

## 3. Float32 vs. INT8 Comparison on 5 Held-Out Test Users

| Metric | Float32 EdgeMLP | INT8 Quantized | Delta (INT8 − Float) |
| --- | --- | --- | --- |
| Recall | `0.9968` | `0.9968` | `+0.0000` |
| Precision | `0.9782` | `0.9782` | `+0.0000` |
| F1 | `0.9874` | `0.9874` | `+0.0000` |
| PR-AUC | `0.9997` | `0.9997` | `-0.0000` |
| ROC-AUC | `0.9999` | `0.9999` | `-0.0000` |
| Brier | `0.0056` | `0.0054` | `-0.0002` |

- **Binary prediction agreement (threshold 0.50):** `100.00%`
- **Mean abs probability diff |p_float − p_int8|:** `0.00065`
- **Max abs probability diff |p_float − p_int8|:** `0.05083`

## 4. Artifact
- [model_data.h](../firmware/model_data.h) — self-contained INT8 C header + `heatguard_edge_predict_int8()` + scaling constants.
- To emit a real `.tflite` flatbuffer on a machine with TensorFlow + Python 3.11, run `python -m ml.export --tflite` (requires `tensorflow` installed).
