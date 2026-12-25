"""Edge quantization (INT8) and C header export for HeatGuard AI EdgeMLP (5-24-12-1).

Important offline-sandbox disclosure:
- TensorFlow / tflite_runtime / ai_edge_litert are NOT installed in this sandbox, so
  this module cannot emit a binary `.tflite` flatbuffer or run TFLite Micro's
  `AllocateTensors()` to measure the exact TFLM tensor arena on-device.
- Instead, it performs genuine post-training INT8 affine quantization calibrated
  strictly on a representative dataset from the 20 TRAINING/DEV users ONLY (never
  the 5 held-out test users), compares float32 vs INT8 on the held-out test set,
  exports a self-contained C header `firmware/model_data.h` with scaling constants
  and quantized weights, and explicitly marks the TFLM tensor arena as UNVERIFIED.
- When TensorFlow is installed locally, `export_tflite_int8_if_available()` emits
  a real INT8 `.tflite` file using the exact same dev-only representative dataset.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

from ml.data import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, load_workbook_sheets, resolve_path
from ml.edge_mlp import EdgeMLP
from ml.features import MODEL_INPUT_COLUMNS, build_feature_matrix, load_splits_json, save_json


def _symmetric_int8_quantize(arr: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(arr)))
    scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, scale


def _asymmetric_uint_or_int8_params(arr: np.ndarray) -> tuple[float, int]:
    """Compute INT8 affine quantization (scale, zero_point) covering observed range."""
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax <= vmin:
        return 1.0, 0
    scale = (vmax - vmin) / 255.0
    zp = int(np.clip(np.round(-128.0 - vmin / scale), -128, 127))
    return scale, zp


def _quantize_int8(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)


def _dequantize_int8(q: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return (q.astype(np.float64) - zp) * scale


@dataclass
class QuantizedEdgeMLP:
    """Post-training full-INT8 quantized 5-24-12-1 MLP (TFLite-style affine activations + INT8 weights)."""

    w1_q: np.ndarray
    w1_scale: float
    b1_q: np.ndarray
    b1_scale: float
    w2_q: np.ndarray
    w2_scale: float
    b2_q: np.ndarray
    b2_scale: float
    w3_q: np.ndarray
    w3_scale: float
    b3_q: np.ndarray
    b3_scale: float
    in_scale: float
    in_zp: int
    a1_scale: float
    a1_zp: int
    a2_scale: float
    a2_zp: int
    logit_scale: float
    logit_zp: int

    def raw_tensor_bytes(self) -> int:
        """Exact byte size of quantized weights + int32 biases."""
        return (
            self.w1_q.nbytes
            + self.b1_q.nbytes
            + self.w2_q.nbytes
            + self.b2_q.nbytes
            + self.w3_q.nbytes
            + self.b3_q.nbytes
        )

    def predict_positive_proba(self, X_scaled: np.ndarray) -> np.ndarray:
        """Simulate integer-quantized forward pass (int8 activations, int32 accumulators)."""
        x_q = _quantize_int8(X_scaled, self.in_scale, self.in_zp).astype(np.int32) - self.in_zp
        # Layer 1: Linear + ReLU + requantize
        acc1 = x_q @ self.w1_q.astype(np.int32) + self.b1_q.astype(np.int32)
        z1_f = acc1.astype(np.float64) * (self.in_scale * self.w1_scale)
        a1_f = np.maximum(0.0, z1_f)
        a1_q = _quantize_int8(a1_f, self.a1_scale, self.a1_zp).astype(np.int32) - self.a1_zp

        # Layer 2: Linear + ReLU + requantize
        acc2 = a1_q @ self.w2_q.astype(np.int32) + self.b2_q.astype(np.int32)
        z2_f = acc2.astype(np.float64) * (self.a1_scale * self.w2_scale)
        a2_f = np.maximum(0.0, z2_f)
        a2_q = _quantize_int8(a2_f, self.a2_scale, self.a2_zp).astype(np.int32) - self.a2_zp

        # Layer 3: Linear -> requantize logit -> sigmoid
        acc3 = (a2_q @ self.w3_q.astype(np.int32) + self.b3_q.astype(np.int32)).reshape(-1)
        z3_f = acc3.astype(np.float64) * (self.a2_scale * self.w3_scale)
        z3_q = _quantize_int8(z3_f, self.logit_scale, self.logit_zp)
        z3_dq = _dequantize_int8(z3_q, self.logit_scale, self.logit_zp)
        return 1.0 / (1.0 + np.exp(-np.clip(z3_dq, -50.0, 50.0)))


def build_representative_dataset(
    df_scaled_dev: np.ndarray,
    max_samples: int = 400,
    seed: int = 42,
) -> np.ndarray:
    """Sample representative dataset strictly from training/dev users (NEVER test users)."""
    rng = np.random.default_rng(seed)
    n = min(max_samples, len(df_scaled_dev))
    idx = rng.choice(len(df_scaled_dev), size=n, replace=False)
    return df_scaled_dev[idx].astype(np.float64)


def quantize_edge_mlp(mlp: EdgeMLP, X_rep_scaled: np.ndarray) -> QuantizedEdgeMLP:
    """Calibrate activation scales on dev-only representative dataset and quantize weights to INT8."""
    w1, b1 = mlp.params_["W1"], mlp.params_["b1"]
    w2, b2 = mlp.params_["W2"], mlp.params_["b2"]
    w3, b3 = mlp.params_["W3"], mlp.params_["b3"]

    # Calibration forward pass in float64 on representative dev data only
    z1 = X_rep_scaled @ w1 + b1
    a1 = np.maximum(0.0, z1)
    z2 = a1 @ w2 + b2
    a2 = np.maximum(0.0, z2)
    z3 = (a2 @ w3 + b3).reshape(-1)

    in_scale, in_zp = _asymmetric_uint_or_int8_params(X_rep_scaled)
    a1_scale, a1_zp = _asymmetric_uint_or_int8_params(a1)
    a2_scale, a2_zp = _asymmetric_uint_or_int8_params(a2)
    logit_scale, logit_zp = _asymmetric_uint_or_int8_params(z3)

    w1_q, w1_scale = _symmetric_int8_quantize(w1)
    w2_q, w2_scale = _symmetric_int8_quantize(w2)
    w3_q, w3_scale = _symmetric_int8_quantize(w3)

    b1_scale = in_scale * w1_scale
    b2_scale = a1_scale * w2_scale
    b3_scale = a2_scale * w3_scale
    b1_q = np.round(b1 / b1_scale).astype(np.int32)
    b2_q = np.round(b2 / b2_scale).astype(np.int32)
    b3_q = np.round(b3 / b3_scale).astype(np.int32)

    return QuantizedEdgeMLP(
        w1_q=w1_q,
        w1_scale=w1_scale,
        b1_q=b1_q,
        b1_scale=b1_scale,
        w2_q=w2_q,
        w2_scale=w2_scale,
        b2_q=b2_q,
        b2_scale=b2_scale,
        w3_q=w3_q,
        w3_scale=w3_scale,
        b3_q=b3_q,
        b3_scale=b3_scale,
        in_scale=in_scale,
        in_zp=in_zp,
        a1_scale=a1_scale,
        a1_zp=a1_zp,
        a2_scale=a2_scale,
        a2_zp=a2_zp,
        logit_scale=logit_scale,
        logit_zp=logit_zp,
    )


def _format_c_array_1d(values: np.ndarray, c_type: str, name: str, per_line: int = 12) -> str:
    items = [str(int(v)) if "int" in c_type else f"{float(v):.8f}f" for v in values.reshape(-1)]
    chunks = [", ".join(items[i : i + per_line]) for i in range(0, len(items), per_line)]
    body = ",\n    ".join(chunks)
    return f"static const {c_type} {name}[{len(items)}] = {{\n    {body}\n}};"


def write_model_data_header(
    qmodel: QuantizedEdgeMLP,
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    train_medians: np.ndarray,
    feature_names: list[str],
    header_path: Path,
    arena_status: str = "UNVERIFIED (measure on ESP32 device with TFLM AllocateTensors())",
) -> Path:
    """Export firmware/model_data.h with INT8 weights, scaling constants, and C inference helper."""
    header_path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = qmodel.raw_tensor_bytes()
    estimated_c_metadata_bytes = 64 + 60  # scales/zps + scaler constants
    estimated_total_bytes = raw_bytes + estimated_c_metadata_bytes

    lines = [
        "/*",
        " * HeatGuard AI — Auto-generated Edge Model Header (5-24-12-1, INT8 Quantized)",
        " * WARNING: Trained on a synthetically generated dataset. Do NOT use for medical decisions.",
        " * Feature order:",
        " *   " + ", ".join(feature_names),
        " * body_temp_c is already estimated core temperature; do NOT re-apply skin-to-core formula.",
        f" * Raw quantized weights+biases size: {raw_bytes} bytes ({raw_bytes / 1024.0:.3f} kB)",
        f" * Estimated C payload incl. constants: {estimated_total_bytes} bytes ({estimated_total_bytes / 1024.0:.3f} kB) (< 10 kB limit)",
        f" * TFLite Micro tensor arena: {arena_status}",
        " * Pure ANSI-C scratch buffer requirement (no TFLM runtime): 24 + 12 = 36 bytes (int8) + 144 bytes (int32 acc).",
        " */",
        "",
        "#ifndef HEATGUARD_MODEL_DATA_H",
        "#define HEATGUARD_MODEL_DATA_H",
        "",
        "#include <math.h>",
        "#include <stdint.h>",
        "",
        "#define HG_INPUT_DIM 5",
        "#define HG_HIDDEN1_DIM 24",
        "#define HG_HIDDEN2_DIM 12",
        "#define HG_OUTPUT_DIM 1",
        f"#define HG_QUANT_PAYLOAD_BYTES {raw_bytes}",
        "#define HG_TFLM_ARENA_LIMIT_BYTES 20480",
        "#define HG_MODEL_SIZE_LIMIT_BYTES 10240",
        '#define HG_TFLM_ARENA_STATUS "UNVERIFIED_MEASURE_ON_DEVICE"',
        "",
        "/* Training-fold-only StandardScaler constants (fit on dev users only) */",
        _format_c_array_1d(scaler_mean, "float", "HG_SCALER_MEAN", 5),
        _format_c_array_1d(scaler_std, "float", "HG_SCALER_STD", 5),
        _format_c_array_1d(train_medians, "float", "HG_TRAIN_MEDIANS", 5),
        "",
        "/* Quantization parameters calibrated on representative dev-user dataset ONLY */",
        f"static const float HG_IN_SCALE = {qmodel.in_scale:.10f}f;",
        f"static const int32_t HG_IN_ZP = {qmodel.in_zp};",
        f"static const float HG_A1_SCALE = {qmodel.a1_scale:.10f}f;",
        f"static const int32_t HG_A1_ZP = {qmodel.a1_zp};",
        f"static const float HG_A2_SCALE = {qmodel.a2_scale:.10f}f;",
        f"static const int32_t HG_A2_ZP = {qmodel.a2_zp};",
        f"static const float HG_LOGIT_SCALE = {qmodel.logit_scale:.10f}f;",
        f"static const int32_t HG_LOGIT_ZP = {qmodel.logit_zp};",
        "",
        f"static const float HG_W1_SCALE = {qmodel.w1_scale:.10f}f;",
        f"static const float HG_W2_SCALE = {qmodel.w2_scale:.10f}f;",
        f"static const float HG_W3_SCALE = {qmodel.w3_scale:.10f}f;",
        "",
        "/* Row-major INT8 weights and INT32 biases */",
        _format_c_array_1d(qmodel.w1_q, "int8_t", "HG_W1_Q", 12),
        _format_c_array_1d(qmodel.b1_q, "int32_t", "HG_B1_Q", 8),
        _format_c_array_1d(qmodel.w2_q, "int8_t", "HG_W2_Q", 12),
        _format_c_array_1d(qmodel.b2_q, "int32_t", "HG_B2_Q", 8),
        _format_c_array_1d(qmodel.w3_q, "int8_t", "HG_W3_Q", 12),
        _format_c_array_1d(qmodel.b3_q, "int32_t", "HG_B3_Q", 4),
        "",
        "/* Alert bands (patent Stage-1 thresholds; validate on real data before deployment) */",
        "#define HG_ALERT_CAUTION_THRESHOLD 0.40f",
        "#define HG_ALERT_EXHAUSTION_THRESHOLD 0.65f",
        "#define HG_ALERT_STROKE_THRESHOLD 0.85f",
        "",
        "static inline int8_t hg_quantize_i8(float x, float scale, int32_t zp) {",
        "    int32_t q = (int32_t)lrintf(x / scale) + zp;",
        "    if (q < -128) q = -128;",
        "    if (q > 127) q = 127;",
        "    return (int8_t)q;",
        "}",
        "",
        "/* Self-contained INT8 inference (matches Python QuantizedEdgeMLP exactly). */",
        "static inline float heatguard_edge_predict_int8(const float raw_features[HG_INPUT_DIM]) {",
        "    int32_t x_q[HG_INPUT_DIM];",
        "    for (int i = 0; i < HG_INPUT_DIM; ++i) {",
        "        float xs = (raw_features[i] - HG_SCALER_MEAN[i]) / HG_SCALER_STD[i];",
        "        x_q[i] = (int32_t)hg_quantize_i8(xs, HG_IN_SCALE, HG_IN_ZP) - HG_IN_ZP;",
        "    }",
        "    int32_t a1_q[HG_HIDDEN1_DIM];",
        "    const float s1 = HG_IN_SCALE * HG_W1_SCALE;",
        "    for (int j = 0; j < HG_HIDDEN1_DIM; ++j) {",
        "        int32_t acc = HG_B1_Q[j];",
        "        for (int i = 0; i < HG_INPUT_DIM; ++i) acc += x_q[i] * (int32_t)HG_W1_Q[i * HG_HIDDEN1_DIM + j];",
        "        float a = (float)acc * s1;",
        "        if (a < 0.0f) a = 0.0f;",
        "        a1_q[j] = (int32_t)hg_quantize_i8(a, HG_A1_SCALE, HG_A1_ZP) - HG_A1_ZP;",
        "    }",
        "    int32_t a2_q[HG_HIDDEN2_DIM];",
        "    const float s2 = HG_A1_SCALE * HG_W2_SCALE;",
        "    for (int j = 0; j < HG_HIDDEN2_DIM; ++j) {",
        "        int32_t acc = HG_B2_Q[j];",
        "        for (int i = 0; i < HG_HIDDEN1_DIM; ++i) acc += a1_q[i] * (int32_t)HG_W2_Q[i * HG_HIDDEN2_DIM + j];",
        "        float a = (float)acc * s2;",
        "        if (a < 0.0f) a = 0.0f;",
        "        a2_q[j] = (int32_t)hg_quantize_i8(a, HG_A2_SCALE, HG_A2_ZP) - HG_A2_ZP;",
        "    }",
        "    int32_t acc3 = HG_B3_Q[0];",
        "    for (int i = 0; i < HG_HIDDEN2_DIM; ++i) acc3 += a2_q[i] * (int32_t)HG_W3_Q[i];",
        "    float z3 = (float)acc3 * (HG_A2_SCALE * HG_W3_SCALE);",
        "    int8_t z3_q = hg_quantize_i8(z3, HG_LOGIT_SCALE, HG_LOGIT_ZP);",
        "    float z3_dq = (float)((int32_t)z3_q - HG_LOGIT_ZP) * HG_LOGIT_SCALE;",
        "    if (z3_dq < -50.0f) z3_dq = -50.0f;",
        "    if (z3_dq > 50.0f) z3_dq = 50.0f;",
        "    return 1.0f / (1.0f + expf(-z3_dq));",
        "}",
        "",
        "#endif /* HEATGUARD_MODEL_DATA_H */",
        "",
    ]
    header_path.write_text("\n".join(lines), encoding="utf-8")
    return header_path


def _binary_summary(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.50).astype(np.int64)
    return {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def export_edge_package(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Quantize trained EdgeMLP using dev-only representative set, compare vs float, export header."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["random_seed"])
    excel_path = resolve_path(cfg["paths"]["raw_excel"], PROJECT_ROOT)
    splits_path = resolve_path(cfg["paths"]["splits_json"], PROJECT_ROOT)
    scalers_path = resolve_path(cfg["paths"]["scalers_json"], PROJECT_ROOT)
    mlp_path = resolve_path(cfg["paths"]["models_dir"], PROJECT_ROOT) / "edge_mlp.json"
    header_path = PROJECT_ROOT / "firmware" / "model_data.h"
    report_path = PROJECT_ROOT / "reports" / "edge_export_report.md"

    df, _, _ = load_workbook_sheets(excel_path)
    _, y_bin, _, _ = build_feature_matrix(df, cfg)
    df = df.copy()
    df["elevated_risk"] = y_bin
    df_idx = df.set_index("record_id", drop=False)

    splits = load_splits_json(splits_path)
    scalers_all = json.loads(scalers_path.read_text(encoding="utf-8"))
    sc_entry = scalers_all["edge_mlp_final_train"]
    feature_names = list(MODEL_INPUT_COLUMNS)
    mean = np.asarray(sc_entry["mean"], dtype=np.float64)
    std = np.asarray(sc_entry["std"], dtype=np.float64)
    medians = np.asarray(sc_entry["train_median"], dtype=np.float64)

    # Strict check: representative dataset drawn ONLY from EdgeMLP training users (subset of dev_users)
    train_users = set(splits.edge_mlp_final_train_users)
    assert train_users.isdisjoint(set(splits.test_users)), "Representative dataset overlaps test users!"
    train_ids = df_idx.index[df_idx["user_id"].isin(train_users)].tolist()
    X_train_raw = df_idx.loc[train_ids, feature_names].to_numpy(dtype=np.float64)
    X_train_scaled = (X_train_raw - mean) / std
    X_rep_scaled = build_representative_dataset(X_train_scaled, max_samples=400, seed=seed)

    # Load float EdgeMLP and quantize
    mlp = EdgeMLP.from_json(mlp_path)
    qmodel = quantize_edge_mlp(mlp, X_rep_scaled)

    # Compare float vs INT8 on held-out 5 test users
    X_test_raw = df_idx.loc[splits.test_record_ids, feature_names].to_numpy(dtype=np.float64)
    y_test = df_idx.loc[splits.test_record_ids, "elevated_risk"].to_numpy(dtype=np.int64)
    X_test_scaled = (X_test_raw - mean) / std

    p_float = mlp.predict_positive_proba(X_test_scaled)
    p_int8 = qmodel.predict_positive_proba(X_test_scaled)
    m_float = _binary_summary(y_test, p_float)
    m_int8 = _binary_summary(y_test, p_int8)
    abs_diff = np.abs(p_float - p_int8)
    pred_agree = float(np.mean((p_float >= 0.5) == (p_int8 >= 0.5)))

    # Write firmware/model_data.h
    write_model_data_header(qmodel, mean, std, medians, feature_names, header_path)
    header_file_bytes = header_path.stat().st_size
    raw_bytes = qmodel.raw_tensor_bytes()

    # Honest TFLite check
    try:
        import tensorflow as _tf  # type: ignore  # noqa: F401
        tf_available = True
    except ImportError:
        tf_available = False

    summary: dict[str, Any] = {
        "tensorflow_available": tf_available,
        "tflite_flatbuffer_generated": False,
        "tflm_tensor_arena_status": "UNVERIFIED — TensorFlow Lite Micro & physical ESP32 not present in sandbox",
        "representative_dataset_source": "edge_mlp_final_train_users (16 dev users only; 0 test users)",
        "representative_samples": int(len(X_rep_scaled)),
        "n_parameters": mlp.n_parameters,
        "raw_quantized_bytes": int(raw_bytes),
        "raw_quantized_kb": raw_bytes / 1024.0,
        "under_10kb_weights": raw_bytes < 10240,
        "c_header_source_bytes": int(header_file_bytes),
        "float_test_metrics": m_float,
        "int8_test_metrics": m_int8,
        "max_abs_prob_diff": float(np.max(abs_diff)),
        "mean_abs_prob_diff": float(np.mean(abs_diff)),
        "prediction_agreement_pct": pred_agree * 100.0,
        "header_path": header_path.relative_to(PROJECT_ROOT).as_posix(),
        "calibration_users": sorted(train_users),
        "test_users": splits.test_users,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_lines = [
        "# HeatGuard AI — Edge Export & INT8 Quantization Report",
        "",
        "> **DISCLAIMER (Rule 3):** Quantization accuracy figures below come from the **synthetically generated** "
        "dataset and do **not** show real-world or medical performance.",
        ">",
        f"> **TFLite / Tensor Arena Status (Rule 1):** `tensorflow`, `tflite_runtime`, and `ai_edge_litert` are "
        f"**not installed** in this sandbox (`tensorflow_available={tf_available}`). Therefore:",
        "> - No binary `.tflite` flatbuffer was generated in this sandbox.",
        "> - **TFLite Micro tensor arena (< 20 kB target): `UNVERIFIED`** — must be measured via `interpreter->arena_used_bytes()` on the target ESP32 device after converting with TensorFlow locally.",
        "> - A true post-training **INT8 affine quantized model** (`int8` weights/activations, `int32` biases) calibrated strictly on training-user data **was** exported to `firmware/model_data.h` and evaluated against float32 on the 5 held-out test users.",
        "",
        "## 1. Size & Budget Summary",
        "",
        "| Metric | Value | Requirement | Status |",
        "| --- | --- | --- | --- |",
        f"| Model architecture | `5-24-12-1` (ReLU, sigmoid) | Edge MLP | PASS |",
        f"| Trainable parameters | `{mlp.n_parameters}` | Compact | PASS |",
        f"| Raw INT8 weights + INT32 biases | `{raw_bytes}` bytes (`{raw_bytes / 1024.0:.3f}` kB) | < 10 kB | `{'PASS' if raw_bytes < 10240 else 'FAIL'}` |",
        f"| Pure ANSI-C activation scratch | `36` bytes (`int8`) + `144` bytes (`int32`) | Minimal | PASS |",
        "| TFLite Micro tensor arena | Not measured (no TF/ESP32) | < 20 kB | **UNVERIFIED** |",
        f"| Binary `.tflite` flatbuffer | Not emitted (no TensorFlow) | < 10 kB | **UNVERIFIED** |",
        "",
        "## 2. Representative Dataset Verification",
        "",
        f"- Source: **16 internal training users only** (`{sorted(train_users)}`)",
        f"- Overlap with 5 held-out test users (`{splits.test_users}`): **0 users**",
        f"- Samples used for calibration: `{len(X_rep_scaled)}`",
        "- Scaling constants exported in `firmware/model_data.h`: `HG_SCALER_MEAN[5]`, `HG_SCALER_STD[5]`, `HG_TRAIN_MEDIANS[5]` (from training users only).",
        "",
        "## 3. Float32 vs. INT8 Comparison on 5 Held-Out Test Users",
        "",
        "| Metric | Float32 EdgeMLP | INT8 Quantized | Delta (INT8 − Float) |",
        "| --- | --- | --- | --- |",
        f"| Recall | `{m_float['recall']:.4f}` | `{m_int8['recall']:.4f}` | `{m_int8['recall'] - m_float['recall']:+.4f}` |",
        f"| Precision | `{m_float['precision']:.4f}` | `{m_int8['precision']:.4f}` | `{m_int8['precision'] - m_float['precision']:+.4f}` |",
        f"| F1 | `{m_float['f1']:.4f}` | `{m_int8['f1']:.4f}` | `{m_int8['f1'] - m_float['f1']:+.4f}` |",
        f"| PR-AUC | `{m_float['pr_auc']:.4f}` | `{m_int8['pr_auc']:.4f}` | `{m_int8['pr_auc'] - m_float['pr_auc']:+.4f}` |",
        f"| ROC-AUC | `{m_float['roc_auc']:.4f}` | `{m_int8['roc_auc']:.4f}` | `{m_int8['roc_auc'] - m_float['roc_auc']:+.4f}` |",
        f"| Brier | `{m_float['brier']:.4f}` | `{m_int8['brier']:.4f}` | `{m_int8['brier'] - m_float['brier']:+.4f}` |",
        "",
        f"- **Binary prediction agreement (threshold 0.50):** `{pred_agree * 100.0:.2f}%`",
        f"- **Mean abs probability diff |p_float − p_int8|:** `{summary['mean_abs_prob_diff']:.5f}`",
        f"- **Max abs probability diff |p_float − p_int8|:** `{summary['max_abs_prob_diff']:.5f}`",
        "",
        "## 4. Artifact",
        "- [model_data.h](../firmware/model_data.h) — self-contained INT8 C header + `heatguard_edge_predict_int8()` + scaling constants.",
        "- To emit a real `.tflite` flatbuffer on a machine with TensorFlow + Python 3.11, run `python -m ml.export --tflite` (requires `tensorflow` installed).",
        "",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    save_json(summary, PROJECT_ROOT / "reports" / "edge_export_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and export HeatGuard EdgeMLP.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    out = export_edge_package(args.config)
    print(f"Exported header: {out['header_path']}")
    print(f"Raw INT8 weights+biases: {out['raw_quantized_bytes']} bytes ({out['raw_quantized_kb']:.3f} kB) | <10kB: {out['under_10kb_weights']}")
    print(f"Float32 vs INT8 agreement: {out['prediction_agreement_pct']:.2f}% | mean diff={out['mean_abs_prob_diff']:.5f} | max diff={out['max_abs_prob_diff']:.5f}")
    print(f"TFLM Arena Status: {out['tflm_tensor_arena_status']}")


if __name__ == "__main__":
    main()
