"""Tests for INT8 edge quantization, representative dataset isolation, and model_data.h export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.export import export_edge_package  # noqa: E402


def test_edge_export_uses_training_users_only_and_meets_size_limit() -> None:
    summary = export_edge_package()
    assert summary["under_10kb_weights"] is True
    assert summary["raw_quantized_bytes"] < 10240
    assert set(summary["calibration_users"]).isdisjoint(set(summary["test_users"]))
    assert len(summary["calibration_users"]) == 16
    assert len(summary["test_users"]) == 5
    assert "UNVERIFIED" in summary["tflm_tensor_arena_status"]
    assert 0.0 <= summary["prediction_agreement_pct"] <= 100.0
    assert summary["prediction_agreement_pct"] >= 90.0

    header_path = Path(summary["header_path"])
    if not header_path.is_absolute():
        header_path = PROJECT_ROOT / header_path
    assert header_path.exists()
    content = header_path.read_text(encoding="utf-8")
    for required_symbol in [
        "HG_SCALER_MEAN",
        "HG_SCALER_STD",
        "HG_TRAIN_MEDIANS",
        "HG_W1_Q",
        "HG_W2_Q",
        "HG_W3_Q",
        "HG_B1_Q",
        "HG_B2_Q",
        "HG_B3_Q",
        "UNVERIFIED_MEASURE_ON_DEVICE",
        "heatguard_edge_predict_int8",
    ]:
        assert required_symbol in content, f"Missing {required_symbol} in model_data.h"


def test_edge_export_summary_json_matches() -> None:
    summary_path = PROJECT_ROOT / "reports" / "edge_export_summary.json"
    assert summary_path.exists()
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    assert raw["raw_quantized_bytes"] < 10240
    assert raw["tflite_flatbuffer_generated"] is False
    assert np.isfinite(raw["float_test_metrics"]["f1"])
    assert np.isfinite(raw["int8_test_metrics"]["f1"])
