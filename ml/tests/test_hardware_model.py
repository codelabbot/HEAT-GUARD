"""Expanded stress tests for the promoted hardware-capable INT8 EdgeMLP model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_hardware_model_summary_and_stress_coverage() -> None:
    summary_path = PROJECT_ROOT / "reports" / "hardware_model_summary.json"
    assert summary_path.exists(), "Run python -m ml.hardware_benchmark first."
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    assert "SYNTHETIC" in data["disclaimer"].upper()
    assert data["edge_export"]["under_10kb_weights"] is True
    assert data["edge_export"]["raw_quantized_bytes"] < 10240
    assert set(data["edge_export"]["calibration_users"]).isdisjoint(set(data["heldout_test_users"]))
    assert data["monotonic_body_temp_sweep"]["passed"] is True

    stress = {r["scenario"]: r for r in data["heldout_stress_tests"]}
    for required_scen in [
        "clean",
        "moderate_noise",
        "heavy_noise",
        "combined_worst_case",
        "ppg_motion_burst_spikes",
        "body_temp_bias_minus_0_5c",
        "missing_ambient_temp",
        "missing_temp_rise_rate",
    ]:
        assert required_scen in stress, f"Missing stress scenario {required_scen}"
        assert stress[required_scen]["int8_agreement_pct"] >= 97.0, (
            f"INT8 drift too high under {required_scen}: {stress[required_scen]['int8_agreement_pct']:.2f}%"
        )

    assert stress["clean"]["robust_edge_mlp_int8"]["f1"] >= 0.98
    assert stress["moderate_noise"]["robust_edge_mlp_int8"]["recall"] >= 0.95
    assert stress["combined_worst_case"]["robust_edge_mlp_int8"]["recall"] >= 0.93
    assert stress["ppg_motion_burst_spikes"]["robust_edge_mlp_int8"]["recall"] >= 0.95
