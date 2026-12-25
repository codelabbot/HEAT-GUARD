"""Tests for noise stress ladder and external running-data sanity audit."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluation import load_external_running_dataset, run_evaluation_audit  # noqa: E402


def test_external_running_dataset_is_unlabeled_and_separate() -> None:
    df, meta = load_external_running_dataset()
    assert meta["rows"] == 700
    assert meta["n_trials"] == 70
    assert meta["null_count"] == 0
    assert meta["has_target_label"] is False
    assert meta["has_core_temp"] is False
    assert "skin_temp" in df.columns
    assert "body_temp_c" not in df.columns
    assert "heat_stroke_risk_label" not in df.columns


def test_noise_stress_test_and_running_probe_on_heldout_users() -> None:
    report = run_evaluation_audit(write_report=True)
    assert "SYNTHETIC" in report["disclaimer"].upper()
    assert len(report["test_users"]) == 5
    levels = report["noise_stress_test"]
    assert [r["noise_level"] for r in levels] == ["Clean (0x)", "Light", "Moderate", "Heavy", "Extreme"]
    assert levels[0]["cloud_f1"] >= levels[-1]["cloud_f1"]
    assert report["external_running_dataset"]["has_core_temp"] is False
    probe_vals = report["running_sanity_probe"]["mean_p_elevated_km1_to_km10"]
    assert all(0.0 <= v <= 1.0 for v in probe_vals.values())
