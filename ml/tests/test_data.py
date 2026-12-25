"""Pytest suite for HeatGuard AI data loading, validation, and audit logic."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    analyze_user_time_gaps,
    discover_candidate_rules,
    evaluate_single_features,
    load_config,
    load_workbook_sheets,
    resolve_path,
    validate_dataset,
)


def _load_all():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    excel_path = resolve_path(cfg["paths"]["raw_excel"], PROJECT_ROOT)
    sensor_df, dict_df, summary_df = load_workbook_sheets(
        excel_path,
        sensor_sheet=cfg["paths"]["sensor_sheet"],
        dictionary_sheet=cfg["paths"]["dictionary_sheet"],
        summary_sheet=cfg["paths"]["summary_sheet"],
    )
    return cfg, sensor_df, dict_df, summary_df


def test_dataset_passes_all_error_checks() -> None:
    cfg, sensor_df, dict_df, summary_df = _load_all()
    res = validate_dataset(sensor_df, dict_df, summary_df, cfg)
    assert res.all_errors_passed, [c for c in res.checks if c.severity == "ERROR" and not c.passed]
    assert res.row_count == 5000
    assert res.column_count == 22
    assert res.user_count == 25
    assert res.missing_values == {}
    assert res.duplicate_rows == 0
    assert res.duplicate_record_ids == 0


def test_hr_delta_identity_exact() -> None:
    cfg, sensor_df, dict_df, summary_df = _load_all()
    res = validate_dataset(sensor_df, dict_df, summary_df, cfg)
    assert res.hr_delta_mismatches == 0
    assert res.hr_delta_max_abs_error <= float(cfg["data_validation"]["hr_delta_tolerance"])


def test_hr_delta_tamper_is_caught() -> None:
    cfg, sensor_df, dict_df, summary_df = _load_all()
    bad = sensor_df.copy()
    bad.loc[0, "hr_delta_bpm"] = float(bad.loc[0, "hr_delta_bpm"]) + 1.5
    res = validate_dataset(bad, dict_df, summary_df, cfg)
    assert not res.all_errors_passed
    check = next(c for c in res.checks if c.name == "hr_delta_identity")
    assert not check.passed
    assert res.hr_delta_mismatches == 1


def test_missing_column_is_caught() -> None:
    cfg, sensor_df, dict_df, summary_df = _load_all()
    bad = sensor_df.drop(columns=["ambient_temp_c"])
    res = validate_dataset(bad, dict_df, summary_df, cfg)
    assert not res.all_errors_passed
    check = next(c for c in res.checks if c.name == "exact_schema_columns")
    assert not check.passed
    assert "ambient_temp_c" in check.detail


def test_out_of_range_body_temp_is_caught() -> None:
    cfg, sensor_df, dict_df, summary_df = _load_all()
    bad = sensor_df.copy()
    bad.loc[10, "body_temp_c"] = 50.0
    res = validate_dataset(bad, dict_df, summary_df, cfg)
    check = next(c for c in res.checks if c.name == "numeric_ranges_within_bounds")
    assert not check.passed


def test_no_leakage_columns_in_ml_features() -> None:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    vcfg = cfg["data_validation"]
    ml_feats = set(vcfg["ml_numeric_features"]) | set(vcfg["ml_categorical_features"])
    forbidden = (
        set(vcfg["metadata_columns"])
        | set(vcfg["actuator_columns"])
        | {vcfg["target_column"], vcfg["target_text_column"]}
    )
    assert ml_feats.isdisjoint(forbidden)


def test_user_time_gaps_disqualify_sequence_modeling() -> None:
    cfg, sensor_df, _, _ = _load_all()
    gaps_df, per_user_df, summary = analyze_user_time_gaps(
        sensor_df, timestamp_format=cfg["data_validation"]["timestamp_format"]
    )
    assert len(gaps_df) == 5000 - 25
    assert len(per_user_df) == 25
    assert summary["sequence_modeling_viable"] is False
    assert summary["median_min"] > 60.0
    assert summary["pct_le_10_min"] < 15.0


def test_single_feature_evaluation_and_noise_controls() -> None:
    cfg, sensor_df, _, _ = _load_all()
    sf = evaluate_single_features(sensor_df, cfg)
    expected_cols = {
        "feature",
        "role",
        "gkf_tree_acc",
        "gkf_tree_bal_acc",
        "gkf_tree_macro_f1",
        "gkf_tree_hs_recall",
        "gkf_lr_acc",
        "gkf_lr_macro_f1",
        "skf_tree_macro_f1",
        "spearman_r",
        "anova_f",
        "mutual_info",
    }
    assert expected_cols.issubset(sf.columns)
    assert ((sf["gkf_tree_macro_f1"] >= 0.0) & (sf["gkf_tree_macro_f1"] <= 1.0)).all()
    top_feat = str(sf.iloc[0]["feature"])
    assert top_feat in set(cfg["data_validation"]["ml_numeric_features"])
    body_f1 = float(sf.loc[sf["feature"] == "body_temp_c", "gkf_tree_macro_f1"].iloc[0])
    ctrl_f1 = float(sf.loc[sf["role"] == "Telemetry_Control", "gkf_tree_macro_f1"].max())
    assert body_f1 > ctrl_f1 + 0.5


def test_candidate_rules_structure() -> None:
    cfg, sensor_df, _, _ = _load_all()
    rules = discover_candidate_rules(sensor_df, cfg)
    assert len(rules["tree_results"]) == 3
    assert "body_temp_c" in rules["depth3_tree_rules"]
    assert 0.0 <= rules["lr_all_ml_gkf_macro_f1"] <= 1.0
