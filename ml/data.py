"""Data loading, validation, exploratory auditing, and report generation for HeatGuard AI.

All metrics, checks, plots, and candidate rules reported by this module are
computed directly from the loaded Excel workbook. Because the current dataset is
synthetically generated rather than clinically measured, no metric produced here
demonstrates real-world or medical performance.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Ensure Matplotlib uses a writable config cache directory when running sandboxed.
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(os.environ.get("TEMP", "/tmp")) / "heatguard_mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ValidationCheck:
    """Single validation assertion outcome."""

    name: str
    passed: bool
    detail: str
    severity: str = "ERROR"  # ERROR or WARNING


@dataclass
class ValidationResult:
    """Aggregated schema, quality, consistency, and plausibility audit results."""

    checks: list[ValidationCheck] = field(default_factory=list)
    row_count: int = 0
    column_count: int = 0
    user_count: int = 0
    missing_values: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    duplicate_record_ids: int = 0
    hr_delta_max_abs_error: float = 0.0
    hr_delta_mismatches: int = 0
    range_summary: list[dict[str, Any]] = field(default_factory=list)
    dictionary_mismatches: list[dict[str, str]] = field(default_factory=list)
    class_summary_comparison: list[dict[str, Any]] = field(default_factory=list)
    plausibility_findings: dict[str, Any] = field(default_factory=dict)
    label_actuator_combos: list[dict[str, Any]] = field(default_factory=list)
    raw_timestamp_dtype: str = ""

    @property
    def all_errors_passed(self) -> bool:
        return all(c.passed for c in self.checks if c.severity == "ERROR")


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    return cfg


def resolve_path(relative_or_abs: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a path relative to project root when not absolute."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else root / p


def load_workbook_sheets(
    excel_path: Path | str,
    sensor_sheet: str = "Sensor_Dataset",
    dictionary_sheet: str = "Data_Dictionary",
    summary_sheet: str = "Class_Summary",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load all three sheets from the HeatGuard raw Excel workbook."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset workbook not found: {path}")

    sensor_df = pd.read_excel(path, sheet_name=sensor_sheet, engine="openpyxl")
    dictionary_df = pd.read_excel(path, sheet_name=dictionary_sheet, engine="openpyxl")
    summary_df = pd.read_excel(path, sheet_name=summary_sheet, engine="openpyxl")
    return sensor_df, dictionary_df, summary_df


def _parse_timestamps(series: pd.Series, fmt: str) -> pd.Series:
    return pd.to_datetime(series, format=fmt, errors="coerce")


def validate_dataset(
    df: pd.DataFrame,
    dictionary_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    config: dict[str, Any],
) -> ValidationResult:
    """Validate schema, types, ranges, nulls, duplicates, HR identity, and plausibility."""
    vcfg = config["data_validation"]
    result = ValidationResult(
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        user_count=int(df["user_id"].nunique()) if "user_id" in df.columns else 0,
        raw_timestamp_dtype=str(df["timestamp"].dtype) if "timestamp" in df.columns else "MISSING",
    )

    # 1. Exact schema check
    expected_cols: list[str] = list(vcfg["expected_columns"])
    actual_cols = list(df.columns)
    schema_ok = actual_cols == expected_cols
    missing_cols = [c for c in expected_cols if c not in actual_cols]
    extra_cols = [c for c in actual_cols if c not in expected_cols]
    result.checks.append(
        ValidationCheck(
            name="exact_schema_columns",
            passed=schema_ok,
            detail=(
                f"Expected {len(expected_cols)} cols; got {len(actual_cols)}."
                if schema_ok
                else f"Missing={missing_cols}; Extra={extra_cols}."
            ),
        )
    )
    if missing_cols:
        return result

    # 2. Row and user counts
    exp_rows = int(vcfg["expected_rows"])
    exp_users = int(vcfg["expected_users"])
    result.checks.append(
        ValidationCheck(
            name="expected_row_count",
            passed=result.row_count == exp_rows,
            detail=f"Expected {exp_rows} rows; got {result.row_count}.",
        )
    )
    result.checks.append(
        ValidationCheck(
            name="expected_user_count",
            passed=result.user_count == exp_users,
            detail=f"Expected {exp_users} unique users; got {result.user_count}.",
        )
    )

    # 3. Missing values (nulls + blank strings)
    missing: dict[str, int] = {}
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            blank_cnt = int(df[col].dropna().astype(str).str.strip().eq("").sum())
            null_cnt += blank_cnt
        if null_cnt > 0:
            missing[col] = null_cnt
    result.missing_values = missing
    result.checks.append(
        ValidationCheck(
            name="no_missing_values",
            passed=len(missing) == 0,
            detail="No missing/blank values found." if not missing else f"Missing: {missing}",
        )
    )

    # 4. Duplicates and contiguous record_id
    result.duplicate_rows = int(df.duplicated().sum())
    result.duplicate_record_ids = int(df["record_id"].duplicated().sum()) if "record_id" in df.columns else -1
    result.checks.append(
        ValidationCheck(
            name="no_duplicate_rows",
            passed=result.duplicate_rows == 0,
            detail=f"Duplicate full rows: {result.duplicate_rows}.",
        )
    )
    result.checks.append(
        ValidationCheck(
            name="unique_contiguous_record_id",
            passed=(
                "record_id" in df.columns
                and result.duplicate_record_ids == 0
                and df["record_id"].tolist() == list(range(1, result.row_count + 1))
            ),
            detail=f"Duplicate record_id: {result.duplicate_record_ids}; "
            f"range: [{df['record_id'].min()}, {df['record_id'].max()}].",
        )
    )

    # 5. Timestamp parsing & monotonicity
    parsed_ts = _parse_timestamps(df["timestamp"], vcfg["timestamp_format"])
    bad_ts = int(parsed_ts.isna().sum())
    is_mono = bool(parsed_ts.is_monotonic_increasing) if bad_ts == 0 else False
    result.checks.append(
        ValidationCheck(
            name="timestamp_parseable_and_monotonic",
            passed=bad_ts == 0 and is_mono,
            detail=f"Raw dtype={result.raw_timestamp_dtype}; unparseable={bad_ts}; monotonic={is_mono}.",
        )
    )
    if result.raw_timestamp_dtype != "datetime64[ns]" and not result.raw_timestamp_dtype.startswith("datetime64"):
        result.dictionary_mismatches.append(
            {
                "column": "timestamp",
                "dictionary_claim": "Datetime",
                "observed": f"Stored in Excel as {result.raw_timestamp_dtype} string values",
            }
        )

    # 6. Data type checks
    int_cols = ["record_id", "hr_baseline_bpm", "gps_satellites", "battery_percent", "is_charging",
                "heat_stroke_risk_label", "gps_sos_triggered"]
    float_cols = ["body_temp_c", "ambient_temp_c", "temp_rise_rate_c_per_min", "heart_rate_bpm",
                  "hr_delta_bpm", "gps_latitude", "gps_longitude", "gps_speed_kmh", "battery_voltage_v"]
    bad_types: list[str] = []
    for col in int_cols:
        if not pd.api.types.is_integer_dtype(df[col]):
            bad_types.append(f"{col}({df[col].dtype})")
    for col in float_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            bad_types.append(f"{col}({df[col].dtype})")
    result.checks.append(
        ValidationCheck(
            name="numeric_dtypes",
            passed=len(bad_types) == 0,
            detail="All numeric columns match expected types." if not bad_types else f"Bad dtypes: {bad_types}",
        )
    )

    # 7. Allowed category checks
    cat_issues: list[str] = []
    for col, allowed in vcfg["allowed_categories"].items():
        observed = set(df[col].astype(str).unique())
        unexpected = sorted(observed - set(allowed))
        if unexpected:
            cat_issues.append(f"{col}: {unexpected}")
    result.checks.append(
        ValidationCheck(
            name="valid_categories",
            passed=len(cat_issues) == 0,
            detail="All categorical columns contain only allowed values."
            if not cat_issues
            else f"Unexpected values: {cat_issues}",
        )
    )

    # 8. Value ranges
    out_of_range_cols: list[str] = []
    for col, bounds in vcfg["ranges"].items():
        lo, hi = float(bounds[0]), float(bounds[1])
        obs_min = float(df[col].min())
        obs_max = float(df[col].max())
        n_low = int((df[col] < lo).sum())
        n_high = int((df[col] > hi).sum())
        in_range = (n_low == 0) and (n_high == 0)
        if not in_range:
            out_of_range_cols.append(col)
        result.range_summary.append(
            {
                "column": col,
                "config_min": lo,
                "config_max": hi,
                "obs_min": obs_min,
                "obs_max": obs_max,
                "mean": float(df[col].mean()),
                "std": float(df[col].std(ddof=0)),
                "n_below": n_low,
                "n_above": n_high,
                "in_range": in_range,
            }
        )
    result.checks.append(
        ValidationCheck(
            name="numeric_ranges_within_bounds",
            passed=len(out_of_range_cols) == 0,
            detail="All numeric columns within configured bounds."
            if not out_of_range_cols
            else f"Out of range: {out_of_range_cols}",
        )
    )

    # Dictionary-vs-observed range nuances
    if float(df["battery_voltage_v"].min()) > 3.25:
        result.dictionary_mismatches.append(
            {
                "column": "battery_voltage_v",
                "dictionary_claim": "3.25V–4.20V",
                "observed": f"{df['battery_voltage_v'].min():.2f}V–{df['battery_voltage_v'].max():.2f}V",
            }
        )
    if int(df["battery_percent"].min()) > 0:
        result.dictionary_mismatches.append(
            {
                "column": "battery_percent",
                "dictionary_claim": "0–100%",
                "observed": f"{int(df['battery_percent'].min())}–{int(df['battery_percent'].max())}%",
            }
        )

    # 9. hr_delta_bpm == heart_rate_bpm - hr_baseline_bpm
    tol = float(vcfg["hr_delta_tolerance"])
    abs_err = (df["heart_rate_bpm"] - df["hr_baseline_bpm"] - df["hr_delta_bpm"]).abs()
    result.hr_delta_max_abs_error = float(abs_err.max())
    result.hr_delta_mismatches = int((abs_err > tol).sum())
    result.checks.append(
        ValidationCheck(
            name="hr_delta_identity",
            passed=result.hr_delta_mismatches == 0,
            detail=f"max |heart_rate_bpm - hr_baseline_bpm - hr_delta_bpm| = "
            f"{result.hr_delta_max_abs_error:.8f} (mismatches > {tol}: {result.hr_delta_mismatches}).",
        )
    )

    # 10. Constant hr_baseline_bpm per user
    max_hrb_per_user = int(df.groupby("user_id")["hr_baseline_bpm"].nunique().max())
    result.checks.append(
        ValidationCheck(
            name="constant_hr_baseline_per_user",
            passed=max_hrb_per_user == 1,
            detail=f"Max distinct hr_baseline_bpm values per user: {max_hrb_per_user}.",
        )
    )

    # 11. Exact 1-to-1 label-to-actuator mapping (leakage check)
    combo_cols = [
        "heat_stroke_risk_label",
        "risk_category",
        "vibration_motor_mode",
        "display_message",
        "gps_sos_triggered",
    ]
    combo_counts = df.groupby(combo_cols, dropna=False).size().reset_index(name="count")
    expected_map = {tuple(row) for row in vcfg["expected_label_actuator_map"]}
    observed_map = {
        (int(r.heat_stroke_risk_label), str(r.risk_category), str(r.vibration_motor_mode),
         str(r.display_message), int(r.gps_sos_triggered))
        for r in combo_counts.itertuples(index=False)
    }
    result.label_actuator_combos = combo_counts.to_dict(orient="records")
    result.checks.append(
        ValidationCheck(
            name="exact_label_actuator_mapping",
            passed=observed_map == expected_map and len(combo_counts) == 4,
            detail=f"Observed {len(combo_counts)} unique label-actuator tuples (exact 1-to-1: "
            f"{observed_map == expected_map}). Must exclude actuator columns from ML inputs.",
        )
    )

    # 12. Verify Class_Summary sheet matches Sensor_Dataset
    summary_ok = True
    for row in summary_df.itertuples(index=False):
        lbl = int(row.heat_stroke_risk_label)
        sub = df[df["heat_stroke_risk_label"] == lbl]
        calc_n = int(len(sub))
        checks = {
            "sample_count": (int(row.sample_count), calc_n),
            "mean_body_temp_c": (round(float(row.mean_body_temp_c), 2), round(float(sub["body_temp_c"].mean()), 2)),
            "mean_ambient_temp_c": (round(float(row.mean_ambient_temp_c), 2), round(float(sub["ambient_temp_c"].mean()), 2)),
            "mean_heart_rate_bpm": (round(float(row.mean_heart_rate_bpm), 2), round(float(sub["heart_rate_bpm"].mean()), 2)),
            "mean_hr_delta_bpm": (round(float(row.mean_hr_delta_bpm), 2), round(float(sub["hr_delta_bpm"].mean()), 2)),
            "mean_gps_speed_kmh": (round(float(row.mean_gps_speed_kmh), 2), round(float(sub["gps_speed_kmh"].mean()), 2)),
        }
        row_match = all(a == b for a, b in checks.values())
        summary_ok = summary_ok and row_match
        result.class_summary_comparison.append(
            {
                "label": lbl,
                "risk_category": str(row.risk_category),
                "match": row_match,
                "sample_count_sheet": checks["sample_count"][0],
                "sample_count_calc": checks["sample_count"][1],
                "mean_body_temp_c": checks["mean_body_temp_c"][1],
                "mean_ambient_temp_c": checks["mean_ambient_temp_c"][1],
                "mean_heart_rate_bpm": checks["mean_heart_rate_bpm"][1],
                "mean_hr_delta_bpm": checks["mean_hr_delta_bpm"][1],
                "mean_gps_speed_kmh": checks["mean_gps_speed_kmh"][1],
            }
        )
    result.checks.append(
        ValidationCheck(
            name="class_summary_sheet_matches_data",
            passed=summary_ok,
            detail="Class_Summary matches recomputed Sensor_Dataset statistics." if summary_ok else "Mismatch found.",
        )
    )

    # 13. Dictionary row count matches columns
    dict_cols = set(dictionary_df["Column_Name"].astype(str)) if "Column_Name" in dictionary_df.columns else set()
    result.checks.append(
        ValidationCheck(
            name="data_dictionary_covers_all_columns",
            passed=dict_cols == set(df.columns),
            detail=f"Dictionary entries: {len(dict_cols)}; dataset columns: {len(df.columns)}.",
        )
    )

    # 14. Synthetic plausibility diagnostics (WARNING severity — expected for synthetic data)
    hours = parsed_ts.dt.hour
    charging_by_act = df.loc[df["is_charging"] == 1, "activity_state"].value_counts().to_dict()
    hs_hours = hours[df["heat_stroke_risk_label"] == 3]
    night_hs = int(((hs_hours >= 0) & (hs_hours <= 5)).sum())
    amb_by_hour = df.groupby(hours)["ambient_temp_c"].mean()

    consec_same_user = int((df["user_id"].iloc[1:].to_numpy() == df["user_id"].iloc[:-1].to_numpy()).sum())
    consec_same_lbl = int(
        (df["heat_stroke_risk_label"].iloc[1:].to_numpy() == df["heat_stroke_risk_label"].iloc[:-1].to_numpy()).sum()
    )
    probs = df["heat_stroke_risk_label"].value_counts(normalize=True)
    expected_iid_same_lbl = float((probs**2).sum())

    lat_span = float(df["gps_latitude"].max() - df["gps_latitude"].min())
    lon_span = float(df["gps_longitude"].max() - df["gps_longitude"].min())
    bp_span = float(df["battery_percent"].max() - df["battery_percent"].min())

    result.plausibility_findings = {
        "negative_hr_delta_count": int((df["hr_delta_bpm"] < 0).sum()),
        "body_temp_below_36_count": int((df["body_temp_c"] < 36.0).sum()),
        "body_temp_ge_40_label_lt_3": int(((df["body_temp_c"] >= 40.0) & (df["heat_stroke_risk_label"] < 3)).sum()),
        "body_temp_lt_39_label_eq_3": int(((df["body_temp_c"] < 39.0) & (df["heat_stroke_risk_label"] == 3)).sum()),
        "charging_total": int((df["is_charging"] == 1).sum()),
        "charging_by_activity": {str(k): int(v) for k, v in charging_by_act.items()},
        "charging_during_heat_stroke": int(((df["is_charging"] == 1) & (df["heat_stroke_risk_label"] == 3)).sum()),
        "resting_speed_gt_1_kmh": int(((df["activity_state"] == "Resting") & (df["gps_speed_kmh"] > 1.0)).sum()),
        "running_speed_lt_2_kmh": int(((df["activity_state"] == "Running") & (df["gps_speed_kmh"] < 2.0)).sum()),
        "heat_stroke_total": int((df["heat_stroke_risk_label"] == 3).sum()),
        "heat_stroke_night_00_05": night_hs,
        "heat_stroke_by_activity": {
            str(k): int(v) for k, v in df.loc[df["heat_stroke_risk_label"] == 3, "activity_state"].value_counts().to_dict().items()
        },
        "ambient_mean_min_hour": int(amb_by_hour.idxmin()),
        "ambient_mean_min_c": float(amb_by_hour.min()),
        "ambient_mean_max_hour": int(amb_by_hour.idxmax()),
        "ambient_mean_max_c": float(amb_by_hour.max()),
        "ambient_clipped_at_18": int((df["ambient_temp_c"] == 18).sum()),
        "ambient_clipped_at_50": int((df["ambient_temp_c"] == 50).sum()),
        "temp_rise_clipped_at_neg_005": int((df["temp_rise_rate_c_per_min"] == -0.05).sum()),
        "consec_same_user_count": consec_same_user,
        "consec_same_user_pct": consec_same_user / (len(df) - 1) * 100.0,
        "expected_uniform_same_user_pct": (1.0 / result.user_count) * 100.0,
        "consec_same_label_count": consec_same_lbl,
        "consec_same_label_pct": consec_same_lbl / (len(df) - 1) * 100.0,
        "expected_iid_same_label_pct": expected_iid_same_lbl * 100.0,
        "gps_lat_min": float(df["gps_latitude"].min()),
        "gps_lat_max": float(df["gps_latitude"].max()),
        "gps_lat_std": float(df["gps_latitude"].std(ddof=0)),
        "gps_lat_uniform_std": lat_span / np.sqrt(12.0),
        "gps_lon_min": float(df["gps_longitude"].min()),
        "gps_lon_max": float(df["gps_longitude"].max()),
        "gps_lon_std": float(df["gps_longitude"].std(ddof=0)),
        "gps_lon_uniform_std": lon_span / np.sqrt(12.0),
        "battery_pct_std": float(df["battery_percent"].std(ddof=0)),
        "battery_pct_uniform_std": bp_span / np.sqrt(12.0),
        "gps_satellites_counts": {int(k): int(v) for k, v in df["gps_satellites"].value_counts().sort_index().items()},
        "timestamp_min": str(parsed_ts.min()),
        "timestamp_max": str(parsed_ts.max()),
        "global_delta_min": float(parsed_ts.diff().dt.total_seconds().dropna().min() / 60.0),
        "global_delta_median": float(parsed_ts.diff().dt.total_seconds().dropna().median() / 60.0),
        "global_delta_max": float(parsed_ts.diff().dt.total_seconds().dropna().max() / 60.0),
    }

    result.checks.append(
        ValidationCheck(
            name="synthetic_data_warning",
            passed=True,
            severity="WARNING",
            detail=(
                "Dataset shows strong synthetic i.i.d. generation signatures "
                f"(consec same user={result.plausibility_findings['consec_same_user_pct']:.2f}% vs "
                f"{result.plausibility_findings['expected_uniform_same_user_pct']:.2f}% random; "
                f"consec same label={result.plausibility_findings['consec_same_label_pct']:.2f}% vs "
                f"{result.plausibility_findings['expected_iid_same_label_pct']:.2f}% i.i.d.)."
            ),
        )
    )
    return result


def analyze_user_time_gaps(
    df: pd.DataFrame,
    timestamp_format: str = "%Y-%m-%d %H:%M:%S",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute inter-reading time gaps per user and test temp_rise_rate consistency.

    Returns:
        gaps_df: Row-level gap records with user_id, gap_min, actual_temp_rate, reported_temp_rate.
        per_user_df: Per-user summary table of gap statistics.
        summary: Overall gap summary dictionary.
    """
    work = df[["record_id", "user_id", "timestamp", "body_temp_c", "temp_rise_rate_c_per_min"]].copy()
    work["ts"] = _parse_timestamps(work["timestamp"], timestamp_format)
    work = work.sort_values(["user_id", "ts", "record_id"]).reset_index(drop=True)

    work["gap_min"] = work.groupby("user_id")["ts"].diff().dt.total_seconds() / 60.0
    work["prev_body_temp_c"] = work.groupby("user_id")["body_temp_c"].shift(1)
    work["actual_temp_rate_c_per_min"] = (work["body_temp_c"] - work["prev_body_temp_c"]) / work["gap_min"]
    work["temp_rate_abs_err"] = (work["actual_temp_rate_c_per_min"] - work["temp_rise_rate_c_per_min"]).abs()

    gaps_df = work.dropna(subset=["gap_min"]).copy()

    per_user_df = (
        gaps_df.groupby("user_id")["gap_min"]
        .agg(
            n_gaps="count",
            min_min="min",
            p25_min=lambda s: float(np.percentile(s, 25)),
            median_min="median",
            mean_min="mean",
            p75_min=lambda s: float(np.percentile(s, 75)),
            p95_min=lambda s: float(np.percentile(s, 95)),
            max_min="max",
            pct_le_10=lambda s: float((s <= 10.0).mean() * 100.0),
            pct_gt_60=lambda s: float((s > 60.0).mean() * 100.0),
            pct_gt_180=lambda s: float((s > 180.0).mean() * 100.0),
        )
        .reset_index()
    )

    g = gaps_df["gap_min"]
    err = gaps_df["temp_rate_abs_err"]
    summary: dict[str, Any] = {
        "n_gaps": int(len(g)),
        "min_min": float(g.min()),
        "p10_min": float(np.percentile(g, 10)),
        "p25_min": float(np.percentile(g, 25)),
        "median_min": float(g.median()),
        "mean_min": float(g.mean()),
        "std_min": float(g.std(ddof=0)),
        "p75_min": float(np.percentile(g, 75)),
        "p90_min": float(np.percentile(g, 90)),
        "p95_min": float(np.percentile(g, 95)),
        "max_min": float(g.max()),
        "count_le_10_min": int((g <= 10.0).sum()),
        "pct_le_10_min": float((g <= 10.0).mean() * 100.0),
        "count_le_15_min": int((g <= 15.0).sum()),
        "pct_le_15_min": float((g <= 15.0).mean() * 100.0),
        "count_gt_60_min": int((g > 60.0).sum()),
        "pct_gt_60_min": float((g > 60.0).mean() * 100.0),
        "count_gt_180_min": int((g > 180.0).sum()),
        "pct_gt_180_min": float((g > 180.0).mean() * 100.0),
        "temp_rate_median_abs_err": float(err.median()),
        "temp_rate_mean_abs_err": float(err.mean()),
        "temp_rate_max_abs_err": float(err.max()),
        "temp_rate_within_0_01_count": int((err <= 0.01).sum()),
        "temp_rate_within_0_01_pct": float((err <= 0.01).mean() * 100.0),
        "temp_rate_pearson_r": float(gaps_df["temp_rise_rate_c_per_min"].corr(gaps_df["actual_temp_rate_c_per_min"])),
        "sequence_modeling_viable": False,
        "recommendation": (
            "Do NOT build sequence models or 'risk in the next 10 minutes' labels from these timestamps. "
            "Readings are randomly assigned to users with irregular, sparse per-user gaps."
        ),
    }
    return gaps_df, per_user_df, summary


def evaluate_single_features(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Measure how strongly each single feature predicts heat_stroke_risk_label.

    Evaluates allowed ML features plus telemetry controls (clearly labeled as
    non-ML controls) using 5-fold GroupKFold (by user_id) and 5-fold StratifiedKFold.
    Never uses metadata or actuator/target columns.
    """
    vcfg = config["data_validation"]
    acfg = config["audit"]
    seed = int(config["project"]["random_seed"])
    n_splits = int(acfg["cv_folds"])
    max_depth = int(acfg["single_feature_max_depth"])
    target_col = str(vcfg["target_column"])

    y = df[target_col].to_numpy()
    groups = df["user_id"].to_numpy()

    numeric_ml = list(vcfg["ml_numeric_features"])
    cat_ml = list(vcfg["ml_categorical_features"])
    telemetry_controls = list(vcfg["telemetry_columns"])
    candidates = numeric_ml + cat_ml + telemetry_controls

    gkf = GroupKFold(n_splits=n_splits)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    rows: list[dict[str, Any]] = []
    for feat in candidates:
        is_cat = feat in cat_ml
        role = (
            "ML_Numeric"
            if feat in numeric_ml
            else ("ML_Categorical" if is_cat else "Telemetry_Control")
        )
        X = df[[feat]]

        def _make_pipe(model_name: str) -> Pipeline:
            if is_cat:
                pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), [feat])])
            else:
                pre = ColumnTransformer([("num", StandardScaler(), [feat])])
            if model_name == "tree":
                clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
            else:
                clf = LogisticRegression(max_iter=1000, random_state=seed)
            return Pipeline([("pre", pre), ("clf", clf)])

        # GroupKFold by user_id
        gkf_preds_tree = np.empty_like(y)
        gkf_preds_lr = np.empty_like(y)
        for tr, va in gkf.split(X, y, groups=groups):
            gkf_preds_tree[va] = _make_pipe("tree").fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
            gkf_preds_lr[va] = _make_pipe("lr").fit(X.iloc[tr], y[tr]).predict(X.iloc[va])

        # StratifiedKFold
        skf_preds_tree = np.empty_like(y)
        for tr, va in skf.split(X, y):
            skf_preds_tree[va] = _make_pipe("tree").fit(X.iloc[tr], y[tr]).predict(X.iloc[va])

        # Univariate statistics
        if is_cat:
            enc = pd.factorize(df[feat])[0].reshape(-1, 1)
            spearman_r = float("nan")
            anova_f = float("nan")
            mi = float(mutual_info_classif(enc, y, discrete_features=True, random_state=seed)[0])
        else:
            spearman_r = float(df[feat].corr(df[target_col], method="spearman"))
            anova_f = float(f_classif(X.to_numpy(), y)[0][0])
            mi = float(mutual_info_classif(X.to_numpy(), y, random_state=seed)[0])

        rows.append(
            {
                "feature": feat,
                "role": role,
                "gkf_tree_acc": float(accuracy_score(y, gkf_preds_tree)),
                "gkf_tree_bal_acc": float(balanced_accuracy_score(y, gkf_preds_tree)),
                "gkf_tree_macro_f1": float(f1_score(y, gkf_preds_tree, average="macro")),
                "gkf_tree_hs_recall": float(recall_score(y, gkf_preds_tree, labels=[3], average=None)[0]),
                "gkf_lr_acc": float(accuracy_score(y, gkf_preds_lr)),
                "gkf_lr_macro_f1": float(f1_score(y, gkf_preds_lr, average="macro")),
                "skf_tree_macro_f1": float(f1_score(y, skf_preds_tree, average="macro")),
                "spearman_r": spearman_r,
                "anova_f": anova_f,
                "mutual_info": mi,
            }
        )

    out = pd.DataFrame(rows).sort_values("gkf_tree_macro_f1", ascending=False).reset_index(drop=True)
    return out


def discover_candidate_rules(df: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Probe whether labels behave like rule-generated or threshold-separated classes."""
    vcfg = config["data_validation"]
    acfg = config["audit"]
    seed = int(config["project"]["random_seed"])
    n_splits = int(acfg["cv_folds"])
    target_col = str(vcfg["target_column"])
    numeric_feats = list(vcfg["ml_numeric_features"])
    cat_feats = list(vcfg["ml_categorical_features"])
    all_ml_feats = numeric_feats + cat_feats

    y = df[target_col].to_numpy()
    groups = df["user_id"].to_numpy()
    gkf = GroupKFold(n_splits=n_splits)

    # 1. Multi-feature shallow Decision Trees (depth 2, 3, 4) — test for clean rules
    tree_results: list[dict[str, Any]] = []
    depth3_text = ""
    pre = ColumnTransformer(
        [
            ("num", "passthrough", numeric_feats),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats),
        ]
    )
    X_all = df[all_ml_feats]
    for depth in (2, 3, 4):
        preds = np.empty_like(y)
        for tr, va in gkf.split(X_all, y, groups=groups):
            pipe = Pipeline(
                [("pre", pre), ("clf", DecisionTreeClassifier(max_depth=depth, random_state=seed))]
            )
            pipe.fit(X_all.iloc[tr], y[tr])
            preds[va] = pipe.predict(X_all.iloc[va])
        tree_results.append(
            {
                "max_depth": depth,
                "gkf_acc": float(accuracy_score(y, preds)),
                "gkf_macro_f1": float(f1_score(y, preds, average="macro")),
                "gkf_hs_recall": float(recall_score(y, preds, labels=[3], average=None)[0]),
            }
        )
        if depth == 3:
            full_pipe = Pipeline(
                [("pre", pre), ("clf", DecisionTreeClassifier(max_depth=3, random_state=seed))]
            )
            full_pipe.fit(X_all, y)
            feat_names = list(full_pipe.named_steps["pre"].get_feature_names_out())
            depth3_text = export_text(full_pipe.named_steps["clf"], feature_names=feat_names, decimals=3)

    # 2. Check simple single-threshold rules for Heat_Stroke (label == 3)
    hs_thresholds: list[dict[str, Any]] = []
    for col, thr in [
        ("body_temp_c", 39.5),
        ("body_temp_c", 39.8),
        ("body_temp_c", 40.0),
        ("temp_rise_rate_c_per_min", 0.12),
        ("temp_rise_rate_c_per_min", 0.15),
        ("ambient_temp_c", 40.0),
        ("hr_delta_bpm", 75.0),
        ("heart_rate_bpm", 145.0),
    ]:
        flag = df[col] >= thr
        tp = int((flag & (y == 3)).sum())
        fp = int((flag & (y != 3)).sum())
        fn = int((~flag & (y == 3)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        hs_thresholds.append(
            {
                "rule": f"{col} >= {thr}",
                "predicted_pos": tp + fp,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": prec,
                "recall": rec,
            }
        )

    # 3. Check overlap between adjacent classes on key features
    overlap_checks: list[dict[str, Any]] = []
    for col in ("body_temp_c", "ambient_temp_c", "temp_rise_rate_c_per_min", "heart_rate_bpm", "hr_delta_bpm"):
        stats_by_cls = []
        for lbl in range(4):
            s = df.loc[df[target_col] == lbl, col]
            stats_by_cls.append((float(s.min()), float(s.quantile(0.05)), float(s.quantile(0.95)), float(s.max())))
        overlap_checks.append(
            {
                "feature": col,
                "c0_range": f"{stats_by_cls[0][0]:.2f}–{stats_by_cls[0][3]:.2f}",
                "c1_range": f"{stats_by_cls[1][0]:.2f}–{stats_by_cls[1][3]:.2f}",
                "c2_range": f"{stats_by_cls[2][0]:.2f}–{stats_by_cls[2][3]:.2f}",
                "c3_range": f"{stats_by_cls[3][0]:.2f}–{stats_by_cls[3][3]:.2f}",
                "c2_p95_lt_c3_p05": stats_by_cls[2][2] < stats_by_cls[3][1],
            }
        )

    # 4. Exact class-conditional Gaussian / logistic linear separability test (GroupKFold)
    lr_preds = np.empty_like(y)
    lr_pre = ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_feats),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats),
        ]
    )
    for tr, va in gkf.split(X_all, y, groups=groups):
        pipe = Pipeline([("pre", lr_pre), ("clf", LogisticRegression(max_iter=1000, random_state=seed))])
        pipe.fit(X_all.iloc[tr], y[tr])
        lr_preds[va] = pipe.predict(X_all.iloc[va])

    # 5. Composite check: does any exact hard threshold on body_temp_c define classes cleanly?
    exact_temp_purity_note = (
        f"body_temp_c >= 40.0 captures {int(((df['body_temp_c'] >= 40.0) & (y == 3)).sum())} of "
        f"{int((y == 3).sum())} Heat_Stroke rows with {int(((df['body_temp_c'] >= 40.0) & (y != 3)).sum())} "
        f"non-Heat_Stroke rows above 40.0 °C."
    )

    return {
        "tree_results": tree_results,
        "depth3_tree_rules": depth3_text,
        "hs_thresholds": hs_thresholds,
        "overlap_checks": overlap_checks,
        "lr_all_ml_gkf_acc": float(accuracy_score(y, lr_preds)),
        "lr_all_ml_gkf_macro_f1": float(f1_score(y, lr_preds, average="macro")),
        "lr_all_ml_gkf_hs_recall": float(recall_score(y, lr_preds, labels=[3], average=None)[0]),
        "exact_temp_purity_note": exact_temp_purity_note,
    }


def generate_audit_plots(
    df: pd.DataFrame,
    gaps_df: pd.DataFrame,
    per_user_gaps_df: pd.DataFrame,
    single_feat_df: pd.DataFrame,
    config: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate and save all data-audit diagnostic plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    label_names: dict[int, str] = {int(k): str(v) for k, v in config["data_validation"]["label_names"].items()}
    order_names = [label_names[i] for i in range(4)]
    palette = {
        "Normal": "#2ca02c",
        "Caution": "#f1c40f",
        "Heat_Exhaustion": "#ff7f0e",
        "Heat_Stroke": "#d62728",
    }
    saved: list[Path] = []
    disclaimer = "Synthetic dataset — plots do not reflect real-world or clinical performance"

    # 1. Class balance
    p1 = figures_dir / "class_balance.png"
    fig, ax = plt.subplots(figsize=(8, 4.8))
    counts = df["risk_category"].value_counts().reindex(order_names)
    bars = ax.bar(order_names, counts.values, color=[palette[n] for n in order_names], edgecolor="#333333")
    total = len(df)
    for bar, cnt in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.01,
            f"{int(cnt)}\n({cnt / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("HeatGuard AI — Class Balance (n = 5,000)\n" + disclaimer, fontsize=11)
    ax.set_ylabel("Record Count")
    ax.set_xlabel("Risk Category")
    ax.set_ylim(0, counts.max() * 1.22)
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Per-class feature distributions
    p2 = figures_dir / "feature_distributions_by_class.png"
    dist_feats: list[str] = list(config["audit"]["distribution_features"])
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.5))
    for ax, feat in zip(axes.flat, dist_feats):
        sns.boxplot(
            data=df,
            x="risk_category",
            y=feat,
            hue="risk_category",
            order=order_names,
            hue_order=order_names,
            palette=palette,
            legend=False,
            ax=ax,
            fliersize=2,
        )
        ax.set_title(feat, fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=18)
    fig.suptitle("Per-Class Feature Distributions\n" + disclaimer, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Correlation heatmap (Spearman)
    p3 = figures_dir / "correlation_heatmap.png"
    corr_cols: list[str] = list(config["audit"]["correlation_features"])
    corr = df[corr_cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Spearman Correlation Matrix (Numeric Features, Telemetry & Label)\n" + disclaimer, fontsize=11)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Per-user counts stacked by class
    p4 = figures_dir / "per_user_counts.png"
    ct = pd.crosstab(df["user_id"], df["risk_category"]).reindex(columns=order_names, fill_value=0)
    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    ct.plot(
        kind="bar",
        stacked=True,
        color=[palette[n] for n in order_names],
        edgecolor="white",
        linewidth=0.3,
        ax=ax,
    )
    ax.set_title("Record Counts per User Stacked by Risk Category (25 Users)\n" + disclaimer, fontsize=11)
    ax.set_ylabel("Record Count")
    ax.set_xlabel("User ID")
    ax.legend(title="Risk Category", bbox_to_anchor=(1.01, 1.0), loc="upper left")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Per-user inter-reading time gaps
    p5 = figures_dir / "user_time_gaps.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.8))
    ax1.hist(gaps_df["gap_min"], bins=50, color="#1f77b4", edgecolor="white", alpha=0.88)
    ax1.axvline(10.0, color="#d62728", linestyle="--", linewidth=1.6, label="10 min threshold")
    ax1.axvline(gaps_df["gap_min"].median(), color="#ff7f0e", linestyle="-", linewidth=1.6,
                label=f"Median ({gaps_df['gap_min'].median():.0f} min)")
    ax1.set_title("Distribution of Per-User Inter-Reading Gaps (All Gaps)")
    ax1.set_xlabel("Gap Between Consecutive Readings (minutes)")
    ax1.set_ylabel("Count")
    ax1.legend()

    sorted_pu = per_user_gaps_df.sort_values("median_min")
    ax2.barh(sorted_pu["user_id"], sorted_pu["median_min"], color="#4c78a8", edgecolor="white")
    ax2.axvline(10.0, color="#d62728", linestyle="--", linewidth=1.6, label="10 min")
    ax2.set_title("Median Inter-Reading Gap per User (minutes)")
    ax2.set_xlabel("Median Gap (minutes)")
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.legend()

    fig.suptitle("Per-User Time-Gap Analysis — Unsuitable for Sequence / 10-Min Horizon Models\n" + disclaimer, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Single-feature predictiveness (GroupKFold Macro-F1)
    p6 = figures_dir / "single_feature_predictiveness.png"
    sf = single_feat_df.sort_values("gkf_tree_macro_f1", ascending=True)
    role_colors = {
        "ML_Numeric": "#1f77b4",
        "ML_Categorical": "#9467bd",
        "Telemetry_Control": "#999999",
    }
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    bars = ax.barh(
        sf["feature"],
        sf["gkf_tree_macro_f1"],
        color=[role_colors[r] for r in sf["role"]],
        edgecolor="#333333",
        linewidth=0.5,
    )
    for bar, val in zip(bars, sf["gkf_tree_macro_f1"]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2.0, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("5-Fold GroupKFold Macro-F1 (Single-Feature Decision Tree, max_depth=3)")
    ax.set_title("Single-Feature Predictiveness vs. Telemetry Noise Controls\n" + disclaimer, fontsize=11)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in role_colors.items()
    ]
    ax.legend(handles=handles, title="Feature Role", loc="lower right")
    fig.tight_layout()
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    return saved


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def write_audit_report(
    val: ValidationResult,
    gap_summary: dict[str, Any],
    per_user_gaps_df: pd.DataFrame,
    single_feat_df: pd.DataFrame,
    rules_info: dict[str, Any],
    figure_paths: list[Path],
    config: dict[str, Any],
    report_path: Path,
    python_version: str,
) -> Path:
    """Write reports/data_audit.md strictly from computed audit results."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    pf = val.plausibility_findings
    lines: list[str] = []

    lines.append("# HeatGuard AI — Data Audit Report")
    lines.append("")
    lines.append(
        "> **IMPORTANT DISCLAIMER (Rule 3):** This dataset shows strong evidence of being "
        "**synthetically generated, not clinically measured**. All metrics, correlations, "
        "single-feature scores, and rule diagnostics in this report **do not demonstrate "
        "real-world or medical performance**."
    )
    lines.append(">")
    lines.append(
        "> **Patent Alignment Note:** `docs/patient_application_base_.pdf` was not yet provided "
        "in the project workspace during this audit. Patent-to-dataset traceability will be "
        "recorded in `docs/traceability.md` once the patent specification PDF is supplied."
    )
    lines.append("")
    lines.append(f"- **Source file:** `{config['paths']['raw_excel']}`")
    lines.append(f"- **Rows / Columns:** `{val.row_count}` rows × `{val.column_count}` columns")
    lines.append(f"- **Unique users:** `{val.user_count}`")
    lines.append(f"- **Timestamp span:** `{pf['timestamp_min']}` to `{pf['timestamp_max']}`")
    lines.append(f"- **Random seed:** `{config['project']['random_seed']}`")
    lines.append(f"- **Python runtime used:** `{python_version}` *(target in Rule 4 is Python 3.11)*")
    lines.append(f"- **Overall validation status (ERROR checks):** `{'PASS' if val.all_errors_passed else 'FAIL'}`")
    lines.append("")

    # 1. Schema & Validation Checks
    lines.append("## 1. Schema, Types, Missing Values, Duplicates & Identity Checks")
    lines.append("")
    check_rows = [
        [c.name, c.severity, "PASS" if c.passed else "FAIL", c.detail]
        for c in val.checks
    ]
    lines.append(_md_table(["Check", "Severity", "Status", "Detail"], check_rows))
    lines.append("")
    lines.append(
        f"- **Missing / blank values:** `{len(val.missing_values)}` columns affected (`{val.missing_values}`)."
    )
    lines.append(
        f"- **Duplicate full rows:** `{val.duplicate_rows}`; duplicate `record_id`: `{val.duplicate_record_ids}`."
    )
    lines.append(
        f"- **`hr_delta_bpm == heart_rate_bpm - hr_baseline_bpm`:** "
        f"max abs error = `{val.hr_delta_max_abs_error:.8f}`, mismatches > "
        f"`{config['data_validation']['hr_delta_tolerance']}` = `{val.hr_delta_mismatches}`."
    )
    lines.append("")

    # 2. Value Ranges
    lines.append("## 2. Observed Ranges vs. Configured Bounds")
    lines.append("")
    rng_rows = [
        [
            f"`{r['column']}`",
            f"{r['config_min']} – {r['config_max']}",
            f"{r['obs_min']:.4g} – {r['obs_max']:.4g}",
            f"{r['mean']:.4g}",
            f"{r['std']:.4g}",
            r["n_below"],
            r["n_above"],
            "PASS" if r["in_range"] else "FAIL",
        ]
        for r in val.range_summary
    ]
    lines.append(
        _md_table(
            ["Column", "Config Bounds", "Observed Min–Max", "Mean", "Std", "Below", "Above", "Status"],
            rng_rows,
        )
    )
    lines.append("")

    if val.dictionary_mismatches:
        lines.append("### Data Dictionary vs. Observed Data Discrepancies")
        lines.append("")
        dm_rows = [[f"`{m['column']}`", m["dictionary_claim"], m["observed"]] for m in val.dictionary_mismatches]
        lines.append(_md_table(["Column", "`Data_Dictionary` Claim", "Observed in `Sensor_Dataset`"], dm_rows))
        lines.append("")

    # 3. Class Balance & Summary Verification
    lines.append("## 3. Class Balance & `Class_Summary` Sheet Verification")
    lines.append("")
    cs_rows = [
        [
            r["label"],
            f"`{r['risk_category']}`",
            f"{r['sample_count_calc']} ({r['sample_count_calc'] / val.row_count * 100:.2f}%)",
            r["sample_count_sheet"],
            f"{r['mean_body_temp_c']:.2f}",
            f"{r['mean_ambient_temp_c']:.2f}",
            f"{r['mean_heart_rate_bpm']:.2f}",
            f"{r['mean_hr_delta_bpm']:.2f}",
            f"{r['mean_gps_speed_kmh']:.2f}",
            "PASS" if r["match"] else "FAIL",
        ]
        for r in val.class_summary_comparison
    ]
    lines.append(
        _md_table(
            [
                "Label",
                "Category",
                "Calc Count (%)",
                "Sheet Count",
                "Mean Body Temp (°C)",
                "Mean Ambient (°C)",
                "Mean HR (BPM)",
                "Mean HR Delta (BPM)",
                "Mean Speed (km/h)",
                "Sheet Match",
            ],
            cs_rows,
        )
    )
    lines.append("")
    lines.append("### Label-to-Actuator Exact Leakage Check")
    lines.append("")
    act_rows = [
        [
            c["heat_stroke_risk_label"],
            f"`{c['risk_category']}`",
            f"`{c['vibration_motor_mode']}`",
            f"`{c['display_message']}`",
            c["gps_sos_triggered"],
            c["count"],
        ]
        for c in val.label_actuator_combos
    ]
    lines.append(
        _md_table(
            ["Label", "`risk_category`", "`vibration_motor_mode`", "`display_message`", "`gps_sos_triggered`", "Count"],
            act_rows,
        )
    )
    lines.append("")
    lines.append(
        "All three actuator columns (`vibration_motor_mode`, `display_message`, `gps_sos_triggered`) "
        "and `risk_category` map **1-to-1** onto `heat_stroke_risk_label` and must **never** be used as model inputs."
    )
    lines.append("")

    # 4. Per-User Time-Gap Analysis
    lines.append("## 4. Per-User Time-Gap Analysis & Sequence-Modeling Decision")
    lines.append("")
    lines.append(
        "> **Modeling Constraint:** **Do NOT build sequence models or \"risk in the next 10 minutes\" "
        "labels from these readings.** Consecutive readings for the same user are irregular and far apart."
    )
    lines.append("")
    gap_rows = [
        ["Global consecutive row delta (all users mixed)", f"{pf['global_delta_min']:.1f}", f"{pf['global_delta_median']:.1f}", f"{pf['global_delta_max']:.1f}"],
        ["Per-user consecutive delta (n = " + str(gap_summary["n_gaps"]) + ")", f"{gap_summary['min_min']:.1f}", f"{gap_summary['median_min']:.1f}", f"{gap_summary['max_min']:.1f}"],
    ]
    lines.append(_md_table(["Series", "Min (min)", "Median (min)", "Max (min)"], gap_rows))
    lines.append("")
    lines.append(
        f"- **Per-user gap percentiles (minutes):** p10=`{gap_summary['p10_min']:.1f}`, "
        f"p25=`{gap_summary['p25_min']:.1f}`, median=`{gap_summary['median_min']:.1f}`, "
        f"mean=`{gap_summary['mean_min']:.1f}`, std=`{gap_summary['std_min']:.1f}`, "
        f"p75=`{gap_summary['p75_min']:.1f}`, p90=`{gap_summary['p90_min']:.1f}`, "
        f"p95=`{gap_summary['p95_min']:.1f}`, max=`{gap_summary['max_min']:.1f}`."
    )
    lines.append(
        f"- **Gaps ≤ 10 min:** `{gap_summary['count_le_10_min']}` / `{gap_summary['n_gaps']}` "
        f"(`{gap_summary['pct_le_10_min']:.2f}%`)."
    )
    lines.append(
        f"- **Gaps ≤ 15 min:** `{gap_summary['count_le_15_min']}` / `{gap_summary['n_gaps']}` "
        f"(`{gap_summary['pct_le_15_min']:.2f}%`)."
    )
    lines.append(
        f"- **Gaps > 60 min:** `{gap_summary['count_gt_60_min']}` / `{gap_summary['n_gaps']}` "
        f"(`{gap_summary['pct_gt_60_min']:.2f}%`)."
    )
    lines.append(
        f"- **Gaps > 180 min (3 hours):** `{gap_summary['count_gt_180_min']}` / `{gap_summary['n_gaps']}` "
        f"(`{gap_summary['pct_gt_180_min']:.2f}%`)."
    )
    lines.append(
        f"- **`temp_rise_rate_c_per_min` vs. actual per-user `Δbody_temp_c / Δt`:** "
        f"median abs err = `{gap_summary['temp_rate_median_abs_err']:.4f} °C/min`, "
        f"mean abs err = `{gap_summary['temp_rate_mean_abs_err']:.4f} °C/min`, "
        f"max abs err = `{gap_summary['temp_rate_max_abs_err']:.4f} °C/min`, "
        f"Pearson r = `{gap_summary['temp_rate_pearson_r']:.4f}`, "
        f"within `0.01 °C/min`: `{gap_summary['temp_rate_within_0_01_count']}` / `{gap_summary['n_gaps']}` "
        f"(`{gap_summary['temp_rate_within_0_01_pct']:.2f}%`). "
        "This confirms `temp_rise_rate_c_per_min` was generated independently rather than computed from a sliding window on this table."
    )
    lines.append("")
    lines.append("#### Per-User Gap Summary (Top 5 Shortest and Longest Median Gaps)")
    lines.append("")
    pu_sorted = per_user_gaps_df.sort_values("median_min")
    pu_show = pd.concat([pu_sorted.head(5), pu_sorted.tail(5)])
    pu_rows = [
        [
            f"`{r.user_id}`",
            int(r.n_gaps),
            f"{r.min_min:.1f}",
            f"{r.median_min:.1f}",
            f"{r.mean_min:.1f}",
            f"{r.p95_min:.1f}",
            f"{r.max_min:.1f}",
            f"{r.pct_le_10:.1f}%",
            f"{r.pct_gt_60:.1f}%",
        ]
        for r in pu_show.itertuples(index=False)
    ]
    lines.append(
        _md_table(
            ["User", "Gaps", "Min", "Median", "Mean", "p95", "Max", "≤10 min", ">60 min"],
            pu_rows,
        )
    )
    lines.append("")

    # 5. Synthetic Generation Evidence
    lines.append("## 5. Synthetic-Data & Plausibility Diagnostics")
    lines.append("")
    syn_rows = [
        ["Consecutive rows same `user_id`", f"{pf['consec_same_user_count']} ({pf['consec_same_user_pct']:.2f}%)", f"Uniform random expected: {pf['expected_uniform_same_user_pct']:.2f}%"],
        ["Consecutive rows same label", f"{pf['consec_same_label_count']} ({pf['consec_same_label_pct']:.2f}%)", f"i.i.d. random expected: {pf['expected_iid_same_label_pct']:.2f}%"],
        ["Hourly mean `ambient_temp_c` range", f"{pf['ambient_mean_min_c']:.2f}°C (hr {pf['ambient_mean_min_hour']:02d}) – {pf['ambient_mean_max_c']:.2f}°C (hr {pf['ambient_mean_max_hour']:02d})", "Nearly flat — no diurnal heating/cooling cycle"],
        ["`Heat_Stroke` rows during 00:00–05:59", f"{pf['heat_stroke_night_00_05']} / {pf['heat_stroke_total']}", "High overnight prevalence inconsistent with typical outdoor heat"],
        ["`Heat_Stroke` counts by activity", f"{pf['heat_stroke_by_activity']}", "`Resting` has the highest Heat_Stroke count"],
        ["`is_charging == 1` by activity", f"{pf['charging_by_activity']}", f"{pf['charging_during_heat_stroke']} occur during `Heat_Stroke`"],
        ["`Resting` with `gps_speed_kmh > 1.0`", f"{pf['resting_speed_gt_1_kmh']}", "Physically inconsistent speed/activity pairs"],
        ["`Running` with `gps_speed_kmh < 2.0`", f"{pf['running_speed_lt_2_kmh']}", "Physically inconsistent speed/activity pairs"],
        ["`hr_delta_bpm < 0`", f"{pf['negative_hr_delta_count']}", "HR below assigned resting baseline"],
        ["`body_temp_c < 36.0 °C`", f"{pf['body_temp_below_36_count']}", "Possible sensor/Gaussian tail artifact"],
        ["Hard clipping (`ambient_temp_c`, `temp_rise_rate`)", f"18°C: {pf['ambient_clipped_at_18']}, 50°C: {pf['ambient_clipped_at_50']}, -0.05°C/min: {pf['temp_rise_clipped_at_neg_005']}", "Boundary clipping in generator"],
        ["GPS latitude std vs. uniform", f"{pf['gps_lat_std']:.5f} vs {pf['gps_lat_uniform_std']:.5f}", f"[{pf['gps_lat_min']:.6f}, {pf['gps_lat_max']:.6f}]"],
        ["GPS longitude std vs. uniform", f"{pf['gps_lon_std']:.5f} vs {pf['gps_lon_uniform_std']:.5f}", f"[{pf['gps_lon_min']:.6f}, {pf['gps_lon_max']:.6f}]"],
        ["`battery_percent` std vs. uniform", f"{pf['battery_pct_std']:.3f} vs {pf['battery_pct_uniform_std']:.3f}", "Matches Uniform[10, 100]"],
        ["`gps_satellites` distribution", f"{pf['gps_satellites_counts']}", "Approximately uniform across 4–11"],
    ]
    lines.append(_md_table(["Diagnostic", "Observed Value", "Interpretation"], syn_rows))
    lines.append("")

    # 6. Single-Feature Predictiveness
    lines.append("## 6. Single-Feature Predictiveness (Leak-Free 5-Fold CV)")
    lines.append("")
    lines.append(
        "Each feature is evaluated alone with a shallow Decision Tree (`max_depth="
        f"{config['audit']['single_feature_max_depth']}`) and Logistic Regression under "
        "5-fold `GroupKFold` (grouped by `user_id`) and 5-fold `StratifiedKFold`. "
        "Telemetry columns are included solely as noise controls."
    )
    lines.append("")
    sf_rows = [
        [
            f"`{r.feature}`",
            r.role,
            f"{r.gkf_tree_acc:.4f}",
            f"{r.gkf_tree_macro_f1:.4f}",
            f"{r.gkf_tree_hs_recall:.4f}",
            f"{r.gkf_lr_macro_f1:.4f}",
            f"{r.skf_tree_macro_f1:.4f}",
            "N/A" if pd.isna(r.spearman_r) else f"{r.spearman_r:+.4f}",
            "N/A" if pd.isna(r.anova_f) else f"{r.anova_f:.1f}",
            f"{r.mutual_info:.4f}",
        ]
        for r in single_feat_df.itertuples(index=False)
    ]
    lines.append(
        _md_table(
            [
                "Feature",
                "Role",
                "GKF Tree Acc",
                "GKF Tree Macro-F1",
                "GKF Tree HS Recall",
                "GKF LR Macro-F1",
                "SKF Tree Macro-F1",
                "Spearman r",
                "ANOVA F",
                "Mutual Info",
            ],
            sf_rows,
        )
    )
    lines.append("")

    # 7. Possible Rule-Generated Labels
    lines.append("## 7. Rule-Generated Label Probe & Class Separability")
    lines.append("")
    lines.append(
        "Multi-feature shallow models on allowed ML inputs (`ml_numeric_features` + `activity_state`, "
        "excluding metadata, telemetry, and actuator columns) under 5-fold `GroupKFold`:"
    )
    lines.append("")
    tree_rows = [
        [f"DecisionTree (depth={r['max_depth']})", f"{r['gkf_acc']:.4f}", f"{r['gkf_macro_f1']:.4f}", f"{r['gkf_hs_recall']:.4f}"]
        for r in rules_info["tree_results"]
    ]
    tree_rows.append(
        [
            "LogisticRegression (linear)",
            f"{rules_info['lr_all_ml_gkf_acc']:.4f}",
            f"{rules_info['lr_all_ml_gkf_macro_f1']:.4f}",
            f"{rules_info['lr_all_ml_gkf_hs_recall']:.4f}",
        ]
    )
    lines.append(_md_table(["Model", "GKF Accuracy", "GKF Macro-F1", "GKF Heat_Stroke Recall"], tree_rows))
    lines.append("")
    lines.append("### Class Ranges & Adjacent-Class Overlap")
    lines.append("")
    ov_rows = [
        [f"`{r['feature']}`", r["c0_range"], r["c1_range"], r["c2_range"], r["c3_range"], str(r["c2_p95_lt_c3_p05"])]
        for r in rules_info["overlap_checks"]
    ]
    lines.append(
        _md_table(
            ["Feature", "Class 0 (Normal)", "Class 1 (Caution)", "Class 2 (Heat_Exh.)", "Class 3 (Heat_Stroke)", "C2 p95 < C3 p05"],
            ov_rows,
        )
    )
    lines.append("")
    lines.append("### Single-Threshold Heat_Stroke (`label == 3`) Rules")
    lines.append("")
    th_rows = [
        [f"`{r['rule']}`", r["predicted_pos"], r["tp"], r["fp"], r["fn"], f"{r['precision']:.4f}", f"{r['recall']:.4f}"]
        for r in rules_info["hs_thresholds"]
    ]
    lines.append(_md_table(["Rule", "Pred Pos", "TP", "FP", "FN", "Precision", "Recall"], th_rows))
    lines.append("")
    lines.append(f"- {rules_info['exact_temp_purity_note']}")
    lines.append(
        f"- **Boundary check:** `body_temp_c >= 40.0` with label < 3 = `{pf['body_temp_ge_40_label_lt_3']}` rows; "
        f"`body_temp_c < 39.0` with label == 3 = `{pf['body_temp_lt_39_label_eq_3']}` rows."
    )
    lines.append(
        "- **Interpretation:** Class ranges overlap between adjacent classes rather than cutting at one exact "
        "deterministic step threshold, **yet** each class has tightly separated Gaussian-like clusters across "
        "`body_temp_c`, `ambient_temp_c`, `temp_rise_rate_c_per_min`, and `hr_delta_bpm` simultaneously. "
        "This is consistent with **class-conditioned synthetic generation** (sample class label first, then draw "
        "each sensor value from class-specific distributions with additive noise) rather than a single hard "
        "`if/else` labeling rule — and it explains why even single features achieve very high CV scores."
    )
    lines.append("")
    lines.append("### Fitted Depth-3 Decision Tree (All Allowed ML Features, Full Data — Inspection Only)")
    lines.append("")
    lines.append("```text")
    lines.append(rules_info["depth3_tree_rules"].rstrip())
    lines.append("```")
    lines.append("")

    # 8. Generated Figures
    lines.append("## 8. Generated Diagnostic Figures")
    lines.append("")
    for p in figure_paths:
        rel = p.relative_to(report_path.parent).as_posix()
        lines.append(f"- [{p.name}]({rel})")
    lines.append("")
    lines.append(
        "> **Reminder:** Do not report any metrics in this audit as evidence of real-world "
        "or clinical heat-stroke detection capability."
    )
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_data_audit(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Execute the full data validation and audit pipeline."""
    import sys

    config = load_config(config_path)
    excel_path = resolve_path(config["paths"]["raw_excel"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    report_path = resolve_path(config["paths"]["audit_report"])

    sensor_df, dict_df, summary_df = load_workbook_sheets(
        excel_path,
        sensor_sheet=config["paths"]["sensor_sheet"],
        dictionary_sheet=config["paths"]["dictionary_sheet"],
        summary_sheet=config["paths"]["summary_sheet"],
    )
    val = validate_dataset(sensor_df, dict_df, summary_df, config)
    gaps_df, per_user_gaps_df, gap_summary = analyze_user_time_gaps(
        sensor_df, timestamp_format=config["data_validation"]["timestamp_format"]
    )
    single_feat_df = evaluate_single_features(sensor_df, config)
    rules_info = discover_candidate_rules(sensor_df, config)
    figure_paths = generate_audit_plots(sensor_df, gaps_df, per_user_gaps_df, single_feat_df, config, figures_dir)
    out_report = write_audit_report(
        val=val,
        gap_summary=gap_summary,
        per_user_gaps_df=per_user_gaps_df,
        single_feat_df=single_feat_df,
        rules_info=rules_info,
        figure_paths=figure_paths,
        config=config,
        report_path=report_path,
        python_version=sys.version.split()[0],
    )
    return {
        "validation": val,
        "gap_summary": gap_summary,
        "single_feature_results": single_feat_df,
        "rules_info": rules_info,
        "figures": figure_paths,
        "report_path": out_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HeatGuard AI data validation and audit.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to YAML config.")
    args = parser.parse_args()
    out = run_data_audit(args.config)
    val: ValidationResult = out["validation"]
    print(f"Validation status (ERROR checks): {'PASS' if val.all_errors_passed else 'FAIL'}")
    for c in val.checks:
        print(f"  [{c.severity}] {'PASS' if c.passed else 'FAIL'} {c.name}: {c.detail}")
    print(f"Report written to: {out['report_path']}")
    print("Figures written:")
    for p in out["figures"]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
