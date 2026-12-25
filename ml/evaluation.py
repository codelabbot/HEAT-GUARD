"""Noise stress testing and external running-data sanity audit for HeatGuard AI.

Ported from Repo A's `phase_04_evaluation_audit/run_phase4.py` and adapted to the
canonical leak-free 5-feature binary contract (`models/logistic_regression.joblib`
+ `models/edge_mlp.json` + 5 held-out test users from `data/processed/splits.json`).

IMPORTANT DISCLAIMER (Rule 1 & Rule 3):
- `data/raw/heat_stroke_band__GOOD_dataset.xlsx` is SYNTHETICALLY GENERATED.
  All metrics measure synthetic robustness, NOT real-world or clinical performance.
- `data/external/X-data1-1km.csv` is UNLABELED peripheral skin-temperature running
  field data (`skin_temp` is NOT core `body_temp_c`). It is strictly isolated from
  training and used only for counterfactual monotonicity sanity checks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, recall_score

from ml.data import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, load_workbook_sheets, resolve_path
from ml.edge_mlp import EdgeMLP
from ml.features import MODEL_INPUT_COLUMNS, load_splits_json

SYNTHETIC_DISCLAIMER = (
    "SYNTHETIC DATASET DISCLAIMER: All ML scores reflect synthetically generated data "
    "and do NOT represent clinical or real-world accuracy."
)

NOISE_LEVELS: tuple[tuple[str, dict[str, float]], ...] = (
    ("Clean (0x)", {}),
    ("Light", {"body_temp_c": 0.15, "ambient_temp_c": 0.5, "temp_rise_rate_c_per_min": 0.01, "heart_rate_bpm": 2.0}),
    ("Moderate", {"body_temp_c": 0.30, "ambient_temp_c": 1.0, "temp_rise_rate_c_per_min": 0.02, "heart_rate_bpm": 5.0}),
    ("Heavy", {"body_temp_c": 0.50, "ambient_temp_c": 2.0, "temp_rise_rate_c_per_min": 0.04, "heart_rate_bpm": 10.0}),
    ("Extreme", {"body_temp_c": 0.80, "ambient_temp_c": 3.0, "temp_rise_rate_c_per_min": 0.06, "heart_rate_bpm": 15.0}),
)


def load_external_running_dataset(csv_path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and validate unlabeled external 10 km running CSV (never merged with training)."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    path = csv_path or resolve_path(cfg["paths"]["external_running_csv"], PROJECT_ROOT)
    df = pd.read_csv(path)
    rename_map = {
        "vo2máx": "vo2max",
        "umidade_absoluta": "absolute_humidity",
        "column_Male": "is_male",
    }
    out = df.rename(columns=rename_map).copy()
    if "is_male" in out.columns:
        out["is_male"] = out["is_male"].astype(int)
    out["trial_id"] = (out["kilometer"] == 1).cumsum()
    meta: dict[str, Any] = {
        "source_file": path.name,
        "rows": int(len(out)),
        "columns": int(out.shape[1]),
        "null_count": int(out.isnull().sum().sum()),
        "n_trials": int(out["trial_id"].nunique()),
        "has_target_label": False,
        "has_core_temp": False,
        "warning": "skin_temp is peripheral skin temperature, NOT core body_temp_c.",
    }
    return out, meta


def _predict_cloud_proba(bundle: dict[str, Any], X_df: pd.DataFrame) -> np.ndarray:
    arr = X_df[list(MODEL_INPUT_COLUMNS)].to_numpy(dtype=np.float64)
    scaler = bundle.get("scaler")
    x_in = scaler.transform(arr) if scaler is not None else arr
    return bundle["model"].predict_proba(x_in)[:, 1]


def run_noise_stress_test(
    df_test: pd.DataFrame,
    cloud_bundle: dict[str, Any],
    edge_mlp: EdgeMLP | None = None,
    edge_mean: np.ndarray | None = None,
    edge_std: np.ndarray | None = None,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate 5-level sensor noise stress ladder strictly on held-out test users."""
    rng = np.random.default_rng(random_seed)
    y_true = (df_test["heat_stroke_risk_label"].to_numpy(dtype=np.int64) >= 2).astype(np.int64)
    base_df = df_test[list(MODEL_INPUT_COLUMNS) + ["hr_baseline_bpm"]].copy()

    rows: list[dict[str, Any]] = []
    for label, sigmas in NOISE_LEVELS:
        noisy = base_df.copy()
        for col, sigma in sigmas.items():
            noisy[col] = noisy[col] + rng.normal(0.0, sigma, size=len(noisy))
        # Preserve exact algebraic coupling when heart_rate_bpm is perturbed
        if "heart_rate_bpm" in sigmas:
            noisy["hr_delta_bpm"] = noisy["heart_rate_bpm"] - noisy["hr_baseline_bpm"]

        p_cloud = _predict_cloud_proba(cloud_bundle, noisy)
        pred_cloud = (p_cloud >= 0.50).astype(np.int64)
        rec: dict[str, Any] = {
            "noise_level": label,
            "sigmas": sigmas,
            "cloud_accuracy": round(float(accuracy_score(y_true, pred_cloud)), 4),
            "cloud_f1": round(float(f1_score(y_true, pred_cloud, zero_division=0)), 4),
            "cloud_recall": round(float(recall_score(y_true, pred_cloud, zero_division=0)), 4),
            "cloud_brier": round(float(brier_score_loss(y_true, p_cloud)), 4),
            "cloud_log_loss": round(float(log_loss(y_true, np.clip(p_cloud, 1e-12, 1.0 - 1e-12))), 4),
        }
        if edge_mlp is not None and edge_mean is not None and edge_std is not None:
            x_raw = noisy[list(MODEL_INPUT_COLUMNS)].to_numpy(dtype=np.float64)
            x_std = (x_raw - edge_mean) / edge_std
            p_edge = edge_mlp.predict_positive_proba(x_std)
            pred_edge = (p_edge >= 0.50).astype(np.int64)
            rec["edge_recall"] = round(float(recall_score(y_true, pred_edge, zero_division=0)), 4)
            rec["edge_f1"] = round(float(f1_score(y_true, pred_edge, zero_division=0)), 4)
            rec["edge_brier"] = round(float(brier_score_loss(y_true, p_edge)), 4)
        rows.append(rec)
    return rows


def run_running_sanity_probe(
    run_df: pd.DataFrame,
    cloud_bundle: dict[str, Any],
    hr_baseline_bpm: float = 67.0,
) -> dict[str, Any]:
    """Check model monotonicity on unlabeled 10 km runners WITHOUT faking skin_temp as core temp."""
    corr_cols = ["kilometer", "speed", "wbgt", "dry_temp", "relative_humidity", "heart_rate", "skin_temp"]
    corr = run_df[corr_cols].corr().round(3)

    def _probe(body_temp_fixed: float | None, rise_rate: float) -> pd.DataFrame:
        probe = pd.DataFrame(index=run_df.index)
        probe["body_temp_c"] = run_df["skin_temp"] if body_temp_fixed is None else body_temp_fixed
        probe["ambient_temp_c"] = run_df["dry_temp"]
        probe["temp_rise_rate_c_per_min"] = rise_rate
        probe["heart_rate_bpm"] = run_df["heart_rate"]
        probe["hr_delta_bpm"] = probe["heart_rate_bpm"] - hr_baseline_bpm
        probs = _predict_cloud_proba(cloud_bundle, probe)
        return (
            pd.DataFrame({"kilometer": run_df["kilometer"], "p_elevated": probs})
            .groupby("kilometer", as_index=False)
            .mean()
        )

    p375 = _probe(37.5, 0.05)
    p385 = _probe(38.5, 0.08)
    p_skin = _probe(None, 0.05)
    km_phys = run_df.groupby("kilometer")[["heart_rate", "skin_temp", "speed", "wbgt"]].mean().round(2)

    return {
        "caveat": (
            "External running dataset has NO clinical labels and only peripheral skin_temp. "
            "Counterfactual probes hold body_temp_c constant solely to inspect directional response "
            "to rising real running HR and ambient temperature."
        ),
        "hr_baseline_assumed_bpm": hr_baseline_bpm,
        "correlations_with_heart_rate": corr["heart_rate"].to_dict(),
        "correlations_with_skin_temp": corr["skin_temp"].to_dict(),
        "km1_vs_km10_mean_physiology": {
            "km1": km_phys.loc[1].to_dict(),
            "km10": km_phys.loc[10].to_dict(),
        },
        "mean_p_elevated_km1_to_km10": {
            "held_37_5c_km1": round(float(p375.loc[p375["kilometer"] == 1, "p_elevated"].iloc[0]), 4),
            "held_37_5c_km10": round(float(p375.loc[p375["kilometer"] == 10, "p_elevated"].iloc[0]), 4),
            "held_38_5c_km1": round(float(p385.loc[p385["kilometer"] == 1, "p_elevated"].iloc[0]), 4),
            "held_38_5c_km10": round(float(p385.loc[p385["kilometer"] == 10, "p_elevated"].iloc[0]), 4),
            "invalid_skin_temp_proxy_km1": round(float(p_skin.loc[p_skin["kilometer"] == 1, "p_elevated"].iloc[0]), 4),
            "invalid_skin_temp_proxy_km10": round(float(p_skin.loc[p_skin["kilometer"] == 10, "p_elevated"].iloc[0]), 4),
        },
    }


def run_evaluation_audit(write_report: bool = True) -> dict[str, Any]:
    """Run full held-out noise stress test + external running sanity probe."""
    cfg = load_config(DEFAULT_CONFIG_PATH)
    splits = load_splits_json(resolve_path(cfg["paths"]["splits_json"], PROJECT_ROOT))
    df_all, _, _ = load_workbook_sheets(
        resolve_path(cfg["paths"]["raw_excel"], PROJECT_ROOT),
        sensor_sheet=cfg["paths"]["sensor_sheet"],
        dictionary_sheet=cfg["paths"]["dictionary_sheet"],
        summary_sheet=cfg["paths"]["summary_sheet"],
    )
    df_test = df_all[df_all["user_id"].isin(splits.test_users)].reset_index(drop=True)

    cloud_bundle = joblib.load(resolve_path(cfg["paths"]["default_cloud_model"], PROJECT_ROOT))
    edge_mlp = EdgeMLP.from_json(resolve_path(cfg["paths"]["edge_mlp_json"], PROJECT_ROOT))
    scalers = json.loads(resolve_path(cfg["paths"]["scalers_json"], PROJECT_ROOT).read_text(encoding="utf-8"))
    s_edge = scalers["edge_mlp_final_train"]
    edge_mean = np.asarray(s_edge["mean"], dtype=np.float64)
    edge_std = np.asarray(s_edge["std"], dtype=np.float64)

    noise_rows = run_noise_stress_test(df_test, cloud_bundle, edge_mlp, edge_mean, edge_std, random_seed=int(cfg["project"]["random_seed"]))
    run_df, run_meta = load_external_running_dataset()
    probe = run_running_sanity_probe(run_df, cloud_bundle)

    report = {
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "evaluation_split": "5 held-out test users only (data/processed/splits.json)",
        "test_users": splits.test_users,
        "cloud_model": cfg["paths"]["default_cloud_model"],
        "edge_model": cfg["paths"]["edge_mlp_json"],
        "noise_stress_test": noise_rows,
        "external_running_dataset": run_meta,
        "running_sanity_probe": probe,
    }
    if write_report:
        out_path = resolve_path(cfg["paths"]["robustness_audit_json"], PROJECT_ROOT)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    out = run_evaluation_audit(write_report=True)
    print(SYNTHETIC_DISCLAIMER)
    print(f"Evaluated on held-out test users: {out['test_users']}")
    for row in out["noise_stress_test"]:
        print(
            f"  {row['noise_level']:10s} | cloud_f1={row['cloud_f1']:.4f} cloud_rec={row['cloud_recall']:.4f} "
            f"| edge_f1={row.get('edge_f1', float('nan')):.4f} edge_rec={row.get('edge_recall', float('nan')):.4f}"
        )
    print("External running probe:", json.dumps(out["running_sanity_probe"]["mean_p_elevated_km1_to_km10"], indent=2))
