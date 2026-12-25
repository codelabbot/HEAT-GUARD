"""Feature selection, targets, leak-free user splits, and train-fold-only scalers.

Design constraints enforced by this module:
- Primary target: elevated_risk = 1 if heat_stroke_risk_label >= 2 else 0.
  This is a stand-in for the patent's 10-minute-ahead label because the current
  dataset has sparse, irregular per-user time gaps (median 138 min).
- Secondary target: original 4-class heat_stroke_risk_label (comparison only).
- Model inputs: EXACTLY five columns:
    body_temp_c, ambient_temp_c, temp_rise_rate_c_per_min, heart_rate_bpm, hr_delta_bpm
- body_temp_c is already an estimated core temperature; the patent's skin-to-core
  formula is NOT applied again.
- Splits are strictly grouped by user_id: 5 held-out test users, 5-fold GroupKFold
  on the remaining 20 development users.
- Scalers are fit on training folds only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ml.data import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, load_workbook_sheets, resolve_path


MODEL_INPUT_COLUMNS: tuple[str, ...] = (
    "body_temp_c",
    "ambient_temp_c",
    "temp_rise_rate_c_per_min",
    "heart_rate_bpm",
    "hr_delta_bpm",
)


@dataclass(frozen=True)
class FoldSplit:
    """Single GroupKFold split within the 20 development users."""

    fold: int
    train_users: list[str]
    val_users: list[str]
    train_record_ids: list[int]
    val_record_ids: list[int]


@dataclass(frozen=True)
class DatasetSplits:
    """Full user-grouped split specification saved to data/processed/splits.json."""

    random_seed: int
    all_users: list[str]
    dev_users: list[str]
    test_users: list[str]
    test_record_ids: list[int]
    dev_record_ids: list[int]
    edge_mlp_final_train_users: list[str]
    edge_mlp_final_val_users: list[str]
    folds: list[FoldSplit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "random_seed": self.random_seed,
            "target_note": (
                "elevated_risk = 1 if heat_stroke_risk_label >= 2 else 0. "
                "Stand-in for the patent's 10-minute-ahead label; dataset lacks dense per-user trajectories."
            ),
            "all_users": self.all_users,
            "dev_users": self.dev_users,
            "test_users": self.test_users,
            "test_record_ids": self.test_record_ids,
            "dev_record_ids": self.dev_record_ids,
            "edge_mlp_final_train_users": self.edge_mlp_final_train_users,
            "edge_mlp_final_val_users": self.edge_mlp_final_val_users,
            "folds": [
                {
                    "fold": f.fold,
                    "train_users": f.train_users,
                    "val_users": f.val_users,
                    "train_record_ids": f.train_record_ids,
                    "val_record_ids": f.val_record_ids,
                }
                for f in self.folds
            ],
        }


def build_feature_matrix(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return strict 5-column X, primary binary target, secondary 4-class target, and user_ids."""
    fcfg = config["features"]
    requested = list(fcfg["model_inputs"])
    if tuple(requested) != MODEL_INPUT_COLUMNS:
        raise ValueError(
            f"Config model_inputs must be exactly {list(MODEL_INPUT_COLUMNS)}; got {requested}"
        )
    if fcfg.get("apply_skin_to_core_formula", False):
        raise ValueError("body_temp_c is already estimated core temp; skin-to-core formula must stay disabled.")

    excluded = set(fcfg["excluded_columns"])
    overlap = set(requested) & excluded
    if overlap:
        raise ValueError(f"Feature/exclusion overlap detected: {sorted(overlap)}")

    missing = [c for c in requested if c not in df.columns]
    if missing:
        raise KeyError(f"Required input columns missing from DataFrame: {missing}")

    X = df[requested].copy().astype(np.float64)
    y_multiclass = df[str(fcfg["secondary_target"])].to_numpy(dtype=np.int64)
    y_binary = (y_multiclass >= 2).astype(np.int64)
    users = df["user_id"].to_numpy(dtype=str)
    return X, y_binary, y_multiclass, users


def create_user_splits(df: pd.DataFrame, config: dict[str, Any]) -> DatasetSplits:
    """Create reproducible user-grouped holdout (5 test users) and 5-fold GroupKFold on 20 dev users."""
    scfg = config["splits"]
    seed = int(scfg["random_seed"])
    group_col = str(scfg["group_column"])
    n_test_users = int(scfg["holdout_test_users_count"])
    n_folds = int(scfg["dev_cv_folds"])
    n_mlp_val = int(scfg["edge_mlp_final_val_users_count"])

    all_users = sorted(df[group_col].astype(str).unique().tolist())
    rng = np.random.default_rng(seed)
    shuffled = all_users.copy()
    rng.shuffle(shuffled)

    test_users = sorted(shuffled[:n_test_users])
    dev_users = sorted(shuffled[n_test_users:])

    # Internal user holdout (within dev_users ONLY) for EdgeMLP final early stopping
    mlp_perm = dev_users.copy()
    rng.shuffle(mlp_perm)
    mlp_val_users = sorted(mlp_perm[:n_mlp_val])
    mlp_train_users = sorted(mlp_perm[n_mlp_val:])

    dev_df = df[df[group_col].astype(str).isin(dev_users)].reset_index(drop=True)
    test_df = df[df[group_col].astype(str).isin(test_users)].reset_index(drop=True)

    gkf = GroupKFold(n_splits=n_folds)
    folds: list[FoldSplit] = []
    for fold_idx, (tr_pos, va_pos) in enumerate(
        gkf.split(dev_df, groups=dev_df[group_col].astype(str).to_numpy())
    ):
        tr_users = sorted(dev_df.iloc[tr_pos][group_col].astype(str).unique().tolist())
        va_users = sorted(dev_df.iloc[va_pos][group_col].astype(str).unique().tolist())
        tr_ids = sorted(int(x) for x in dev_df.iloc[tr_pos]["record_id"].tolist())
        va_ids = sorted(int(x) for x in dev_df.iloc[va_pos]["record_id"].tolist())
        folds.append(
            FoldSplit(
                fold=fold_idx,
                train_users=tr_users,
                val_users=va_users,
                train_record_ids=tr_ids,
                val_record_ids=va_ids,
            )
        )

    splits = DatasetSplits(
        random_seed=seed,
        all_users=all_users,
        dev_users=dev_users,
        test_users=test_users,
        test_record_ids=sorted(int(x) for x in test_df["record_id"].tolist()),
        dev_record_ids=sorted(int(x) for x in dev_df["record_id"].tolist()),
        edge_mlp_final_train_users=mlp_train_users,
        edge_mlp_final_val_users=mlp_val_users,
        folds=folds,
    )
    assert_no_user_leakage(splits, df)
    return splits


def assert_no_user_leakage(splits: DatasetSplits, df: pd.DataFrame) -> None:
    """Fail loudly if any user or record_id overlaps across incompatible split sides."""
    dev_set = set(splits.dev_users)
    test_set = set(splits.test_users)
    all_set = set(splits.all_users)

    if dev_set & test_set:
        raise AssertionError(f"User leakage between dev and test: {sorted(dev_set & test_set)}")
    if (dev_set | test_set) != all_set:
        raise AssertionError("dev_users union test_users does not equal all_users.")

    if set(splits.dev_record_ids) & set(splits.test_record_ids):
        raise AssertionError("Record ID overlap between dev and test sets.")

    mlp_tr = set(splits.edge_mlp_final_train_users)
    mlp_va = set(splits.edge_mlp_final_val_users)
    if mlp_tr & mlp_va:
        raise AssertionError(f"EdgeMLP internal train/val user overlap: {sorted(mlp_tr & mlp_va)}")
    if (mlp_tr | mlp_va) != dev_set:
        raise AssertionError("EdgeMLP internal split must partition dev_users only.")
    if (mlp_tr | mlp_va) & test_set:
        raise AssertionError("EdgeMLP internal split touches held-out test users!")

    seen_val_users: set[str] = set()
    id_to_user = dict(zip(df["record_id"].astype(int).tolist(), df["user_id"].astype(str).tolist()))
    for fold in splits.folds:
        tr_u = set(fold.train_users)
        va_u = set(fold.val_users)
        if tr_u & va_u:
            raise AssertionError(f"Fold {fold.fold} train/val user overlap: {sorted(tr_u & va_u)}")
        if (tr_u | va_u) != dev_set:
            raise AssertionError(f"Fold {fold.fold} does not partition dev_users exactly.")
        if (tr_u | va_u) & test_set:
            raise AssertionError(f"Fold {fold.fold} includes held-out test users!")
        if seen_val_users & va_u:
            raise AssertionError(f"Fold {fold.fold} repeats validation users across folds!")
        seen_val_users |= va_u

        tr_id_users = {id_to_user[i] for i in fold.train_record_ids}
        va_id_users = {id_to_user[i] for i in fold.val_record_ids}
        if tr_id_users != tr_u or va_id_users != va_u:
            raise AssertionError(f"Fold {fold.fold} record_ids do not match declared user sets.")

    if seen_val_users != dev_set:
        raise AssertionError("Union of fold validation users does not cover all dev_users.")


def fit_fold_scalers(
    df: pd.DataFrame,
    splits: DatasetSplits,
    feature_names: list[str],
) -> dict[str, Any]:
    """Fit StandardScaler and median imputers on training data ONLY for every fold and full dev."""
    by_rec = df.set_index("record_id")
    scaler_bundle: dict[str, Any] = {
        "feature_names": feature_names,
        "scaler_type": "StandardScaler",
        "fit_policy": "training_fold_only",
        "folds": {},
    }

    for fold in splits.folds:
        X_tr = by_rec.loc[fold.train_record_ids, feature_names].to_numpy(dtype=np.float64)
        scaler = StandardScaler().fit(X_tr)
        medians = np.median(X_tr, axis=0)
        scaler_bundle["folds"][str(fold.fold)] = {
            "train_users": fold.train_users,
            "val_users": fold.val_users,
            "mean": [float(v) for v in scaler.mean_],
            "std": [float(v) for v in scaler.scale_],
            "train_median": [float(v) for v in medians],
            "n_train_rows": int(X_tr.shape[0]),
        }

    # Final dev-only scaler (20 dev users — NEVER includes the 5 held-out test users)
    X_dev = by_rec.loc[splits.dev_record_ids, feature_names].to_numpy(dtype=np.float64)
    dev_scaler = StandardScaler().fit(X_dev)
    scaler_bundle["dev_full"] = {
        "fit_users": splits.dev_users,
        "mean": [float(v) for v in dev_scaler.mean_],
        "std": [float(v) for v in dev_scaler.scale_],
        "train_median": [float(v) for v in np.median(X_dev, axis=0)],
        "n_train_rows": int(X_dev.shape[0]),
    }

    # Internal EdgeMLP 16-user train scaler (for final early-stopped model)
    mlp_tr_ids = df.loc[df["user_id"].isin(splits.edge_mlp_final_train_users), "record_id"].astype(int).tolist()
    X_mlp_tr = by_rec.loc[mlp_tr_ids, feature_names].to_numpy(dtype=np.float64)
    mlp_scaler = StandardScaler().fit(X_mlp_tr)
    scaler_bundle["edge_mlp_final_train"] = {
        "fit_users": splits.edge_mlp_final_train_users,
        "val_users": splits.edge_mlp_final_val_users,
        "mean": [float(v) for v in mlp_scaler.mean_],
        "std": [float(v) for v in mlp_scaler.scale_],
        "train_median": [float(v) for v in np.median(X_mlp_tr, axis=0)],
        "n_train_rows": int(X_mlp_tr.shape[0]),
    }
    return scaler_bundle


def save_json(payload: dict[str, Any], path: Path) -> Path:
    """Save JSON artifact with readable indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_splits_json(path: Path) -> DatasetSplits:
    """Reload DatasetSplits from disk."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    folds = [
        FoldSplit(
            fold=int(f["fold"]),
            train_users=list(f["train_users"]),
            val_users=list(f["val_users"]),
            train_record_ids=[int(x) for x in f["train_record_ids"]],
            val_record_ids=[int(x) for x in f["val_record_ids"]],
        )
        for f in raw["folds"]
    ]
    return DatasetSplits(
        random_seed=int(raw["random_seed"]),
        all_users=list(raw["all_users"]),
        dev_users=list(raw["dev_users"]),
        test_users=list(raw["test_users"]),
        test_record_ids=[int(x) for x in raw["test_record_ids"]],
        dev_record_ids=[int(x) for x in raw["dev_record_ids"]],
        edge_mlp_final_train_users=list(raw["edge_mlp_final_train_users"]),
        edge_mlp_final_val_users=list(raw["edge_mlp_final_val_users"]),
        folds=folds,
    )


def prepare_and_save_splits_and_scalers(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> tuple[pd.DataFrame, DatasetSplits, dict[str, Any]]:
    """Build splits and train-fold-only scalers, saving both to disk."""
    cfg = load_config(config_path)
    excel_path = resolve_path(cfg["paths"]["raw_excel"], PROJECT_ROOT)
    sensor_df, _, _ = load_workbook_sheets(
        excel_path,
        sensor_sheet=cfg["paths"]["sensor_sheet"],
        dictionary_sheet=cfg["paths"]["dictionary_sheet"],
        summary_sheet=cfg["paths"]["summary_sheet"],
    )
    feature_names = list(cfg["features"]["model_inputs"])
    build_feature_matrix(sensor_df, cfg)  # validates strict 5-feature contract
    splits = create_user_splits(sensor_df, cfg)
    scalers = fit_fold_scalers(sensor_df, splits, feature_names)

    save_json(splits.to_dict(), resolve_path(cfg["paths"]["splits_json"], PROJECT_ROOT))
    save_json(scalers, resolve_path(cfg["paths"]["scalers_json"], PROJECT_ROOT))
    return sensor_df, splits, scalers


if __name__ == "__main__":
    df_, sp_, sc_ = prepare_and_save_splits_and_scalers()
    print(f"Saved splits: dev={len(sp_.dev_users)} users ({len(sp_.dev_record_ids)} rows), "
          f"test={len(sp_.test_users)} users ({len(sp_.test_record_ids)} rows)")
    print(f"Held-out test users: {sp_.test_users}")
    print(f"EdgeMLP internal train/val users: {len(sp_.edge_mlp_final_train_users)} / {len(sp_.edge_mlp_final_val_users)}")
    print(f"Scalers saved for features: {sc_['feature_names']}")
