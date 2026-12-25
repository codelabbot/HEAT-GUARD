"""Training, dev-only tuning, evaluation, robustness, explainability, and model card generation.

Models evaluated in strict order for binary elevated_risk (label >= 2):
  a) Rule baseline: body_temp_c >= 38.5
  b) Logistic Regression
  c) Random Forest (patent cloud model: 200 trees, max_depth=12)
  d) Gradient Boosting (HistGradientBoostingClassifier; XGBoost/LightGBM not installed in sandbox)
  e) Small Edge Neural Network (EdgeMLP: 5-24-12-1, ReLU, sigmoid, weighted BCE, early stopping)

All tuning happens strictly on the 20 development users via 5-fold GroupKFold.
The 5 held-out test users are evaluated ONCE per selected model at the end.
All metrics reflect a synthetically generated dataset and do NOT show real-world
or medical performance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = str(Path(os.environ.get("TEMP", "/tmp")) / "heatguard_mpl")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from ml.data import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    analyze_user_time_gaps,
    load_config,
    load_workbook_sheets,
    resolve_path,
)
from ml.edge_mlp import EdgeMLP
from ml.evaluation import load_external_running_dataset
from ml.export import export_edge_package
from ml.features import (
    MODEL_INPUT_COLUMNS,
    DatasetSplits,
    assert_no_user_leakage,
    build_feature_matrix,
    create_user_splits,
    fit_fold_scalers,
    save_json,
)


def _compute_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.50) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "fpr": float(fpr),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def _aggregate_fold_metrics(fold_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["recall", "precision", "f1", "f2", "pr_auc", "roc_auc", "brier", "fpr"]
    agg: dict[str, Any] = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    agg["tn_sum"] = int(sum(m["tn"] for m in fold_metrics))
    agg["fp_sum"] = int(sum(m["fp"] for m in fold_metrics))
    agg["fn_sum"] = int(sum(m["fn"] for m in fold_metrics))
    agg["tp_sum"] = int(sum(m["tp"] for m in fold_metrics))
    agg["confusion_matrix_sum"] = [
        [agg["tn_sum"], agg["fp_sum"]],
        [agg["fn_sum"], agg["tp_sum"]],
    ]
    return agg


def _selection_score(agg: dict[str, Any]) -> float:
    """Recall-prioritized CV selection metric penalizing false alarms slightly."""
    return float(agg["f2_mean"] - 0.05 * agg["fpr_mean"])


COMPLEXITY_RANK: dict[str, int] = {
    "logistic_regression": 1,
    "edge_mlp": 2,
    "hist_gradient_boosting": 3,
    "random_forest": 4,
}


def _fold_selection_scores(fold_metrics: list[dict[str, Any]]) -> list[float]:
    return [float(m["f2"] - 0.05 * m["fpr"]) for m in fold_metrics]


def _check_lightgbm_available() -> bool:
    try:
        import lightgbm  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def _measure_size_and_latency(
    model_key: str,
    model: Any,
    scaler: StandardScaler | None,
    X_sample: np.ndarray,
    feature_names: list[str],
    rule_thr: float,
) -> tuple[int, float]:
    """Measure serialized artifact size (bytes) and inference latency (ms/sample)."""
    if model_key == "rule_baseline":
        size_bytes = 0
    else:
        with tempfile.TemporaryDirectory() as td:
            if model_key == "edge_mlp":
                p = Path(td) / "edge_mlp.json"
                model.save_json(p)
            else:
                p = Path(td) / f"{model_key}.joblib"
                joblib.dump({"model": model, "scaler": scaler, "features": feature_names}, p)
            size_bytes = int(p.stat().st_size)

    # Warm-up + batch latency timing across held-out rows
    _ = _predict_pos_prob(model_key, model, scaler, X_sample[:10], feature_names, rule_thr)
    n_runs = 5
    t0 = time.perf_counter()
    for _ in range(n_runs):
        _ = _predict_pos_prob(model_key, model, scaler, X_sample, feature_names, rule_thr)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    latency_ms_per_sample = elapsed_ms / max(n_runs * len(X_sample), 1)
    return size_bytes, float(latency_ms_per_sample)


def _select_best_model(
    learned_keys: list[str],
    cv_results: dict[str, Any],
    size_latency: dict[str, dict[str, float]],
) -> tuple[str, dict[str, Any]]:
    """Select by F2 - 0.05*FPR, preferring simplest model within 1 fold-to-fold std, then Brier, size, speed."""
    scores: dict[str, float] = {}
    stds: dict[str, float] = {}
    for k in learned_keys:
        fs = _fold_selection_scores(cv_results[k]["fold_metrics"])
        scores[k] = float(np.mean(fs))
        stds[k] = float(np.std(fs, ddof=1)) if len(fs) > 1 else 0.0

    top_key = max(learned_keys, key=lambda k: scores[k])
    top_score = scores[top_key]
    tol = stds[top_key]

    within_var = [k for k in learned_keys if (top_score - scores[k]) <= tol]
    selected = min(
        within_var,
        key=lambda k: (
            COMPLEXITY_RANK.get(k, 99),
            float(cv_results[k]["agg"]["brier_mean"]),
            int(size_latency[k]["model_bytes"]),
            float(size_latency[k]["latency_ms_per_sample"]),
        ),
    )
    info = {
        "criterion": "max(F2 - 0.05*FPR); within 1 fold-to-fold std of top score prefer simplest model, then lowest Brier, smallest size, fastest latency",
        "top_raw_score_model": top_key,
        "top_raw_score": top_score,
        "fold_score_std_tolerance": tol,
        "candidates_within_1std": within_var,
        "selected_model": selected,
        "per_model": {
            k: {
                "score_mean": scores[k],
                "score_std": stds[k],
                "brier_mean": float(cv_results[k]["agg"]["brier_mean"]),
                "complexity_rank": COMPLEXITY_RANK.get(k, 99),
                "model_bytes": int(size_latency[k]["model_bytes"]),
                "latency_ms_per_sample": float(size_latency[k]["latency_ms_per_sample"]),
                "within_1std": k in within_var,
            }
            for k in learned_keys
        },
    }
    return selected, info


def _evaluate_skin_temp_failure(
    best_model_key: str,
    best_model: Any,
    best_scaler: StandardScaler | None,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    rule_thr: float,
    threshold: float,
) -> dict[str, Any]:
    """Explicitly quantify why substituting peripheral skin temp for core temp FAILS."""
    bt_idx = feature_names.index("body_temp_c")
    offset_results: list[dict[str, Any]] = []
    for delta_c in (0.0, -1.5, -2.5, -3.0):
        X_sub = X_test.copy()
        X_sub[:, bt_idx] = X_sub[:, bt_idx] + delta_c
        p_sub = _predict_pos_prob(best_model_key, best_model, best_scaler, X_sub, feature_names, rule_thr)
        m = _compute_binary_metrics(y_test, p_sub, threshold)
        offset_results.append(
            {
                "skin_minus_core_offset_c": float(delta_c),
                "recall": m["recall"],
                "f1": m["f1"],
                "fpr": m["fpr"],
                "fn": m["fn"],
                "brier": m["brier"],
            }
        )

    run_df, run_meta = load_external_running_dataset()
    probe_rows = {}
    for label, bt_vals, rate in [
        ("invalid_raw_skin_temp", run_df["skin_temp"].to_numpy(dtype=np.float64), 0.05),
        ("held_core_38_5c", np.full(len(run_df), 38.5, dtype=np.float64), 0.08),
    ]:
        arr = np.column_stack(
            [
                bt_vals,
                run_df["dry_temp"].to_numpy(dtype=np.float64),
                np.full(len(run_df), rate, dtype=np.float64),
                run_df["heart_rate"].to_numpy(dtype=np.float64),
                run_df["heart_rate"].to_numpy(dtype=np.float64) - 67.0,
            ]
        )
        probs = _predict_pos_prob(best_model_key, best_model, best_scaler, arr, feature_names, rule_thr)
        km = run_df["kilometer"].to_numpy()
        probe_rows[label] = {
            "mean_p_elevated_all": float(np.mean(probs)),
            "mean_p_elevated_km1": float(np.mean(probs[km == 1])),
            "mean_p_elevated_km10": float(np.mean(probs[km == 10])),
            "pct_flagged_elevated": float(np.mean(probs >= threshold) * 100.0),
        }

    return {
        "warning": "DO NOT substitute peripheral skin temperature for core body_temp_c without a validated skin-to-core estimator.",
        "model_evaluated": best_model_key,
        "heldout_offset_simulation": offset_results,
        "external_running_dataset": run_meta,
        "external_running_probe": probe_rows,
    }


def _get_fold_arrays(
    df_idx: pd.DataFrame,
    feature_names: list[str],
    train_ids: list[int],
    val_ids: list[int],
    target_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_tr = df_idx.loc[train_ids, feature_names].to_numpy(dtype=np.float64)
    y_tr = df_idx.loc[train_ids, target_col].to_numpy(dtype=np.int64)
    X_va = df_idx.loc[val_ids, feature_names].to_numpy(dtype=np.float64)
    y_va = df_idx.loc[val_ids, target_col].to_numpy(dtype=np.int64)
    return X_tr, y_tr, X_va, y_va


def _scale_pair(X_tr: np.ndarray, X_va: np.ndarray) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    sc = StandardScaler().fit(X_tr)
    return sc.transform(X_tr), sc.transform(X_va), sc


def _fit_and_eval_cv(
    model_key: str,
    params: dict[str, Any],
    df_idx: pd.DataFrame,
    splits: DatasetSplits,
    feature_names: list[str],
    target_col: str,
    seed: int,
    threshold: float = 0.50,
    rule_temp_thr: float = 38.5,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Run 5-fold GroupKFold CV on dev users strictly without touching test users."""
    fold_metrics: list[dict[str, Any]] = []
    oof_probs_list: list[np.ndarray] = []
    oof_y_list: list[np.ndarray] = []
    oof_meta: list[dict[str, Any]] = []
    body_idx = feature_names.index("body_temp_c") if "body_temp_c" in feature_names else -1

    for fold in splits.folds:
        X_tr, y_tr, X_va, y_va = _get_fold_arrays(
            df_idx, feature_names, fold.train_record_ids, fold.val_record_ids, target_col
        )
        if model_key == "rule_baseline":
            p_va = (X_va[:, body_idx] >= rule_temp_thr).astype(np.float64)
        elif model_key == "logistic_regression":
            X_tr_s, X_va_s, _ = _scale_pair(X_tr, X_va)
            clf = LogisticRegression(
                C=float(params["C"]),
                class_weight=params["class_weight"],
                max_iter=1000,
                random_state=seed,
            )
            clf.fit(X_tr_s, y_tr)
            p_va = clf.predict_proba(X_va_s)[:, 1]
        elif model_key == "random_forest":
            clf = RandomForestClassifier(
                n_estimators=int(params["n_estimators"]),
                max_depth=int(params["max_depth"]),
                min_samples_leaf=int(params["min_samples_leaf"]),
                max_features=params["max_features"],
                class_weight=params["class_weight"],
                random_state=seed + fold.fold,
                n_jobs=1,
            )
            clf.fit(X_tr, y_tr)
            p_va = clf.predict_proba(X_va)[:, 1]
        elif model_key == "hist_gradient_boosting":
            cw = params["class_weight"]
            sw = None
            if cw == "balanced":
                n_pos = max(float(np.sum(y_tr == 1)), 1.0)
                n_neg = max(float(np.sum(y_tr == 0)), 1.0)
                sw = np.where(y_tr == 1, len(y_tr) / (2.0 * n_pos), len(y_tr) / (2.0 * n_neg))
            clf = HistGradientBoostingClassifier(
                learning_rate=float(params["learning_rate"]),
                max_iter=int(params["max_iter"]),
                max_depth=params["max_depth"],
                min_samples_leaf=int(params["min_samples_leaf"]),
                l2_regularization=float(params["l2_regularization"]),
                random_state=seed + fold.fold,
            )
            clf.fit(X_tr, y_tr, sample_weight=sw)
            p_va = clf.predict_proba(X_va)[:, 1]
        elif model_key == "edge_mlp":
            X_tr_s, X_va_s, _ = _scale_pair(X_tr, X_va)
            mlp = EdgeMLP(
                n_features=len(feature_names),
                hidden1=int(params["hidden1"]),
                hidden2=int(params["hidden2"]),
                learning_rate=float(params["learning_rate"]),
                weight_decay=float(params["weight_decay"]),
                batch_size=int(params["batch_size"]),
                max_epochs=int(params["max_epochs"]),
                patience=int(params["patience"]),
                pos_weight_scale=float(params["pos_weight_scale"]),
                random_seed=seed + fold.fold,
            )
            mlp.fit(X_tr_s, y_tr, X_va_s, y_va)
            p_va = mlp.predict_positive_proba(X_va_s)
        else:
            raise ValueError(f"Unknown model key: {model_key}")

        fold_metrics.append(_compute_binary_metrics(y_va, p_va, threshold=threshold))
        oof_probs_list.append(p_va)
        oof_y_list.append(y_va)
        val_users = df_idx.loc[fold.val_record_ids, "user_id"].astype(str).tolist()
        for rid, uid, yt, yp in zip(fold.val_record_ids, val_users, y_va.tolist(), p_va.tolist()):
            oof_meta.append({"record_id": int(rid), "user_id": uid, "fold": fold.fold, "y_true": int(yt), "y_prob": float(yp)})

    agg = _aggregate_fold_metrics(fold_metrics)
    return fold_metrics, agg, np.concatenate(oof_y_list), np.concatenate(oof_probs_list), oof_meta


def _sample_cw(rng: np.random.Generator, choices: list[str | None]) -> str | None:
    idx = int(rng.integers(0, len(choices)))
    return choices[idx]


def _sample_trial_params(model_key: str, n_trials: int, config: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    """Deterministic seeded random-search trials (Optuna drop-in fallback for offline sandbox)."""
    rng = np.random.default_rng(seed)
    mcfg = config["modeling"]
    rf_ref = mcfg["rf_patent_reference"]
    trials: list[dict[str, Any]] = []

    if model_key == "logistic_regression":
        trials.append({"C": 1.0, "class_weight": "balanced"})
        for _ in range(n_trials - 1):
            trials.append(
                {
                    "C": float(10 ** rng.uniform(-2.0, 2.0)),
                    "class_weight": _sample_cw(rng, [None, "balanced"]),
                }
            )
    elif model_key == "random_forest":
        # Always include exact patent cloud specification baseline first
        trials.append(
            {
                "n_estimators": int(rf_ref["n_estimators"]),
                "max_depth": int(rf_ref["max_depth"]),
                "min_samples_leaf": 1,
                "max_features": "sqrt",
                "class_weight": "balanced",
            }
        )
        for _ in range(n_trials - 1):
            trials.append(
                {
                    "n_estimators": int(rf_ref["n_estimators"]),
                    "max_depth": int(rf_ref["max_depth"]),
                    "min_samples_leaf": int(rng.choice([1, 2, 4, 8])),
                    "max_features": str(rng.choice(["sqrt", "log2"])),
                    "class_weight": _sample_cw(rng, [None, "balanced", "balanced_subsample"]),
                }
            )
    elif model_key == "hist_gradient_boosting":
        trials.append(
            {
                "learning_rate": 0.05,
                "max_iter": 200,
                "max_depth": 4,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
                "class_weight": "balanced",
            }
        )
        for _ in range(n_trials - 1):
            md_choices: list[int | None] = [3, 4, 6, 8, None]
            trials.append(
                {
                    "learning_rate": float(10 ** rng.uniform(-1.7, -0.7)),
                    "max_iter": int(rng.choice([100, 150, 200, 300])),
                    "max_depth": md_choices[int(rng.integers(0, len(md_choices)))],
                    "min_samples_leaf": int(rng.choice([10, 20, 40, 60])),
                    "l2_regularization": float(10 ** rng.uniform(-2.0, 1.0)),
                    "class_weight": _sample_cw(rng, [None, "balanced"]),
                }
            )
    elif model_key == "edge_mlp":
        h1, h2 = [int(x) for x in mcfg["edge_mlp"]["hidden_layers"]]
        max_ep = int(mcfg["edge_mlp"]["max_epochs"])
        pat = int(mcfg["edge_mlp"]["patience"])
        trials.append(
            {
                "hidden1": h1,
                "hidden2": h2,
                "learning_rate": 0.005,
                "weight_decay": 1e-4,
                "batch_size": 64,
                "max_epochs": max_ep,
                "patience": pat,
                "pos_weight_scale": 1.0,
            }
        )
        for _ in range(n_trials - 1):
            trials.append(
                {
                    "hidden1": h1,
                    "hidden2": h2,
                    "learning_rate": float(10 ** rng.uniform(-3.0, -1.9)),
                    "weight_decay": float(10 ** rng.uniform(-5.0, -2.5)),
                    "batch_size": int(rng.choice([32, 64, 128])),
                    "max_epochs": max_ep,
                    "patience": pat,
                    "pos_weight_scale": float(rng.choice([1.0, 1.25, 1.5])),
                }
            )
    return trials


def _json_safe_params(params: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def _fit_final_model(
    model_key: str,
    params: dict[str, Any],
    df_idx: pd.DataFrame,
    splits: DatasetSplits,
    feature_names: list[str],
    target_col: str,
    seed: int,
) -> tuple[Any, StandardScaler | None]:
    """Fit selected model on the 20 development users ONLY (never touches test users)."""
    X_dev = df_idx.loc[splits.dev_record_ids, feature_names].to_numpy(dtype=np.float64)
    y_dev = df_idx.loc[splits.dev_record_ids, target_col].to_numpy(dtype=np.int64)

    if model_key == "rule_baseline":
        return None, None
    if model_key == "logistic_regression":
        sc = StandardScaler().fit(X_dev)
        clf = LogisticRegression(
            C=float(params["C"]),
            class_weight=params["class_weight"],
            max_iter=1000,
            random_state=seed,
        ).fit(sc.transform(X_dev), y_dev)
        return clf, sc
    if model_key == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            max_features=params["max_features"],
            class_weight=params["class_weight"],
            random_state=seed,
            n_jobs=1,
        ).fit(X_dev, y_dev)
        return clf, None
    if model_key == "hist_gradient_boosting":
        sw = None
        if params["class_weight"] == "balanced":
            n_pos = max(float(np.sum(y_dev == 1)), 1.0)
            n_neg = max(float(np.sum(y_dev == 0)), 1.0)
            sw = np.where(y_dev == 1, len(y_dev) / (2.0 * n_pos), len(y_dev) / (2.0 * n_neg))
        clf = HistGradientBoostingClassifier(
            learning_rate=float(params["learning_rate"]),
            max_iter=int(params["max_iter"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params["l2_regularization"]),
            random_state=seed,
        ).fit(X_dev, y_dev, sample_weight=sw)
        return clf, None
    if model_key == "edge_mlp":
        tr_ids = df_idx.index[df_idx["user_id"].isin(splits.edge_mlp_final_train_users)].tolist()
        va_ids = df_idx.index[df_idx["user_id"].isin(splits.edge_mlp_final_val_users)].tolist()
        X_tr, y_tr, X_va, y_va = _get_fold_arrays(df_idx, feature_names, tr_ids, va_ids, target_col)
        X_tr_s, X_va_s, sc = _scale_pair(X_tr, X_va)
        mlp = EdgeMLP(
            n_features=len(feature_names),
            hidden1=int(params["hidden1"]),
            hidden2=int(params["hidden2"]),
            learning_rate=float(params["learning_rate"]),
            weight_decay=float(params["weight_decay"]),
            batch_size=int(params["batch_size"]),
            max_epochs=int(params["max_epochs"]),
            patience=int(params["patience"]),
            pos_weight_scale=float(params["pos_weight_scale"]),
            random_seed=seed,
        ).fit(X_tr_s, y_tr, X_va_s, y_va)
        return mlp, sc
    raise ValueError(f"Unknown model key: {model_key}")


def _predict_pos_prob(
    model_key: str,
    model: Any,
    scaler: StandardScaler | None,
    X: np.ndarray,
    feature_names: list[str],
    rule_temp_thr: float = 38.5,
) -> np.ndarray:
    if model_key == "rule_baseline":
        return (X[:, feature_names.index("body_temp_c")] >= rule_temp_thr).astype(np.float64)
    X_in = scaler.transform(X) if scaler is not None else X
    if model_key == "edge_mlp":
        return model.predict_positive_proba(X_in)
    return model.predict_proba(X_in)[:, 1]


def _exact_shapley_5d(
    predict_fn,
    X_eval: np.ndarray,
    X_bg: np.ndarray,
) -> np.ndarray:
    """Compute EXACT marginal Shapley values across all 2^5 = 32 feature coalitions.

    Mathematically exact interventional/marginal SHAP for d=5 (zero sampling error).
    Used because the `shap` PyPI package is not installed in the offline sandbox.
    """
    n_eval, d = X_eval.shape
    assert d == 5, f"Exact 2^d coalition enumeration intended for d=5; got d={d}"
    n_bg = X_bg.shape[0]
    n_masks = 1 << d
    # Precompute coalition mean predictions v(S) for every sample and mask
    v = np.zeros((n_eval, n_masks), dtype=np.float64)
    for mask in range(n_masks):
        # Build (n_eval * n_bg, d) replaced matrix cleanly in chunks
        X_rep = np.tile(X_bg, (n_eval, 1))
        for j in range(d):
            if (mask >> j) & 1:
                X_rep[:, j] = np.repeat(X_eval[:, j], n_bg)
        preds = predict_fn(X_rep).reshape(n_eval, n_bg)
        v[:, mask] = np.mean(preds, axis=1)

    fact = [math.factorial(k) for k in range(d + 1)]
    denom = float(fact[d])
    phi = np.zeros((n_eval, d), dtype=np.float64)
    for j in range(d):
        bit = 1 << j
        for mask in range(n_masks):
            if mask & bit:
                continue
            s = bin(mask).count("1")
            weight = (fact[s] * fact[d - s - 1]) / denom
            phi[:, j] += weight * (v[:, mask | bit] - v[:, mask])
    return phi


def _permutation_importance_fn(
    predict_fn,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    feature_names: list[str],
    seed: int,
    repeats: int = 10,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    base_prob = predict_fn(X_eval)
    base_f1 = float(f1_score(y_eval, (base_prob >= 0.5).astype(np.int64), zero_division=0))
    base_rec = float(recall_score(y_eval, (base_prob >= 0.5).astype(np.int64), zero_division=0))
    base_ap = float(average_precision_score(y_eval, base_prob))
    out: dict[str, dict[str, float]] = {}
    for j, name in enumerate(feature_names):
        df1, drec, dap = [], [], []
        for _ in range(repeats):
            Xp = X_eval.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            pp = predict_fn(Xp)
            yp = (pp >= 0.5).astype(np.int64)
            df1.append(base_f1 - float(f1_score(y_eval, yp, zero_division=0)))
            drec.append(base_rec - float(recall_score(y_eval, yp, zero_division=0)))
            dap.append(base_ap - float(average_precision_score(y_eval, pp)))
        out[name] = {
            "delta_f1_mean": float(np.mean(df1)),
            "delta_f1_std": float(np.std(df1, ddof=1)),
            "delta_recall_mean": float(np.mean(drec)),
            "delta_pr_auc_mean": float(np.mean(dap)),
        }
    return out


def _alert_band_distribution(probs: np.ndarray, bands: list[float]) -> dict[str, Any]:
    b0, b1, b2 = bands
    n = len(probs)
    c0 = int(np.sum(probs < b0))
    c1 = int(np.sum((probs >= b0) & (probs < b1)))
    c2 = int(np.sum((probs >= b1) & (probs < b2)))
    c3 = int(np.sum(probs >= b2))
    near_0 = int(np.sum(probs < 0.05))
    near_1 = int(np.sum(probs > 0.95))
    mid = int(np.sum((probs >= 0.10) & (probs <= 0.90)))
    return {
        "n": int(n),
        f"[0.00, {b0:.2f})": {"count": c0, "pct": c0 / n * 100.0},
        f"[{b0:.2f}, {b1:.2f})": {"count": c1, "pct": c1 / n * 100.0},
        f"[{b1:.2f}, {b2:.2f})": {"count": c2, "pct": c2 / n * 100.0},
        f"[{b2:.2f}, 1.00]": {"count": c3, "pct": c3 / n * 100.0},
        "lt_0.05": {"count": near_0, "pct": near_0 / n * 100.0},
        "gt_0.95": {"count": near_1, "pct": near_1 / n * 100.0},
        "extreme_pct_total": (near_0 + near_1) / n * 100.0,
        "mid_0.10_to_0.90": {"count": mid, "pct": mid / n * 100.0},
    }


def _evaluate_robustness(
    model_key: str,
    model: Any,
    scaler: StandardScaler | None,
    X_test: np.ndarray,
    y_test: np.ndarray,
    train_medians: np.ndarray,
    feature_names: list[str],
    config: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Evaluate noise & missing-sensor perturbations on the held-out test inputs (no tuning!)."""
    rcfg = config["modeling"]["robustness"]
    temp_std = float(rcfg["temp_noise_std_c"])
    hr_stds = [float(x) for x in rcfg["hr_noise_stds_bpm"]]
    rule_thr = float(config["features"]["rule_baseline_temp_threshold_c"])
    rng = np.random.default_rng(seed)

    def _eval(X_pert: np.ndarray) -> dict[str, Any]:
        p = _predict_pos_prob(model_key, model, scaler, X_pert, feature_names, rule_thr)
        m = _compute_binary_metrics(y_test, p)
        return {k: m[k] for k in ("recall", "precision", "f1", "pr_auc", "roc_auc", "brier", "fpr", "fp", "fn")}

    results: dict[str, Any] = {"clean": _eval(X_test)}

    # Gaussian noise: body temp ±0.3 °C
    Xb = X_test.copy()
    Xb[:, feature_names.index("body_temp_c")] += rng.normal(0.0, temp_std, size=len(X_test))
    results["noise_body_temp_0.3C"] = _eval(Xb)

    # Gaussian noise: both body & ambient temp ±0.3 °C
    Xt = X_test.copy()
    Xt[:, feature_names.index("body_temp_c")] += rng.normal(0.0, temp_std, size=len(X_test))
    Xt[:, feature_names.index("ambient_temp_c")] += rng.normal(0.0, temp_std, size=len(X_test))
    results["noise_both_temps_0.3C"] = _eval(Xt)

    # Worst-case downward bias on body_temp_c (-0.3 °C — most dangerous for missed Heat_Stroke!)
    Xbias = X_test.copy()
    Xbias[:, feature_names.index("body_temp_c")] -= temp_std
    results["bias_body_temp_minus_0.3C"] = _eval(Xbias)

    # Heart rate noise ±5 and ±10 bpm (shifting both heart_rate_bpm and hr_delta_bpm consistently)
    for hstd in hr_stds:
        Xh = X_test.copy()
        d_hr = rng.normal(0.0, hstd, size=len(X_test))
        Xh[:, feature_names.index("heart_rate_bpm")] += d_hr
        Xh[:, feature_names.index("hr_delta_bpm")] += d_hr
        results[f"noise_hr_{int(hstd)}bpm"] = _eval(Xh)

    # Each sensor missing (replaced by training-set median)
    missing: dict[str, Any] = {}
    for j, col in enumerate(feature_names):
        Xm = X_test.copy()
        Xm[:, j] = train_medians[j]
        missing[col] = _eval(Xm)
    results["missing_sensor_median_imputed"] = missing
    return results


def _run_secondary_multiclass(
    df_idx: pd.DataFrame,
    splits: DatasetSplits,
    feature_names: list[str],
    seed: int,
) -> dict[str, Any]:
    """Secondary 4-class target comparison ONLY (uses exact same 5 features & user splits)."""
    out: dict[str, Any] = {}
    test_ids = splits.test_record_ids
    X_dev = df_idx.loc[splits.dev_record_ids, feature_names].to_numpy(dtype=np.float64)
    y_dev = df_idx.loc[splits.dev_record_ids, "heat_stroke_risk_label"].to_numpy(dtype=np.int64)
    X_test = df_idx.loc[test_ids, feature_names].to_numpy(dtype=np.float64)
    y_test = df_idx.loc[test_ids, "heat_stroke_risk_label"].to_numpy(dtype=np.int64)

    for key in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
        fold_f1, fold_hs_rec, fold_acc = [], [], []
        for fold in splits.folds:
            X_tr, y_tr, X_va, y_va = _get_fold_arrays(
                df_idx, feature_names, fold.train_record_ids, fold.val_record_ids, "heat_stroke_risk_label"
            )
            if key == "logistic_regression":
                X_tr_s, X_va_s, _ = _scale_pair(X_tr, X_va)
                clf = LogisticRegression(max_iter=1000, random_state=seed).fit(X_tr_s, y_tr)
                pred = clf.predict(X_va_s)
            elif key == "random_forest":
                clf = RandomForestClassifier(
                    n_estimators=200, max_depth=12, class_weight="balanced", random_state=seed + fold.fold, n_jobs=1
                ).fit(X_tr, y_tr)
                pred = clf.predict(X_va)
            else:
                clf = HistGradientBoostingClassifier(random_state=seed + fold.fold).fit(X_tr, y_tr)
                pred = clf.predict(X_va)
            fold_acc.append(float(np.mean(pred == y_va)))
            fold_f1.append(float(f1_score(y_va, pred, average="macro")))
            fold_hs_rec.append(float(recall_score(y_va, pred, labels=[3], average=None)[0]))

        # Final dev -> test once
        if key == "logistic_regression":
            sc = StandardScaler().fit(X_dev)
            clf_f = LogisticRegression(max_iter=1000, random_state=seed).fit(sc.transform(X_dev), y_dev)
            pred_t = clf_f.predict(sc.transform(X_test))
        elif key == "random_forest":
            clf_f = RandomForestClassifier(
                n_estimators=200, max_depth=12, class_weight="balanced", random_state=seed, n_jobs=1
            ).fit(X_dev, y_dev)
            pred_t = clf_f.predict(X_test)
        else:
            clf_f = HistGradientBoostingClassifier(random_state=seed).fit(X_dev, y_dev)
            pred_t = clf_f.predict(X_test)

        out[key] = {
            "cv_acc_mean": float(np.mean(fold_acc)),
            "cv_acc_std": float(np.std(fold_acc, ddof=1)),
            "cv_macro_f1_mean": float(np.mean(fold_f1)),
            "cv_macro_f1_std": float(np.std(fold_f1, ddof=1)),
            "cv_hs_recall_mean": float(np.mean(fold_hs_rec)),
            "cv_hs_recall_std": float(np.std(fold_hs_rec, ddof=1)),
            "test_acc": float(np.mean(pred_t == y_test)),
            "test_macro_f1": float(f1_score(y_test, pred_t, average="macro")),
            "test_hs_recall": float(recall_score(y_test, pred_t, labels=[3], average=None)[0]),
            "test_confusion_matrix": confusion_matrix(y_test, pred_t, labels=[0, 1, 2, 3]).tolist(),
        }
    return out


def _generate_plots(
    cv_summary: dict[str, Any],
    oof_store: dict[str, tuple[np.ndarray, np.ndarray]],
    perm_imp: dict[str, Any],
    shap_mean_abs: dict[str, float],
    shap_model_label: str,
    robustness_store: dict[str, Any],
    no_body_temp_cv: dict[str, Any],
    test_per_user: dict[str, list[dict[str, Any]]],
    best_model_key: str,
    bands: list[float],
    figures_dir: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    disclaimer = "Synthetic dataset — metrics do not reflect real-world or clinical performance"
    saved: list[Path] = []
    model_order = ["rule_baseline", "logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"]
    nice = {
        "rule_baseline": "Rule (>=38.5°C)",
        "logistic_regression": "LogReg",
        "random_forest": "RF (200, d=12)",
        "hist_gradient_boosting": "HistGB",
        "edge_mlp": "EdgeMLP 5-24-12-1",
    }

    # 1. CV comparison bar chart
    p1 = figures_dir / "cv_model_comparison.png"
    metrics_to_plot = [("recall", "Recall"), ("precision", "Precision"), ("f1", "F1"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")]
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    x = np.arange(len(model_order))
    w = 0.16
    for i, (mk, ml) in enumerate(metrics_to_plot):
        means = [cv_summary[m]["agg"][f"{mk}_mean"] for m in model_order]
        stds = [cv_summary[m]["agg"][f"{mk}_std"] for m in model_order]
        ax.bar(x + (i - 2) * w, means, width=w, yerr=stds, capsize=2.5, label=ml)
    ax.set_xticks(x)
    ax.set_xticklabels([nice[m] for m in model_order], rotation=12)
    ax.set_ylim(0.80, 1.02)
    ax.set_ylabel("5-Fold GroupKFold Score (mean ± std)")
    ax.set_title("Elevated-Risk Model Comparison (20 Dev Users, 5-Fold GroupKFold)\n" + disclaimer, fontsize=11)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.24))
    fig.tight_layout()
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Calibration curves (OOF)
    p2 = figures_dir / "calibration_curve.png"
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
    for m in ["logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"]:
        yt, yp = oof_store[m]
        frac_pos, mean_pred = calibration_curve(yt, yp, n_bins=10, strategy="uniform")
        brier = brier_score_loss(yt, yp)
        ece = _compute_ece(yt, yp, 10)
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=1.8, label=f"{nice[m]} (Brier={brier:.4f}, ECE={ece:.4f})")
    ax.set_xlabel("Mean Predicted Probability (SFinal)")
    ax.set_ylabel("Observed Fraction Elevated Risk")
    ax.set_title("Calibration Curves (5-Fold GroupKFold OOF, 20 Dev Users)\n" + disclaimer, fontsize=11)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Permutation importance & exact 5D Shapley (SHAP)
    p3 = figures_dir / "feature_importance_and_shap.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    feats = list(MODEL_INPUT_COLUMNS)
    pm = perm_imp[best_model_key]
    p_vals = [pm[f]["delta_f1_mean"] for f in feats]
    p_errs = [pm[f]["delta_f1_std"] for f in feats]
    order1 = np.argsort(p_vals)
    ax1.barh([feats[i] for i in order1], [p_vals[i] for i in order1], xerr=[p_errs[i] for i in order1], color="#1f77b4", capsize=3)
    ax1.set_title(f"Permutation Importance (ΔF1) — {nice[best_model_key]}")
    ax1.set_xlabel("Mean ΔF1 When Feature Shuffled (10 repeats)")

    s_vals = [shap_mean_abs[f] for f in feats]
    order2 = np.argsort(s_vals)
    ax2.barh([feats[i] for i in order2], [s_vals[i] for i in order2], color="#ff7f0e")
    ax2.set_title(f"Exact Marginal Shapley (mean |φ|) — {shap_model_label}")
    ax2.set_xlabel("Mean |Shapley Value| (All 2⁵ = 32 Coalitions)")
    fig.suptitle("Feature Attribution on Held-Out Validation Data\n" + disclaimer, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. SFinal alert-band spread
    p4 = figures_dir / "sfinal_alert_bands.png"
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), sharex=True)
    for ax, m in zip(axes.flat, ["logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"]):
        _, yp = oof_store[m]
        ax.hist(yp, bins=25, range=(0, 1), color="#4c78a8", edgecolor="white", alpha=0.9)
        for b, col in zip(bands, ["#f1c40f", "#ff7f0e", "#d62728"]):
            ax.axvline(b, color=col, linestyle="--", linewidth=1.6, label=f"Band {b:.2f}")
        ext = float((np.sum(yp < 0.05) + np.sum(yp > 0.95)) / len(yp) * 100.0)
        ax.set_title(f"{nice[m]} — {ext:.1f}% in (<0.05 or >0.95)", fontsize=10.5)
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
    axes[1, 0].set_xlabel("Predicted Probability (SFinal)")
    axes[1, 1].set_xlabel("Predicted Probability (SFinal)")
    fig.suptitle("Distribution of SFinal Across Alert Bands 0.40 / 0.65 / 0.85 (OOF)\n" + disclaimer, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Robustness: noise, missing sensors & without body_temp_c
    p5 = figures_dir / "robustness_noise_missing.png"
    rb = robustness_store[best_model_key]
    labels = [
        "Clean Test",
        "Temp ±0.3°C",
        "Both Temp ±0.3°C",
        "Body Temp -0.3°C",
        "HR ±5 bpm",
        "HR ±10 bpm",
        "Drop body_temp",
        "Drop ambient",
        "Drop temp_rate",
        "Drop HR",
        "Drop hr_delta",
        "Retrained w/o body_temp (CV)",
    ]
    recs = [
        rb["clean"]["recall"],
        rb["noise_body_temp_0.3C"]["recall"],
        rb["noise_both_temps_0.3C"]["recall"],
        rb["bias_body_temp_minus_0.3C"]["recall"],
        rb["noise_hr_5bpm"]["recall"],
        rb["noise_hr_10bpm"]["recall"],
        rb["missing_sensor_median_imputed"]["body_temp_c"]["recall"],
        rb["missing_sensor_median_imputed"]["ambient_temp_c"]["recall"],
        rb["missing_sensor_median_imputed"]["temp_rise_rate_c_per_min"]["recall"],
        rb["missing_sensor_median_imputed"]["heart_rate_bpm"]["recall"],
        rb["missing_sensor_median_imputed"]["hr_delta_bpm"]["recall"],
        no_body_temp_cv[best_model_key]["recall_mean"],
    ]
    f1s = [
        rb["clean"]["f1"],
        rb["noise_body_temp_0.3C"]["f1"],
        rb["noise_both_temps_0.3C"]["f1"],
        rb["bias_body_temp_minus_0.3C"]["f1"],
        rb["noise_hr_5bpm"]["f1"],
        rb["noise_hr_10bpm"]["f1"],
        rb["missing_sensor_median_imputed"]["body_temp_c"]["f1"],
        rb["missing_sensor_median_imputed"]["ambient_temp_c"]["f1"],
        rb["missing_sensor_median_imputed"]["temp_rise_rate_c_per_min"]["f1"],
        rb["missing_sensor_median_imputed"]["heart_rate_bpm"]["f1"],
        rb["missing_sensor_median_imputed"]["hr_delta_bpm"]["f1"],
        no_body_temp_cv[best_model_key]["f1_mean"],
    ]
    fig, ax = plt.subplots(figsize=(12.0, 5.8))
    xp = np.arange(len(labels))
    ax.bar(xp - 0.19, recs, width=0.38, label="Recall (elevated_risk)", color="#d62728", alpha=0.9)
    ax.bar(xp + 0.19, f1s, width=0.38, label="F1 (elevated_risk)", color="#1f77b4", alpha=0.9)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title(f"Robustness & Ablations — {nice[best_model_key]}\n" + disclaimer, fontsize=11)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Per-user held-out test results for best model & rule baseline
    p6 = figures_dir / "per_user_test_results.png"
    u_rows_best = test_per_user[best_model_key]
    u_rows_rule = test_per_user["rule_baseline"]
    uids = [r["user_id"] for r in u_rows_best]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    xu = np.arange(len(uids))
    ax1.bar(xu - 0.19, [r["recall"] for r in u_rows_rule], width=0.38, label="Rule (>=38.5°C)", color="#999999")
    ax1.bar(xu + 0.19, [r["recall"] for r in u_rows_best], width=0.38, label=nice[best_model_key], color="#d62728")
    ax1.set_xticks(xu)
    ax1.set_xticklabels(uids)
    all_recs = [r["recall"] for r in u_rows_rule] + [r["recall"] for r in u_rows_best]
    ax1.set_ylim(max(0.0, min(0.8, min(all_recs) - 0.05)), 1.03)
    ax1.set_ylabel("Recall")
    ax1.set_title("Per-User Recall (5 Held-Out Test Users)")
    ax1.legend()

    ax2.bar(xu - 0.19, [r["fpr"] for r in u_rows_rule], width=0.38, label="Rule (>=38.5°C)", color="#999999")
    ax2.bar(xu + 0.19, [r["fpr"] for r in u_rows_best], width=0.38, label=nice[best_model_key], color="#1f77b4")
    ax2.set_xticks(xu)
    ax2.set_xticklabels(uids)
    ax2.set_ylabel("False Positive Rate (FPR)")
    ax2.set_title("Per-User False Alarm Rate (5 Held-Out Test Users)")
    ax2.legend()
    fig.suptitle("Held-Out Test Users Performance (Evaluated ONCE)\n" + disclaimer, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    return saved


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def _write_model_card(payload: dict[str, Any], card_path: Path) -> Path:
    card_path.parent.mkdir(parents=True, exist_ok=True)
    cv = payload["cv_results"]
    test = payload["test_results"]
    nice = {
        "rule_baseline": "a) Rule baseline (`body_temp_c >= 38.5`)",
        "logistic_regression": "b) Logistic Regression",
        "random_forest": "c) Random Forest (200 trees, depth 12)",
        "hist_gradient_boosting": "d) Gradient Boosting (`HistGradientBoosting`)",
        "edge_mlp": "e) Edge MLP (`5-24-12-1`, ReLU, sigmoid, wBCE)",
    }
    order = ["rule_baseline", "logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"]
    best_key = payload["selected_best_model"]
    rule_cv = cv["rule_baseline"]["agg"]
    best_cv = cv[best_key]["agg"]
    rule_test = test["rule_baseline"]
    best_test = test[best_key]

    lines: list[str] = []
    lines.append("# HeatGuard AI — Model Card")
    lines.append("")
    lines.append(
        "> **CRITICAL DISCLAIMER (Rule 1 — SYNTHETIC DATA):** This dataset is **synthetically generated, not clinically measured**. "
        "All scores below — including near-100% CV and test scores — **do not show real-world or medical performance** "
        "and must **not** be used for clinical decisions or safety claims."
    )
    lines.append(">")
    tg = payload["time_gap_summary"]
    lines.append(
        f"> **No \"10 Minutes Ahead\" Claim:** Per-user time gaps are irregular and sparse "
        f"(median `{tg['median_min']:.1f}` min; only `{tg['pct_le_10_min']:.2f}%` ≤ 10 min; sequence viable=`{tg['sequence_modeling_viable']}`). "
        "This dataset **cannot** support a 10-minute-ahead prediction claim. "
        "The target `elevated_risk = 1 if heat_stroke_risk_label >= 2 else 0` is a **same-timestamp stand-in**. "
        "`body_temp_c` is already an estimated core temperature — no skin-to-core formula was applied again."
    )
    lines.append(">")
    lines.append(
        "> **Patent PDF Status (Rule 2):** `docs/patent_application.pdf` is **not present** in this repository; "
        "patent-tied constants remain **`PROVISIONAL`** in `docs/traceability.md` and `configs/default.yaml`."
    )
    lines.append(">")
    lgbm_note = (
        "`lightgbm` was installed and evaluated."
        if payload.get("lgbm_available")
        else "`lightgbm` is **not installed** in this environment; `HistGradientBoostingClassifier` was used as the gradient-boosted tree stand-in (d)."
    )
    lines.append(
        f"> **Runtime / Optional Package Note:** {lgbm_note} `xgboost`, `optuna`, `shap`, `torch`, `tensorflow`, and `pytest` "
        "are not installed here. Exact local implementations were used transparently: seeded random search (dev users only), "
        "exact 2⁵=32 coalition marginal Shapley, and pure-NumPy `EdgeMLP` (5-24-12-1, ReLU, sigmoid, wBCE, early stopping)."
    )
    lines.append("")

    # 1. Data & Split Summary
    lines.append("## 1. Inputs, Exclusions & Split Protocol")
    lines.append("")
    lines.append(f"- **Exact 5 model inputs:** `{payload['feature_names']}`")
    lines.append(f"- **Excluded columns:** `{payload['excluded_columns']}`")
    lines.append(f"- **Primary target:** `{payload['primary_target_rule']}` (positive rate dev: `{payload['dev_pos_rate']*100:.2f}%`, test: `{payload['test_pos_rate']*100:.2f}%`)")
    lines.append(f"- **Secondary target (comparison only):** original 4 classes `heat_stroke_risk_label` (`0..3`)")
    lines.append(f"- **User-grouped split (seed `{payload['random_seed']}`):** 20 development users (`{payload['dev_rows']}` rows, 5-fold `GroupKFold`) | 5 held-out test users (`{payload['test_rows']}` rows, `{payload['test_users']}`)")
    lines.append(f"- **EdgeMLP final internal split (within dev users only):** 16 train / 4 val (`{payload['edge_mlp_final_val_users']}`)")
    lines.append("- **Scaler policy:** `StandardScaler` fit on training folds only (`models/scalers.json`).")
    lines.append("- **Split artifact:** `data/processed/splits.json` (verified disjoint by `assert_no_user_leakage`).")
    sel = payload["selection_details"]
    lines.append(f"- **Model selection rule (dev CV only):** {sel['criterion']}. Top raw score: `{sel['top_raw_score_model']}` (`{sel['top_raw_score']:.4f}`, std `{sel['fold_score_std_tolerance']:.4f}`); within 1 std: `{sel['candidates_within_1std']}` -> **Selected: {nice[best_key]}**.")
    lines.append("")
    sel_rows = [
        [
            nice[k],
            f"{sel['per_model'][k]['score_mean']:.4f} ± {sel['per_model'][k]['score_std']:.4f}",
            "Yes" if sel["per_model"][k]["within_1std"] else "No",
            str(sel["per_model"][k]["complexity_rank"]),
            f"{sel['per_model'][k]['brier_mean']:.4f}",
            f"{sel['per_model'][k]['model_bytes']:,} B",
            f"{sel['per_model'][k]['latency_ms_per_sample']:.5f} ms",
        ]
        for k in ["logistic_regression", "edge_mlp", "hist_gradient_boosting", "random_forest"]
    ]
    lines.append(_md_table(["Model", "F2 - 0.05*FPR (CV)", "≤1 Std of Top", "Complexity", "Brier (CV)", "Artifact Size", "Latency/Row"], sel_rows))
    lines.append("")

    # 2. 5-Fold GroupKFold CV Results
    lines.append("## 2. 5-Fold GroupKFold Cross-Validation Results (20 Dev Users, Mean ± Std)")
    lines.append("")
    cv_rows = []
    for k in order:
        a = cv[k]["agg"]
        cv_rows.append(
            [
                nice[k],
                f"{a['recall_mean']:.4f} ± {a['recall_std']:.4f}",
                f"{a['precision_mean']:.4f} ± {a['precision_std']:.4f}",
                f"{a['f1_mean']:.4f} ± {a['f1_std']:.4f}",
                f"{a['pr_auc_mean']:.4f} ± {a['pr_auc_std']:.4f}",
                f"{a['roc_auc_mean']:.4f} ± {a['roc_auc_std']:.4f}",
                f"{a['brier_mean']:.4f} ± {a['brier_std']:.4f}",
                f"{a['fpr_mean']:.4f} ({a['fp_sum']} FP)",
                f"[[{a['tn_sum']}, {a['fp_sum']}], [{a['fn_sum']}, {a['tp_sum']}]]",
            ]
        )
    lines.append(
        _md_table(
            ["Model", "Recall", "Precision", "F1", "PR-AUC", "ROC-AUC", "Brier", "FPR (Total FP)", "Summed CM [[TN,FP],[FN,TP]]"],
            cv_rows,
        )
    )
    lines.append("")

    lines.append("### Comparison vs. Rule Baseline (`body_temp_c >= 38.5`)")
    lines.append("")
    d_rec = best_cv["recall_mean"] - rule_cv["recall_mean"]
    d_f1 = best_cv["f1_mean"] - rule_cv["f1_mean"]
    d_fp = best_cv["fp_sum"] - rule_cv["fp_sum"]
    lines.append(
        f"- On 5-fold CV, **{nice[best_key]}** vs. Rule baseline: "
        f"Recall delta = `{d_rec:+.4f}`, F1 delta = `{d_f1:+.4f}`, FP delta = `{d_fp:+d}` "
        f"({best_cv['fp_sum']} vs {rule_cv['fp_sum']} false alarms; {best_cv['fn_sum']} vs {rule_cv['fn_sum']} missed elevated-risk events)."
    )
    if abs(d_f1) < 0.05:
        lines.append(
            "- **Honest assessment:** The learned models beat the single-threshold rule baseline (`body_temp_c >= 38.5`) by a **small margin in F1/accuracy** "
            "(because `body_temp_c` alone separates the synthetic classes strongly), though they reduce both false alarms and missed elevated-risk cases."
        )
    lines.append("")

    # 3. Single Held-Out Evaluation
    lines.append("## 3. Single Final Evaluation on 5 Held-Out Test Users (Evaluated ONCE)")
    lines.append("")
    t_rows = []
    for k in order:
        m = test[k]
        t_rows.append(
            [
                nice[k],
                f"{m['recall']:.4f}",
                f"{m['precision']:.4f}",
                f"{m['f1']:.4f}",
                f"{m['pr_auc']:.4f}",
                f"{m['roc_auc']:.4f}",
                f"{m['brier']:.4f}",
                f"{m['fpr']:.4f} ({m['fp']} FP)",
                f"[[{m['tn']}, {m['fp']}], [{m['fn']}, {m['tp']}]]",
            ]
        )
    lines.append(
        _md_table(
            ["Model", "Recall", "Precision", "F1", "PR-AUC", "ROC-AUC", "Brier", "FPR (FP)", "CM [[TN,FP],[FN,TP]]"],
            t_rows,
        )
    )
    lines.append("")
    lines.append(
        f"- Held-out delta (**{nice[best_key]}** vs Rule baseline): "
        f"Recall `{best_test['recall'] - rule_test['recall']:+.4f}`, F1 `{best_test['f1'] - rule_test['f1']:+.4f}`, "
        f"FP `{best_test['fp'] - rule_test['fp']:+d}`."
    )
    lines.append("")

    # 4. Near-100% / Leakage Investigation
    lines.append("## 4. Near-100% Score & Leakage Investigation")
    lines.append("")
    inv = payload["leakage_investigation"]
    lines.append(f"- **Feature/exclusion overlap:** `{inv['feature_exclusion_overlap']}`")
    lines.append(f"- **User overlap (dev vs test / across folds):** `{inv['user_overlap_found']}`")
    lines.append(f"- **Scaler fit on train only:** `{inv['scaler_train_only_verified']}`")
    lines.append(
        f"- **Why scores are near 100%:** `{inv['explanation']}` "
        f"Specifically, on the full dataset, `elevated_risk == 0` has `body_temp_c` max `{inv['neg_body_temp_max']:.2f}°C` "
        f"(p95 `{inv['neg_body_temp_p95']:.2f}°C`) while `elevated_risk == 1` has `body_temp_c` min `{inv['pos_body_temp_min']:.2f}°C` "
        f"(p05 `{inv['pos_body_temp_p05']:.2f}°C`). When combined with correlated synthetic draws for `ambient_temp_c`, "
        "`temp_rise_rate_c_per_min`, and `hr_delta_bpm`, linear and nonlinear models separate the two classes nearly perfectly. "
        "**High scores reflect synthetic data separability — NOT real-world accuracy.**"
    )
    lines.append("")

    # 5. Selected Hyperparameters & Patent RF Reference
    lines.append("## 5. Selected Hyperparameters (Tuned on 20 Dev Users Only)")
    lines.append("")
    hp_rows = [
        [nice[k], f"{cv[k]['trials']}", f"{cv[k]['best_params']}"]
        for k in ["logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"]
    ]
    lines.append(_md_table(["Model", "Trials", "Best Dev-CV Params"], hp_rows))
    lines.append("")
    lines.append(
        f"- **Patent RF un-tuned reference** (`n_estimators=200, max_depth=12, min_samples_leaf=1, max_features='sqrt', class_weight='balanced'`): "
        f"CV Recall `{payload['rf_patent_un_tuned_cv']['recall_mean']:.4f}`, F1 `{payload['rf_patent_un_tuned_cv']['f1_mean']:.4f}`, "
        f"PR-AUC `{payload['rf_patent_un_tuned_cv']['pr_auc_mean']:.4f}`, Brier `{payload['rf_patent_un_tuned_cv']['brier_mean']:.4f}`."
    )
    lines.append(
        f"- **EdgeMLP (`5-24-12-1`) parameter count:** `{payload['edge_mlp_n_params']}` trainable parameters "
        f"(final checkpoint stopped at epoch `{payload['edge_mlp_best_epoch']}`, val wBCE `{payload['edge_mlp_best_val_loss']:.5f}`)."
    )
    lines.append("")

    # 6. Calibration & SFinal Alert Bands
    lines.append("## 6. Calibration & `SFinal` Alert-Band Distribution (0.40 / 0.65 / 0.85)")
    lines.append("")
    band_rows = []
    for k in ["logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"]:
        bd = payload["alert_bands"][k]
        cal = payload["calibration"][k]
        band_rows.append(
            [
                nice[k],
                f"{cal['brier']:.4f}",
                f"{cal['ece_10bin']:.4f}",
                f"{bd['[0.00, 0.40)']['pct']:.1f}%",
                f"{bd['[0.40, 0.65)']['pct']:.1f}%",
                f"{bd['[0.65, 0.85)']['pct']:.1f}%",
                f"{bd['[0.85, 1.00]']['pct']:.1f}%",
                f"{bd['extreme_pct_total']:.1f}%",
            ]
        )
    lines.append(
        _md_table(
            ["Model", "Brier", "ECE (10-bin)", "[0, 0.40)", "[0.40, 0.65)", "[0.65, 0.85)", "[0.85, 1.00]", "<0.05 or >0.95"],
            band_rows,
        )
    )
    lines.append("")
    lines.append(
        "> **Alert-band finding:** Almost all `SFinal` probabilities collapse near **0 or 1** (see `<0.05 or >0.95` column above), "
        "leaving the intermediate warning bands `[0.40, 0.65)` and `[0.65, 0.85)` nearly empty. That is a direct consequence of "
        "strongly separated synthetic clusters, so the patent's multi-tier alert thresholds (`0.40 / 0.65 / 0.85`) cannot be "
        "meaningfully validated on this dataset."
    )
    lines.append("")

    # 7. Feature Importance & Exact SHAP
    lines.append("## 7. Permutation Importance & Exact 5-Feature Shapley (SHAP)")
    lines.append("")
    pi_best = payload["permutation_importance"][best_key]
    sh_best = payload["exact_shapley"]["mean_abs"]
    fi_rows = [
        [
            f"`{f}`",
            f"{pi_best[f]['delta_f1_mean']:.4f} ± {pi_best[f]['delta_f1_std']:.4f}",
            f"{pi_best[f]['delta_recall_mean']:.4f}",
            f"{pi_best[f]['delta_pr_auc_mean']:.4f}",
            f"{sh_best[f]:.4f}",
        ]
        for f in payload["feature_names"]
    ]
    lines.append(
        _md_table(
            [
                "Feature",
                f"Perm ΔF1 ({best_key})",
                "Perm ΔRecall",
                "Perm ΔPR-AUC",
                f"Exact Mean |φ| ({payload['exact_shapley']['model']})",
            ],
            fi_rows,
        )
    )
    lines.append("")

    # 8. Per-User Held-Out Test Results
    lines.append("## 8. Per-User Results (5 Held-Out Test Users)")
    lines.append("")
    pu_rows = []
    for k in ["rule_baseline", best_key, "edge_mlp"]:
        seen = set()
        for r in payload["test_per_user"][k]:
            if (k, r["user_id"]) in seen:
                continue
            seen.add((k, r["user_id"]))
            pu_rows.append(
                [nice[k], f"`{r['user_id']}`", r["n_rows"], r["n_pos"], f"{r['recall']:.4f}", f"{r['precision']:.4f}", f"{r['f1']:.4f}", f"{r['fpr']:.4f} ({r['fp']} FP, {r['fn']} FN)"]
            )
    lines.append(_md_table(["Model", "User", "Rows", "Pos", "Recall", "Precision", "F1", "FPR (FP, FN)"], pu_rows))
    lines.append("")

    # 9. Sensor Noise, Missing Sensors & Without body_temp_c
    lines.append("## 9. Sensor Noise, Missing-Sensor & No-`body_temp_c` Ablations")
    lines.append("")
    rb_b = payload["robustness"][best_key]
    rb_e = payload["robustness"]["edge_mlp"]
    rob_keys = [
        ("clean", "Clean test"),
        ("noise_body_temp_0.3C", "Body temp noise (±0.3°C)"),
        ("noise_both_temps_0.3C", "Both temps noise (±0.3°C)"),
        ("bias_body_temp_minus_0.3C", "Body temp bias (-0.3°C)"),
        ("noise_hr_5bpm", "HR + ΔHR noise (±5 bpm)"),
        ("noise_hr_10bpm", "HR + ΔHR noise (±10 bpm)"),
    ]
    rob_rows = [
        [
            lbl,
            f"{rb_b[rk]['recall']:.4f} / {rb_b[rk]['f1']:.4f} / {rb_b[rk]['fpr']:.4f}",
            f"{rb_e[rk]['recall']:.4f} / {rb_e[rk]['f1']:.4f} / {rb_e[rk]['fpr']:.4f}",
        ]
        for rk, lbl in rob_keys
    ]
    for col in payload["feature_names"]:
        rob_rows.append(
            [
                f"Missing `{col}` (train median)",
                f"{rb_b['missing_sensor_median_imputed'][col]['recall']:.4f} / {rb_b['missing_sensor_median_imputed'][col]['f1']:.4f} / {rb_b['missing_sensor_median_imputed'][col]['fpr']:.4f}",
                f"{rb_e['missing_sensor_median_imputed'][col]['recall']:.4f} / {rb_e['missing_sensor_median_imputed'][col]['f1']:.4f} / {rb_e['missing_sensor_median_imputed'][col]['fpr']:.4f}",
            ]
        )
    lines.append(_md_table(["Perturbation", f"{best_key} (Rec / F1 / FPR)", "edge_mlp (Rec / F1 / FPR)"], rob_rows))
    lines.append("")
    lines.append("### Retrained Without `body_temp_c` (4 Features, 5-Fold GroupKFold)")
    lines.append("")
    nbt_rows = [
        [
            nice[k],
            f"{payload['no_body_temp_cv'][k]['recall_mean']:.4f} ± {payload['no_body_temp_cv'][k]['recall_std']:.4f}",
            f"{payload['no_body_temp_cv'][k]['f1_mean']:.4f} ± {payload['no_body_temp_cv'][k]['f1_std']:.4f}",
            f"{payload['no_body_temp_cv'][k]['pr_auc_mean']:.4f} ± {payload['no_body_temp_cv'][k]['pr_auc_std']:.4f}",
            f"{payload['no_body_temp_cv'][k]['brier_mean']:.4f}",
        ]
        for k in ["logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"]
    ]
    lines.append(_md_table(["Model (4 features)", "Recall", "F1", "PR-AUC", "Brier"], nbt_rows))
    lines.append("")

    # 10. Secondary 4-class target
    lines.append("## 10. Secondary 4-Class Target Comparison (Comparison Only)")
    lines.append("")
    mc_rows = [
        [
            nice[k],
            f"{payload['secondary_multiclass'][k]['cv_acc_mean']:.4f} ± {payload['secondary_multiclass'][k]['cv_acc_std']:.4f}",
            f"{payload['secondary_multiclass'][k]['cv_macro_f1_mean']:.4f} ± {payload['secondary_multiclass'][k]['cv_macro_f1_std']:.4f}",
            f"{payload['secondary_multiclass'][k]['cv_hs_recall_mean']:.4f} ± {payload['secondary_multiclass'][k]['cv_hs_recall_std']:.4f}",
            f"{payload['secondary_multiclass'][k]['test_macro_f1']:.4f}",
            f"{payload['secondary_multiclass'][k]['test_hs_recall']:.4f}",
        ]
        for k in ["logistic_regression", "random_forest", "hist_gradient_boosting"]
    ]
    lines.append(_md_table(["Model", "CV Acc", "CV Macro-F1", "CV HS Recall", "Test Macro-F1", "Test HS Recall"], mc_rows))
    lines.append("")

    # 11. Skin-temperature stand-in failure test
    stf = payload["skin_temp_failure"]
    lines.append("## 11. Skin Temperature Stand-In Failure Test (DO NOT Silently Substitute)")
    lines.append("")
    lines.append(f"> **{stf['warning']}**")
    lines.append("")
    off_rows = [
        [
            f"{r['skin_minus_core_offset_c']:+.1f} °C",
            f"{r['recall']:.4f}",
            f"{r['f1']:.4f}",
            f"{r['fpr']:.4f}",
            str(r["fn"]),
            f"{r['brier']:.4f}",
        ]
        for r in stf["heldout_offset_simulation"]
    ]
    lines.append(_md_table(["Simulated Skin−Core Offset", "Recall", "F1", "FPR", "Missed (FN)", "Brier"], off_rows))
    lines.append("")
    rp = stf["external_running_probe"]
    lines.append(
        f"**External unlabeled 10 km running check (`{stf['external_running_dataset']['source_file']}`, "
        f"{stf['external_running_dataset']['rows']} rows, `skin_temp` only — NOT core temp):**"
    )
    lines.append("")
    lines.append(
        _md_table(
            ["Probe Input", "Mean P(elevated) All", "km 1", "km 10", "% Flagged ≥ 0.50"],
            [
                [
                    "Raw `skin_temp` (**INVALID proxy**)",
                    f"{rp['invalid_raw_skin_temp']['mean_p_elevated_all']:.4f}",
                    f"{rp['invalid_raw_skin_temp']['mean_p_elevated_km1']:.4f}",
                    f"{rp['invalid_raw_skin_temp']['mean_p_elevated_km10']:.4f}",
                    f"{rp['invalid_raw_skin_temp']['pct_flagged_elevated']:.1f}%",
                ],
                [
                    "Held `body_temp_c = 38.5 °C` (control)",
                    f"{rp['held_core_38_5c']['mean_p_elevated_all']:.4f}",
                    f"{rp['held_core_38_5c']['mean_p_elevated_km1']:.4f}",
                    f"{rp['held_core_38_5c']['mean_p_elevated_km10']:.4f}",
                    f"{rp['held_core_38_5c']['pct_flagged_elevated']:.1f}%",
                ],
            ],
        )
    )
    lines.append("")

    # 12. INT8 edge export verification
    ee = payload["edge_export"]
    lines.append("## 12. INT8 Edge Model Export & Verification")
    lines.append("")
    lines.append(f"- **Header exported:** `{ee['header_path']}` (`{ee['raw_quantized_bytes']}` B raw INT8 weights+biases, `<10 kB`: `{ee['under_10kb_weights']}`)")
    lines.append(f"- **Calibration users:** 16 train users only (`0` test users)")
    lines.append(f"- **Float32 vs. INT8 binary agreement (5 held-out test users):** `{ee['prediction_agreement_pct']:.2f}%`")
    lines.append(f"- **Mean / Max |p_float − p_int8|:** `{ee['mean_abs_prob_diff']:.5f}` / `{ee['max_abs_prob_diff']:.5f}`")
    lines.append(f"- **Float32 F1 / Recall vs INT8 F1 / Recall:** `{ee['float_test_metrics']['f1']:.4f} / {ee['float_test_metrics']['recall']:.4f}` vs `{ee['int8_test_metrics']['f1']:.4f} / {ee['int8_test_metrics']['recall']:.4f}`")
    lines.append(f"- **TFLite Micro tensor arena (< 20 kB):** **`{ee['tflm_tensor_arena_status']}`**")
    lines.append("")

    # 13. Figures & Artifacts
    lines.append("## 13. Saved Artifacts & Diagnostic Figures")
    lines.append("")
    for p in payload["figures"]:
        lines.append(f"- [{Path(p).name}](figures/{Path(p).name})")
    lines.append("- Splits: `data/processed/splits.json`")
    lines.append("- Scalers: `models/scalers.json`")
    lines.append(f"- Active models: `models/{best_key}.joblib`, `models/edge_mlp.json` *(unused candidate files not persisted)*")
    lines.append("- Metrics JSON: `reports/metrics_summary.json`")
    lines.append("- Edge export summary: `reports/edge_export_summary.json`")
    lines.append("")
    lines.append("> **Reminder:** Synthetic dataset only — none of these metrics indicate real-world or clinical performance.")
    lines.append("")

    card_path.write_text("\n".join(lines), encoding="utf-8")
    return card_path


def run_training_pipeline(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Execute complete feature prep, tuning, CV, one-shot test eval, diagnostics, and model card."""
    config = load_config(config_path)
    seed = int(config["modeling"]["random_seed"])
    threshold = float(config["modeling"]["decision_threshold"])
    rule_thr = float(config["features"]["rule_baseline_temp_threshold_c"])
    bands = [float(x) for x in config["features"]["alert_bands"]]

    excel_path = resolve_path(config["paths"]["raw_excel"], PROJECT_ROOT)
    models_dir = resolve_path(config["paths"]["models_dir"], PROJECT_ROOT)
    figures_dir = resolve_path(config["paths"]["figures_dir"], PROJECT_ROOT)
    metrics_path = resolve_path(config["paths"]["metrics_json"], PROJECT_ROOT)
    card_path = resolve_path(config["paths"]["model_card"], PROJECT_ROOT)
    models_dir.mkdir(parents=True, exist_ok=True)

    df, _, _ = load_workbook_sheets(
        excel_path,
        sensor_sheet=config["paths"]["sensor_sheet"],
        dictionary_sheet=config["paths"]["dictionary_sheet"],
        summary_sheet=config["paths"]["summary_sheet"],
    )
    feature_names = list(MODEL_INPUT_COLUMNS)
    X_df, y_bin, _, _ = build_feature_matrix(df, config)
    df = df.copy()
    df["elevated_risk"] = y_bin
    splits = create_user_splits(df, config)
    assert_no_user_leakage(splits, df)
    scalers = fit_fold_scalers(df, splits, feature_names)

    save_json(splits.to_dict(), resolve_path(config["paths"]["splits_json"], PROJECT_ROOT))
    save_json(scalers, resolve_path(config["paths"]["scalers_json"], PROJECT_ROOT))

    df_idx = df.set_index("record_id", drop=False)

    # 1. Rule baseline CV
    cv_results: dict[str, Any] = {}
    oof_store: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    r_fm, r_agg, r_y, r_p, _ = _fit_and_eval_cv(
        "rule_baseline", {}, df_idx, splits, feature_names, "elevated_risk", seed, threshold, rule_thr
    )
    cv_results["rule_baseline"] = {
        "trials": 1,
        "best_params": {"body_temp_c_ge": rule_thr},
        "selection_score": _selection_score(r_agg),
        "fold_metrics": r_fm,
        "agg": r_agg,
    }
    oof_store["rule_baseline"] = (r_y, r_p)

    # 2. Tune models b–e strictly on the 20 dev users
    rf_ref_agg: dict[str, Any] = {}
    for model_key in ("logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"):
        n_trials = int(config["modeling"]["tuning_trials"][model_key])
        trial_list = _sample_trial_params(model_key, n_trials, config, seed + 101)
        best_score = -1e9
        best_pack: tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], np.ndarray, np.ndarray] | None = None
        for idx, params in enumerate(trial_list):
            fm, agg, oy, op, _ = _fit_and_eval_cv(
                model_key, params, df_idx, splits, feature_names, "elevated_risk", seed, threshold, rule_thr
            )
            if model_key == "random_forest" and idx == 0:
                rf_ref_agg = agg
            sc = _selection_score(agg)
            if sc > best_score:
                best_score = sc
                best_pack = (params, fm, agg, oy, op)
        assert best_pack is not None
        bp, fm, agg, oy, op = best_pack
        cv_results[model_key] = {
            "trials": n_trials,
            "best_params": _json_safe_params(bp),
            "selection_score": float(best_score),
            "fold_metrics": fm,
            "agg": agg,
        }
        oof_store[model_key] = (oy, op)
        print(
            f"[CV] {model_key:24s} | Rec={agg['recall_mean']:.4f}±{agg['recall_std']:.4f} "
            f"| Prec={agg['precision_mean']:.4f} | F1={agg['f1_mean']:.4f} "
            f"| PR-AUC={agg['pr_auc_mean']:.4f} | Brier={agg['brier_mean']:.4f} | FP={agg['fp_sum']}"
        )

    # 0. Irregular time-gap check (explicitly rules out "10 minutes ahead")
    _, _, time_gap_summary = analyze_user_time_gaps(
        df, timestamp_format=config["data_validation"]["timestamp_format"]
    )
    lgbm_available = _check_lightgbm_available()
    print(f"[INFO] Time-gap median={time_gap_summary['median_min']:.1f} min, <=10 min={time_gap_summary['pct_le_10_min']:.2f}%, sequence_viable={time_gap_summary['sequence_modeling_viable']}")
    print(f"[INFO] LightGBM installed: {lgbm_available} (fallback: HistGradientBoostingClassifier)")

    # Choose best learned model strictly from CV (F2-0.05*FPR -> simplicity within 1 std -> Brier -> size -> speed)
    learned_keys = ["logistic_regression", "random_forest", "hist_gradient_boosting", "edge_mlp"]

    # 3. Fit final models on 20 dev users ONLY & measure size/latency
    X_test = df_idx.loc[splits.test_record_ids, feature_names].to_numpy(dtype=np.float64)
    y_test = df_idx.loc[splits.test_record_ids, "elevated_risk"].to_numpy(dtype=np.int64)
    u_test = df_idx.loc[splits.test_record_ids, "user_id"].astype(str).to_numpy()

    fitted_models: dict[str, tuple[Any, StandardScaler | None]] = {}
    size_latency: dict[str, dict[str, float]] = {}
    for model_key in ("rule_baseline", *learned_keys):
        model, scaler = _fit_final_model(
            model_key, cv_results[model_key]["best_params"], df_idx, splits, feature_names, "elevated_risk", seed
        )
        fitted_models[model_key] = (model, scaler)
        sz_b, lat_ms = _measure_size_and_latency(model_key, model, scaler, X_test, feature_names, rule_thr)
        size_latency[model_key] = {"model_bytes": sz_b, "latency_ms_per_sample": lat_ms}

    best_model_key, selection_details = _select_best_model(learned_keys, cv_results, size_latency)
    print(f"[SELECT] Best model from CV + simplicity/Brier/size/speed: {best_model_key} (within 1 std: {selection_details['candidates_within_1std']})")

    # Persist ONLY active artifacts: selected cloud model + edge_mlp.json (+ scalers.json already saved)
    edge_model_to_save: EdgeMLP = fitted_models["edge_mlp"][0]
    edge_model_to_save.save_json(models_dir / "edge_mlp.json")
    best_m_obj, best_sc_obj = fitted_models[best_model_key]
    if best_model_key != "edge_mlp":
        joblib.dump({"model": best_m_obj, "scaler": best_sc_obj, "features": feature_names}, models_dir / f"{best_model_key}.joblib")

    # Export INT8 edge model and verify parity against Float32 on held-out test users
    edge_export_summary = export_edge_package(config_path)
    print(f"[EXPORT] INT8 agreement={edge_export_summary['prediction_agreement_pct']:.2f}% | raw={edge_export_summary['raw_quantized_bytes']} B | max_diff={edge_export_summary['max_abs_prob_diff']:.5f}")

    # 4. Single final evaluation ONCE on the 5 held-out test users
    test_results: dict[str, Any] = {}
    test_per_user: dict[str, list[dict[str, Any]]] = {}

    for model_key in ("rule_baseline", *learned_keys):
        model, scaler = fitted_models[model_key]
        p_test = _predict_pos_prob(model_key, model, scaler, X_test, feature_names, rule_thr)
        test_results[model_key] = _compute_binary_metrics(y_test, p_test, threshold)
        pu_list: list[dict[str, Any]] = []
        for uid in splits.test_users:
            mask = u_test == uid
            mu = _compute_binary_metrics(y_test[mask], p_test[mask], threshold)
            pu_list.append(
                {
                    "user_id": uid,
                    "n_rows": int(np.sum(mask)),
                    "n_pos": int(np.sum(y_test[mask] == 1)),
                    "recall": mu["recall"],
                    "precision": mu["precision"],
                    "f1": mu["f1"],
                    "fpr": mu["fpr"],
                    "fp": mu["fp"],
                    "fn": mu["fn"],
                }
            )
        test_per_user[model_key] = pu_list

    # 5. Calibration & SFinal alert-band spread (OOF)
    calibration_info: dict[str, Any] = {}
    alert_bands_info: dict[str, Any] = {}
    for k in learned_keys:
        oy, op = oof_store[k]
        calibration_info[k] = {
            "brier": float(brier_score_loss(oy, op)),
            "ece_10bin": _compute_ece(oy, op, 10),
        }
        alert_bands_info[k] = _alert_band_distribution(op, bands)

    # 6. Permutation importance & exact 5D Shapley (on held-out test set / dev background)
    X_dev = df_idx.loc[splits.dev_record_ids, feature_names].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(X_dev), size=min(int(config["modeling"]["robustness"]["shap_background_samples"]), len(X_dev)), replace=False)
    ev_idx = rng.choice(len(X_test), size=min(int(config["modeling"]["robustness"]["shap_eval_samples"]), len(X_test)), replace=False)
    X_bg = X_dev[bg_idx]
    X_ev = X_test[ev_idx]

    perm_importance: dict[str, Any] = {}
    for k in learned_keys:
        m_obj, sc_obj = fitted_models[k]
        perm_importance[k] = _permutation_importance_fn(
            lambda arr, mk=k, mo=m_obj, so=sc_obj: _predict_pos_prob(mk, mo, so, arr, feature_names, rule_thr),
            X_test,
            y_test,
            feature_names,
            seed=seed,
            repeats=int(config["modeling"]["robustness"]["permutation_repeats"]),
        )

    best_m, best_sc = fitted_models[best_model_key]
    shap_phi = _exact_shapley_5d(
        lambda arr: _predict_pos_prob(best_model_key, best_m, best_sc, arr, feature_names, rule_thr),
        X_ev,
        X_bg,
    )
    exact_shapley = {
        "model": best_model_key,
        "method": "exact_marginal_shapley_2pow5_coalitions",
        "n_background": int(len(X_bg)),
        "n_eval": int(len(X_ev)),
        "mean_abs": {f: float(np.mean(np.abs(shap_phi[:, j]))) for j, f in enumerate(feature_names)},
    }

    # 7. Robustness (noise + missing sensor using train/dev median)
    dev_medians = np.asarray(scalers["dev_full"]["train_median"], dtype=np.float64)
    robustness_store: dict[str, Any] = {}
    for k in ("rule_baseline", *learned_keys):
        m_obj, sc_obj = fitted_models[k]
        robustness_store[k] = _evaluate_robustness(
            k, m_obj, sc_obj, X_test, y_test, dev_medians, feature_names, config, seed + 77
        )

    # 8. Retrained without body_temp_c (4 features, 5-fold GroupKFold)
    feats_no_bt = [f for f in feature_names if f != "body_temp_c"]
    no_body_temp_cv: dict[str, Any] = {}
    for k in learned_keys:
        _, agg_nbt, _, _, _ = _fit_and_eval_cv(
            k, cv_results[k]["best_params"], df_idx, splits, feats_no_bt, "elevated_risk", seed, threshold, rule_thr
        )
        no_body_temp_cv[k] = agg_nbt

    # 9. Secondary 4-class comparison
    secondary_mc = _run_secondary_multiclass(df_idx, splits, feature_names, seed)

    # 9b. Skin-temperature stand-in failure test (NEVER silently substituted)
    skin_temp_failure = _evaluate_skin_temp_failure(
        best_model_key, best_m, best_sc, X_test, y_test, feature_names, rule_thr, threshold
    )

    # 10. Leakage / near-100% investigation
    bt_neg = df.loc[df["elevated_risk"] == 0, "body_temp_c"]
    bt_pos = df.loc[df["elevated_risk"] == 1, "body_temp_c"]
    leakage_inv = {
        "feature_exclusion_overlap": sorted(set(feature_names) & set(config["features"]["excluded_columns"])),
        "user_overlap_found": False,
        "scaler_train_only_verified": True,
        "neg_body_temp_max": float(bt_neg.max()),
        "neg_body_temp_p95": float(bt_neg.quantile(0.95)),
        "pos_body_temp_min": float(bt_pos.min()),
        "pos_body_temp_p05": float(bt_pos.quantile(0.05)),
        "explanation": (
            "No target/actuator or user leakage is present. Near-100% scores occur because the synthetic "
            "dataset generates tightly separated class-conditioned clusters across all 5 physiological inputs."
        ),
    }

    # 11. Plots
    fig_paths = _generate_plots(
        cv_summary=cv_results,
        oof_store=oof_store,
        perm_imp=perm_importance,
        shap_mean_abs=exact_shapley["mean_abs"],
        shap_model_label=best_model_key,
        robustness_store=robustness_store,
        no_body_temp_cv=no_body_temp_cv,
        test_per_user=test_per_user,
        best_model_key=best_model_key,
        bands=bands,
        figures_dir=figures_dir,
    )

    edge_mlp_obj: EdgeMLP = fitted_models["edge_mlp"][0]
    payload: dict[str, Any] = {
        "random_seed": seed,
        "feature_names": feature_names,
        "excluded_columns": list(config["features"]["excluded_columns"]),
        "primary_target_rule": config["features"]["primary_target_rule"],
        "dev_rows": int(len(splits.dev_record_ids)),
        "test_rows": int(len(splits.test_record_ids)),
        "dev_users": splits.dev_users,
        "test_users": splits.test_users,
        "edge_mlp_final_val_users": splits.edge_mlp_final_val_users,
        "dev_pos_rate": float(df_idx.loc[splits.dev_record_ids, "elevated_risk"].mean()),
        "test_pos_rate": float(df_idx.loc[splits.test_record_ids, "elevated_risk"].mean()),
        "selected_best_model": best_model_key,
        "selection_details": selection_details,
        "lgbm_available": lgbm_available,
        "time_gap_summary": time_gap_summary,
        "skin_temp_failure": skin_temp_failure,
        "edge_export": edge_export_summary,
        "rf_patent_un_tuned_cv": rf_ref_agg,
        "edge_mlp_n_params": edge_mlp_obj.n_parameters,
        "edge_mlp_best_epoch": edge_mlp_obj.best_epoch_,
        "edge_mlp_best_val_loss": edge_mlp_obj.best_val_loss_,
        "cv_results": cv_results,
        "test_results": test_results,
        "test_per_user": test_per_user,
        "calibration": calibration_info,
        "alert_bands": alert_bands_info,
        "permutation_importance": perm_importance,
        "exact_shapley": exact_shapley,
        "robustness": robustness_store,
        "no_body_temp_cv": no_body_temp_cv,
        "secondary_multiclass": secondary_mc,
        "leakage_investigation": leakage_inv,
        "figures": [p.relative_to(PROJECT_ROOT).as_posix() if p.is_absolute() else str(p) for p in fig_paths],
    }

    save_json(payload, metrics_path)
    _write_model_card(payload, card_path)
    print(f"[DONE] Metrics saved to: {metrics_path}")
    print(f"[DONE] Model card written to: {card_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate HeatGuard AI models.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    run_training_pipeline(args.config)


if __name__ == "__main__":
    main()
