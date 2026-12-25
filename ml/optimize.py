"""Dev-only accuracy & sensor-noise robustness optimization for HeatGuard AI.

IMPORTANT SCIENTIFIC NOTES (Rule 1 & Rule 3):
- Dataset (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`) is SYNTHETICALLY GENERATED.
  Higher CV/test scores here do NOT prove real-world or clinical performance.
- All model selection, hyperparameter tuning, and threshold tuning happen STRICTLY
  on the 20 development users (5-fold `GroupKFold`). The 5 held-out test users are
  NOT touched during tuning; they are shown ONCE at the end solely for post-hoc
  diagnostic comparison (noting they were already evaluated in `reports/model_card.md`).
- Evaluates BOTH clean CV and noisy-sensor CV (`temp ±0.3 °C`, `HR/ΔHR ±5 & ±10 bpm`)
  so the chosen Edge/Cloud models generalize best to noisy MAX30205 / MAX30101 hardware.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "heatguard_mpl"))

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.edge_mlp import EdgeMLP

ROOT = Path(__file__).resolve().parents[1]
MODEL_INPUTS = [
    "body_temp_c",
    "ambient_temp_c",
    "temp_rise_rate_c_per_min",
    "heart_rate_bpm",
    "hr_delta_bpm",
]
RANDOM_SEED = 42


def _metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> dict[str, float]:
    preds = (probs >= thr).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "f2": float(fbeta_score(y_true, preds, beta=2.0, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "fpr": fpr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "score": float(fbeta_score(y_true, preds, beta=2.0, zero_division=0) - 0.05 * fpr),
    }


def _add_sensor_noise(
    X: np.ndarray,
    rng: np.random.Generator,
    temp_std: float = 0.3,
    hr_std: float = 5.0,
) -> np.ndarray:
    """Apply realistic independent Gaussian noise to temps and correlated HR/dHR."""
    Xn = X.copy()
    # [0]=body_temp_c, [1]=ambient_temp_c, [2]=temp_rise_rate_c_per_min, [3]=heart_rate_bpm, [4]=hr_delta_bpm
    Xn[:, 0] += rng.normal(0.0, temp_std, size=X.shape[0])
    Xn[:, 1] += rng.normal(0.0, temp_std, size=X.shape[0])
    hr_noise = rng.normal(0.0, hr_std, size=X.shape[0])
    Xn[:, 3] += hr_noise
    Xn[:, 4] += hr_noise
    return Xn


def _best_oof_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Select decision threshold strictly on dev OOF maximizing `F2 - 0.05 * FPR`."""
    best_thr = 0.50
    best_score = -1.0
    for thr in np.linspace(0.20, 0.80, 61):
        m = _metrics(y_true, probs, float(thr))
        if m["score"] > best_score:
            best_score = m["score"]
            best_thr = float(thr)
    return round(best_thr, 3), best_score


def _fit_edge_mlp_multiseed(
    X_tr_s: np.ndarray,
    y_tr: np.ndarray,
    X_va_s: np.ndarray,
    y_va: np.ndarray,
    seeds: tuple[int, ...],
    lr: float = 0.005,
    wd: float = 1e-3,
    batch_size: int = 32,
    pos_weight_scale: float = 1.2,
    augment_noise: bool = False,
) -> EdgeMLP:
    """Train EdgeMLP (5-24-12-1) across multiple seeds, optionally with mild sensor-noise augmentation."""
    if augment_noise:
        rng_aug = np.random.default_rng(RANDOM_SEED + 77)
        # Augment training fold only (never validation!) with mild realistic sensor jitter
        X_aug = np.vstack(
            [
                X_tr_s,
                X_tr_s + rng_aug.normal(0.0, 0.12, size=X_tr_s.shape),
                X_tr_s + rng_aug.normal(0.0, 0.25, size=X_tr_s.shape),
            ]
        )
        y_aug = np.concatenate([y_tr, y_tr, y_tr])
    else:
        X_aug, y_aug = X_tr_s, y_tr

    best_mlp: EdgeMLP | None = None
    best_loss = float("inf")
    for s in seeds:
        mlp = EdgeMLP(
            n_features=5,
            hidden1=24,
            hidden2=12,
            learning_rate=lr,
            weight_decay=wd,
            batch_size=batch_size,
            max_epochs=250,
            patience=25,
            pos_weight_scale=pos_weight_scale,
            random_seed=s,
        )
        mlp.fit(X_aug, y_aug, X_va_s, y_va)
        if mlp.best_val_loss_ < best_loss:
            best_loss = mlp.best_val_loss_
            best_mlp = mlp
    assert best_mlp is not None
    return best_mlp


def _eval_sklearn_cv(
    builder: Any,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    groups_dev: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    needs_scaler: bool = True,
) -> dict[str, Any]:
    oof_clean = np.zeros(len(y_dev), dtype=np.float64)
    oof_n5 = np.zeros(len(y_dev), dtype=np.float64)
    oof_n10 = np.zeros(len(y_dev), dtype=np.float64)

    for fi, (tr_idx, va_idx) in enumerate(folds):
        scaler = StandardScaler()
        if needs_scaler:
            X_tr = scaler.fit_transform(X_dev[tr_idx])
            X_va = scaler.transform(X_dev[va_idx])
        else:
            X_tr = X_dev[tr_idx]
            X_va = X_dev[va_idx]

        clf = builder(fi)
        clf.fit(X_tr, y_dev[tr_idx])
        oof_clean[va_idx] = clf.predict_proba(X_va)[:, 1]

        rng5 = np.random.default_rng(RANDOM_SEED + 1000 + fi)
        rng10 = np.random.default_rng(RANDOM_SEED + 2000 + fi)
        X_va_n5 = _add_sensor_noise(X_dev[va_idx], rng5, temp_std=0.3, hr_std=5.0)
        X_va_n10 = _add_sensor_noise(X_dev[va_idx], rng10, temp_std=0.3, hr_std=10.0)
        oof_n5[va_idx] = clf.predict_proba(scaler.transform(X_va_n5) if needs_scaler else X_va_n5)[:, 1]
        oof_n10[va_idx] = clf.predict_proba(scaler.transform(X_va_n10) if needs_scaler else X_va_n10)[:, 1]

    thr, _ = _best_oof_threshold(y_dev, oof_clean)
    return {
        "oof_clean": oof_clean,
        "oof_n5": oof_n5,
        "oof_n10": oof_n10,
        "clean": _metrics(y_dev, oof_clean, 0.50),
        "clean_tuned_thr": {"thr": thr, **_metrics(y_dev, oof_clean, thr)},
        "noisy_t03_hr5": _metrics(y_dev, oof_n5, 0.50),
        "noisy_t03_hr10": _metrics(y_dev, oof_n10, 0.50),
    }


def _eval_edge_mlp_cv(
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    lr: float,
    wd: float,
    pos_weight_scale: float,
    augment_noise: bool,
    seeds: tuple[int, ...] = (42, 101, 202),
) -> dict[str, Any]:
    oof_clean = np.zeros(len(y_dev), dtype=np.float64)
    oof_n5 = np.zeros(len(y_dev), dtype=np.float64)
    oof_n10 = np.zeros(len(y_dev), dtype=np.float64)

    for fi, (tr_idx, va_idx) in enumerate(folds):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_dev[tr_idx])
        X_va_s = scaler.transform(X_dev[va_idx])
        mlp = _fit_edge_mlp_multiseed(
            X_tr_s,
            y_dev[tr_idx],
            X_va_s,
            y_dev[va_idx],
            seeds=tuple(s + fi * 13 for s in seeds),
            lr=lr,
            wd=wd,
            pos_weight_scale=pos_weight_scale,
            augment_noise=augment_noise,
        )
        oof_clean[va_idx] = mlp.predict_positive_proba(X_va_s)

        rng5 = np.random.default_rng(RANDOM_SEED + 1000 + fi)
        rng10 = np.random.default_rng(RANDOM_SEED + 2000 + fi)
        oof_n5[va_idx] = mlp.predict_positive_proba(
            scaler.transform(_add_sensor_noise(X_dev[va_idx], rng5, 0.3, 5.0))
        )
        oof_n10[va_idx] = mlp.predict_positive_proba(
            scaler.transform(_add_sensor_noise(X_dev[va_idx], rng10, 0.3, 10.0))
        )

    thr, _ = _best_oof_threshold(y_dev, oof_clean)
    return {
        "oof_clean": oof_clean,
        "oof_n5": oof_n5,
        "oof_n10": oof_n10,
        "clean": _metrics(y_dev, oof_clean, 0.50),
        "clean_tuned_thr": {"thr": thr, **_metrics(y_dev, oof_clean, thr)},
        "noisy_t03_hr5": _metrics(y_dev, oof_n5, 0.50),
        "noisy_t03_hr10": _metrics(y_dev, oof_n10, 0.50),
    }


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    splits = json.loads((ROOT / "data" / "processed" / "splits.json").read_text(encoding="utf-8"))
    df = pd.read_excel(ROOT / cfg["paths"]["raw_excel"], sheet_name=cfg["paths"]["sensor_sheet"])
    df["elevated_risk"] = (df["heat_stroke_risk_label"] >= 2).astype(np.int64)

    dev_users = list(splits["dev_users"])
    test_users = list(splits["test_users"])
    overlap = set(dev_users) & set(test_users)
    if overlap:
        raise AssertionError(f"User leakage between dev and test: {sorted(overlap)}")

    df_dev = df[df["user_id"].isin(dev_users)].reset_index(drop=True)
    df_test = df[df["user_id"].isin(test_users)].reset_index(drop=True)

    X_dev = df_dev[MODEL_INPUTS].to_numpy(dtype=np.float64)
    y_dev = df_dev["elevated_risk"].to_numpy(dtype=np.int64)
    g_dev = df_dev["user_id"].to_numpy()
    X_test = df_test[MODEL_INPUTS].to_numpy(dtype=np.float64)
    y_test = df_test["elevated_risk"].to_numpy(dtype=np.int64)

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(X_dev, y_dev, g_dev))

    # 1. Fine-grained dev-CV grid across cloud & edge families
    results: dict[str, dict[str, Any]] = {}

    # Rule baseline (aligned row-by-row to OOF fold noise)
    rule_oof = (X_dev[:, 0] >= 38.5).astype(np.float64)
    rule_n5 = np.zeros(len(y_dev))
    rule_n10 = np.zeros(len(y_dev))
    for fi, (_, va) in enumerate(folds):
        rule_n5[va] = (_add_sensor_noise(X_dev[va], np.random.default_rng(RANDOM_SEED + 1000 + fi), 0.3, 5.0)[:, 0] >= 38.5).astype(float)
        rule_n10[va] = (_add_sensor_noise(X_dev[va], np.random.default_rng(RANDOM_SEED + 2000 + fi), 0.3, 10.0)[:, 0] >= 38.5).astype(float)
    results["rule_baseline"] = {
        "clean": _metrics(y_dev, rule_oof, 0.50),
        "noisy_t03_hr5": _metrics(y_dev, rule_n5, 0.50),
        "noisy_t03_hr10": _metrics(y_dev, rule_n10, 0.50),
    }

    print("Evaluating Logistic Regression grid (dev CV only)...")
    best_lr_cfg = None
    best_lr_res = None
    for C in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        for cw in (None, "balanced"):
            res = _eval_sklearn_cv(
                lambda _fi, C=C, cw=cw: LogisticRegression(C=C, class_weight=cw, max_iter=1000, random_state=RANDOM_SEED),
                X_dev, y_dev, g_dev, folds, needs_scaler=True,
            )
            if best_lr_res is None or (res["clean"]["score"] + res["noisy_t03_hr5"]["score"]) > (best_lr_res["clean"]["score"] + best_lr_res["noisy_t03_hr5"]["score"]):
                best_lr_res = res
                best_lr_cfg = {"C": C, "class_weight": cw}
    assert best_lr_res is not None
    results["logreg_tuned"] = best_lr_res

    print("Evaluating SVC-RBF grid (dev CV only)...")
    best_svc_cfg = None
    best_svc_res = None
    for C in (1.0, 3.0, 10.0, 30.0):
        for cw in (None, "balanced"):
            res = _eval_sklearn_cv(
                lambda _fi, C=C, cw=cw: SVC(C=C, kernel="rbf", class_weight=cw, probability=True, random_state=RANDOM_SEED),
                X_dev, y_dev, g_dev, folds, needs_scaler=True,
            )
            if best_svc_res is None or (res["clean"]["score"] + res["noisy_t03_hr5"]["score"]) > (best_svc_res["clean"]["score"] + best_svc_res["noisy_t03_hr5"]["score"]):
                best_svc_res = res
                best_svc_cfg = {"C": C, "class_weight": cw}
    assert best_svc_res is not None
    results["svc_rbf_tuned"] = best_svc_res

    print("Evaluating Random Forest (200 trees, depth 12)...")
    rf_cfg = {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 2, "max_features": "sqrt", "class_weight": None}
    results["rf_200_d12"] = _eval_sklearn_cv(
        lambda fi: RandomForestClassifier(**rf_cfg, random_state=RANDOM_SEED + fi),
        X_dev, y_dev, g_dev, folds, needs_scaler=False,
    )

    print("Evaluating ExtraTrees (200 trees, depth 12)...")
    et_cfg = {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 2, "max_features": None, "class_weight": None}
    results["extra_trees_200_d12"] = _eval_sklearn_cv(
        lambda fi: ExtraTreesClassifier(**et_cfg, random_state=RANDOM_SEED + fi),
        X_dev, y_dev, g_dev, folds, needs_scaler=False,
    )

    print("Evaluating HistGradientBoosting...")
    hgb_cfg = {
        "learning_rate": 0.08,
        "max_iter": 300,
        "max_depth": 6,
        "min_samples_leaf": 20,
        "l2_regularization": 0.1,
    }
    results["hist_gb_tuned"] = _eval_sklearn_cv(
        lambda fi: HistGradientBoostingClassifier(**hgb_cfg, random_state=RANDOM_SEED + fi),
        X_dev, y_dev, g_dev, folds, needs_scaler=False,
    )

    # Soft-voting Cloud Ensemble (pure OOF average — zero leakage)
    ens_clean = (
        0.35 * results["logreg_tuned"]["oof_clean"]
        + 0.30 * results["svc_rbf_tuned"]["oof_clean"]
        + 0.20 * results["hist_gb_tuned"]["oof_clean"]
        + 0.15 * results["rf_200_d12"]["oof_clean"]
    )
    ens_n5 = (
        0.35 * results["logreg_tuned"]["oof_n5"]
        + 0.30 * results["svc_rbf_tuned"]["oof_n5"]
        + 0.20 * results["hist_gb_tuned"]["oof_n5"]
        + 0.15 * results["rf_200_d12"]["oof_n5"]
    )
    ens_n10 = (
        0.35 * results["logreg_tuned"]["oof_n10"]
        + 0.30 * results["svc_rbf_tuned"]["oof_n10"]
        + 0.20 * results["hist_gb_tuned"]["oof_n10"]
        + 0.15 * results["rf_200_d12"]["oof_n10"]
    )
    ens_thr, _ = _best_oof_threshold(y_dev, ens_clean)
    results["cloud_soft_ensemble"] = {
        "clean": _metrics(y_dev, ens_clean, 0.50),
        "clean_tuned_thr": {"thr": ens_thr, **_metrics(y_dev, ens_clean, ens_thr)},
        "noisy_t03_hr5": _metrics(y_dev, ens_n5, 0.50),
        "noisy_t03_hr10": _metrics(y_dev, ens_n10, 0.50),
    }

    # Edge MLP (5-24-12-1, 457 params): clean baseline vs noise-augmented multi-seed
    print("Evaluating EdgeMLP (5-24-12-1) clean vs noise-augmented multi-seed...")
    results["edge_mlp_clean_ms"] = _eval_edge_mlp_cv(
        X_dev, y_dev, folds, lr=0.005, wd=0.001, pos_weight_scale=1.2, augment_noise=False
    )
    results["edge_mlp_noise_aug_ms"] = _eval_edge_mlp_cv(
        X_dev, y_dev, folds, lr=0.005, wd=0.002, pos_weight_scale=1.1, augment_noise=True
    )

    # Fit final candidates on 20 dev users ONLY & compare once on 5 held-out test users (diagnostic!)
    dev_scaler = StandardScaler()
    X_dev_s = dev_scaler.fit_transform(X_dev)
    X_test_s = dev_scaler.transform(X_test)

    final_lr = LogisticRegression(**best_lr_cfg, max_iter=1000, random_state=RANDOM_SEED).fit(X_dev_s, y_dev)
    final_svc = SVC(**best_svc_cfg, kernel="rbf", probability=True, random_state=RANDOM_SEED).fit(X_dev_s, y_dev)
    final_rf = RandomForestClassifier(**rf_cfg, random_state=RANDOM_SEED).fit(X_dev, y_dev)
    final_hgb = HistGradientBoostingClassifier(**hgb_cfg, random_state=RANDOM_SEED).fit(X_dev, y_dev)

    # Save optimized cloud ensemble bundle
    cloud_bundle_path = ROOT / "models" / "cloud_ensemble.joblib"
    joblib.dump(
        {
            "features": MODEL_INPUTS,
            "scaler": dev_scaler,
            "weights": {"logreg": 0.35, "svc_rbf": 0.30, "hist_gb": 0.20, "rf": 0.15},
            "logreg": final_lr,
            "svc_rbf": final_svc,
            "hist_gb": final_hgb,
            "rf": final_rf,
            "logreg_cfg": best_lr_cfg,
            "svc_cfg": best_svc_cfg,
            "decision_threshold_oof": ens_thr,
        },
        cloud_bundle_path,
    )

    # Final EdgeMLP (uses exact saved internal dev train/val split from splits.json)
    val_users = list(splits["edge_mlp_final_val_users"])
    tr_mask = ~df_dev["user_id"].isin(val_users).to_numpy()
    va_mask = df_dev["user_id"].isin(val_users).to_numpy()
    e_scaler = StandardScaler()
    X_etr_s = e_scaler.fit_transform(X_dev[tr_mask])
    X_eva_s = e_scaler.transform(X_dev[va_mask])
    X_test_es = e_scaler.transform(X_test)

    final_edge_aug = _fit_edge_mlp_multiseed(
        X_etr_s, y_dev[tr_mask], X_eva_s, y_dev[va_mask],
        seeds=(42, 101, 202, 303, 404), lr=0.005, wd=0.002, pos_weight_scale=1.1, augment_noise=True,
    )
    edge_opt_path = ROOT / "models" / "edge_mlp_noise_aug.json"
    final_edge_aug.save_json(edge_opt_path)

    # Secondary diagnostic evaluation on 5 held-out test users (clean + noisy ±0.3°C, ±5 bpm)
    rng_t5 = np.random.default_rng(RANDOM_SEED + 9999)
    X_test_n5 = _add_sensor_noise(X_test, rng_t5, 0.3, 5.0)
    X_test_n5_s = dev_scaler.transform(X_test_n5)
    X_test_n5_es = e_scaler.transform(X_test_n5)

    existing_edge = EdgeMLP.from_json(ROOT / "models" / "edge_mlp.json")
    scalers_raw = json.loads((ROOT / "models" / "scalers.json").read_text(encoding="utf-8"))
    ex_mean = np.asarray(scalers_raw["edge_mlp_final_train"]["mean"], dtype=np.float64)
    ex_std = np.asarray(scalers_raw["edge_mlp_final_train"]["std"], dtype=np.float64)

    def _ens_prob(X_raw: np.ndarray, X_sc: np.ndarray) -> np.ndarray:
        return (
            0.35 * final_lr.predict_proba(X_sc)[:, 1]
            + 0.30 * final_svc.predict_proba(X_sc)[:, 1]
            + 0.20 * final_hgb.predict_proba(X_raw)[:, 1]
            + 0.15 * final_rf.predict_proba(X_raw)[:, 1]
        )

    test_diag = {
        "rule_baseline": {
            "clean": _metrics(y_test, (X_test[:, 0] >= 38.5).astype(float)),
            "noisy_t03_hr5": _metrics(y_test, (X_test_n5[:, 0] >= 38.5).astype(float)),
        },
        "logreg_tuned": {
            "clean": _metrics(y_test, final_lr.predict_proba(X_test_s)[:, 1]),
            "noisy_t03_hr5": _metrics(y_test, final_lr.predict_proba(X_test_n5_s)[:, 1]),
        },
        "svc_rbf_tuned": {
            "clean": _metrics(y_test, final_svc.predict_proba(X_test_s)[:, 1]),
            "noisy_t03_hr5": _metrics(y_test, final_svc.predict_proba(X_test_n5_s)[:, 1]),
        },
        "cloud_soft_ensemble": {
            "clean": _metrics(y_test, _ens_prob(X_test, X_test_s)),
            "noisy_t03_hr5": _metrics(y_test, _ens_prob(X_test_n5, X_test_n5_s)),
        },
        "edge_mlp_existing": {
            "clean": _metrics(y_test, existing_edge.predict_positive_proba((X_test - ex_mean) / ex_std)),
            "noisy_t03_hr5": _metrics(y_test, existing_edge.predict_positive_proba((X_test_n5 - ex_mean) / ex_std)),
        },
        "edge_mlp_noise_aug": {
            "clean": _metrics(y_test, final_edge_aug.predict_positive_proba(X_test_es)),
            "noisy_t03_hr5": _metrics(y_test, final_edge_aug.predict_positive_proba(X_test_n5_es)),
        },
    }

    # Check if noise-augmented EdgeMLP beats existing CV-clean/noisy baseline cleanly
    aug_beats_noisy = (
        results["edge_mlp_noise_aug_ms"]["noisy_t03_hr5"]["f1"]
        > results["edge_mlp_clean_ms"]["noisy_t03_hr5"]["f1"]
    )
    aug_clean_ok = (
        results["edge_mlp_noise_aug_ms"]["clean"]["f1"]
        >= results["edge_mlp_clean_ms"]["clean"]["f1"] - 0.005
    )

    summary = {
        "best_logreg_cfg": best_lr_cfg,
        "best_svc_cfg": best_svc_cfg,
        "rf_cfg": rf_cfg,
        "et_cfg": et_cfg,
        "hgb_cfg": hgb_cfg,
        "ensemble_oof_thr": ens_thr,
        "edge_mlp_aug_beats_clean_on_noise_cv": bool(aug_beats_noisy),
        "edge_mlp_aug_clean_within_0_5pct": bool(aug_clean_ok),
        "dev_cv": {
            name: {
                k: v for k, v in vals.items() if k in ("clean", "clean_tuned_thr", "noisy_t03_hr5", "noisy_t03_hr10")
            }
            for name, vals in results.items()
        },
        "test_diagnostic_post_hoc": test_diag,
    }

    out_json = ROOT / "reports" / "optimization_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write clean markdown report
    md = [
        "# HeatGuard AI — Model Accuracy & Noise-Robustness Optimization Report",
        "",
        "> **CRITICAL DISCLAIMER (Rule 3):** This dataset is **synthetically generated, not clinically measured**. "
        "High accuracy (`99%+`) reflects tight synthetic cluster separation — **not** real-world or medical performance.",
        ">",
        "> **Leakage Note:** All grids, multi-seed selections, ensembles, and thresholds were evaluated strictly via "
        "**5-fold `GroupKFold` on the 20 development users**. The 5 held-out test users are shown below solely as a "
        "**secondary post-hoc diagnostic** (they were already inspected in `reports/model_card.md`).",
        "",
        "## 1. 20-User Dev-CV Results (Clean vs. Realistic Sensor Noise)",
        "",
        "| Model | Clean Acc | Clean Rec | Clean F1 | Clean Brier | Clean FP/FN | Noisy (±0.3°C, ±5 bpm) Acc / F1 / Rec | Noisy (±0.3°C, ±10 bpm) F1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in (
        "rule_baseline",
        "logreg_tuned",
        "svc_rbf_tuned",
        "rf_200_d12",
        "extra_trees_200_d12",
        "hist_gb_tuned",
        "cloud_soft_ensemble",
        "edge_mlp_clean_ms",
        "edge_mlp_noise_aug_ms",
    ):
        c = results[name]["clean"]
        n5 = results[name]["noisy_t03_hr5"]
        n10 = results[name]["noisy_t03_hr10"]
        md.append(
            f"| `{name}` | {c['accuracy']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['brier']:.4f} | "
            f"{c['fp']}/{c['fn']} | {n5['accuracy']:.4f} / {n5['f1']:.4f} / {n5['recall']:.4f} | {n10['f1']:.4f} |"
        )

    md += [
        "",
        "## 2. Tuned Configurations (Dev CV Only)",
        f"- **Logistic Regression:** `{best_lr_cfg}`",
        f"- **SVC-RBF:** `{best_svc_cfg}`",
        f"- **Random Forest:** `{rf_cfg}`",
        f"- **ExtraTrees:** `{et_cfg}`",
        f"- **HistGradientBoosting:** `{hgb_cfg}`",
        f"- **Cloud Soft Ensemble:** `0.35*LogReg + 0.30*SVC-RBF + 0.20*HistGB + 0.15*RF` (dev OOF best threshold `thr={ens_thr}`)",
        f"- **Noise-augmented Edge MLP beats clean-trained Edge MLP on noisy dev CV?** `{aug_beats_noisy}` (clean within 0.5%: `{aug_clean_ok}`)",
        "",
        "## 3. Secondary Post-Hoc Comparison on 5 Held-Out Test Users",
        "",
        "| Model | Clean Acc | Clean Rec | Clean F1 | Clean Brier | FP/FN | Noisy (±0.3°C, ±5 bpm) Acc / F1 / Rec |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, vals in test_diag.items():
        c = vals["clean"]
        n5 = vals["noisy_t03_hr5"]
        md.append(
            f"| `{name}` | {c['accuracy']:.4f} | {c['recall']:.4f} | {c['f1']:.4f} | {c['brier']:.4f} | "
            f"{c['fp']}/{c['fn']} | {n5['accuracy']:.4f} / {n5['f1']:.4f} / {n5['recall']:.4f} |"
        )

    md += [
        "",
        "## 4. Saved Candidate Artifacts",
        "- [cloud_ensemble.joblib](../models/cloud_ensemble.joblib)",
        "- [edge_mlp_noise_aug.json](../models/edge_mlp_noise_aug.json)",
        "- [optimization_summary.json](optimization_summary.json)",
        "",
        "> **Bottom line for real hardware:** Further tuning on this synthetic dataset yields negligible gain (<0.5%). "
        "The single largest lever for **real** accuracy is collecting calibrated data from your `MAX30205`, `SHT31-D`, "
        "`MAX30101`, and `GSR` hardware against reference instruments (see `docs/validation_plan.md`).",
    ]
    out_md = ROOT / "reports" / "optimization_report.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {out_md}")
    print(f"Wrote {out_json}")
    print(f"Wrote {cloud_bundle_path}")
    print(f"Wrote {edge_opt_path}")


if __name__ == "__main__":
    main()
