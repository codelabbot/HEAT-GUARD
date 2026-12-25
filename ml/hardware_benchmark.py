"""Hardware-capable tiny model benchmark, noise-robust training, stress tests & INT8 export.

Designed specifically for the confirmed ESP32-S3 wearable hardware:
  - MAX30205 (contact temp), SHT31-D (ambient temp/RH), MAX30101 (PPG HR), GSR ADC.

Scientific Rules enforced:
  - Rule 1: Dataset (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`) is SYNTHETIC.
            Scores measure synthetic robustness, NOT clinical or real-world accuracy.
  - Rule 3: All tuning, augmentation choices, and model selection happen STRICTLY
            on the 20 development users (5-fold GroupKFold). Scalers are fit on
            training folds only. The 5 held-out test users are evaluated ONCE at
            the end solely for final stress-test reporting.
  - No silent skin_temp substitution: external `X-data1-1km.csv` is probed separately.

Run:
    python -m ml.hardware_benchmark
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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
from sklearn.preprocessing import StandardScaler

from ml.data import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config, load_workbook_sheets, resolve_path
from ml.edge_mlp import EdgeMLP
from ml.export import export_edge_package, quantize_edge_mlp
from ml.features import MODEL_INPUT_COLUMNS, assert_no_user_leakage, load_splits_json

SYNTHETIC_DISCLAIMER = (
    "SYNTHETIC DATASET ONLY — Scores below verify software and noise-robustness behavior "
    "on synthetic data, NOT real-world or clinical performance."
)


def _metrics(y_true: np.ndarray, probs: np.ndarray, thr: float = 0.50) -> dict[str, float]:
    preds = (probs >= thr).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    f2 = float(fbeta_score(y_true, preds, beta=2.0, zero_division=0))
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "f2": f2,
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "fpr": fpr,
        "fp": int(fp),
        "fn": int(fn),
        "score": float(f2 - 0.05 * fpr),
    }


def _augment_training(
    X_raw: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Create noise-augmented training copies strictly inside a training fold."""
    if mode == "none":
        return X_raw, y

    copies_x = [X_raw]
    copies_y = [y]
    n_aug = 3 if mode in {"noise_aug", "noise_bias_dropout"} else 2

    for _ in range(n_aug):
        xa = X_raw.copy()
        # [0]=body_temp_c, [1]=ambient_temp_c, [2]=temp_rise_rate_c_per_min, [3]=heart_rate_bpm, [4]=hr_delta_bpm
        xa[:, 0] += rng.normal(0.0, 0.35, size=len(xa))
        xa[:, 1] += rng.normal(0.0, 1.2, size=len(xa))
        xa[:, 2] += rng.normal(0.0, 0.025, size=len(xa))
        hr_noise = rng.normal(0.0, 7.0, size=len(xa))
        xa[:, 3] += hr_noise
        xa[:, 4] += hr_noise
        if mode == "noise_bias_dropout":
            # Mild calibration drift/bias on contact temp + occasional single-sensor glitch
            xa[:, 0] += rng.uniform(-0.30, 0.30, size=len(xa))
            # Random 4% chance per sample to drop ambient_temp_c or dT/dt to training median
            meds = np.median(X_raw, axis=0)
            drop_amb = rng.random(len(xa)) < 0.04
            drop_dt = rng.random(len(xa)) < 0.04
            xa[drop_amb, 1] = meds[1]
            xa[drop_dt, 2] = meds[2]
        copies_x.append(xa)
        copies_y.append(y)

    return np.vstack(copies_x), np.concatenate(copies_y)


def _apply_stress_scenario(
    X_raw: np.ndarray,
    medians: np.ndarray,
    scenario: str,
    seed: int,
) -> np.ndarray:
    """Apply deterministic wearable stress perturbations to test evaluation matrix."""
    rng = np.random.default_rng(seed)
    xn = X_raw.copy()
    n = len(xn)

    if scenario == "clean":
        return xn
    if scenario == "light_noise":
        xn[:, 0] += rng.normal(0.0, 0.15, n)
        xn[:, 1] += rng.normal(0.0, 0.5, n)
        xn[:, 2] += rng.normal(0.0, 0.01, n)
        h = rng.normal(0.0, 2.0, n)
        xn[:, 3] += h
        xn[:, 4] += h
    elif scenario == "moderate_noise":
        xn[:, 0] += rng.normal(0.0, 0.30, n)
        xn[:, 1] += rng.normal(0.0, 1.0, n)
        xn[:, 2] += rng.normal(0.0, 0.02, n)
        h = rng.normal(0.0, 5.0, n)
        xn[:, 3] += h
        xn[:, 4] += h
    elif scenario == "heavy_noise":
        xn[:, 0] += rng.normal(0.0, 0.50, n)
        xn[:, 1] += rng.normal(0.0, 2.0, n)
        xn[:, 2] += rng.normal(0.0, 0.04, n)
        h = rng.normal(0.0, 10.0, n)
        xn[:, 3] += h
        xn[:, 4] += h
    elif scenario == "combined_worst_case":
        xn[:, 0] += rng.normal(0.0, 0.40, n) - 0.25  # noise + cold bias
        xn[:, 1] += rng.normal(0.0, 1.5, n)
        xn[:, 2] += rng.normal(0.0, 0.03, n)
        h = rng.normal(0.0, 8.0, n)
        xn[:, 3] += h
        xn[:, 4] += h
    elif scenario == "ppg_motion_burst_spikes":
        h = rng.normal(0.0, 10.0, n)
        spikes = (rng.random(n) < 0.08) * rng.choice([-35.0, 40.0], size=n)
        xn[:, 3] = np.clip(xn[:, 3] + h + spikes, 40.0, 220.0)
        xn[:, 4] = xn[:, 4] + h + spikes
    elif scenario == "body_temp_bias_minus_0_5c":
        xn[:, 0] -= 0.50
    elif scenario == "body_temp_bias_plus_0_5c":
        xn[:, 0] += 0.50
    elif scenario == "ambient_bias_plus_2_0c":
        xn[:, 1] += 2.0
    elif scenario == "missing_ambient_temp":
        xn[:, 1] = medians[1]
    elif scenario == "missing_temp_rise_rate":
        xn[:, 2] = medians[2]
    elif scenario == "missing_heart_rate":
        xn[:, 3] = medians[3]
    elif scenario == "missing_hr_delta":
        xn[:, 4] = medians[4]
    elif scenario == "missing_body_temp_critical":
        xn[:, 0] = medians[0]
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return xn


STRESS_SCENARIOS: tuple[str, ...] = (
    "clean",
    "light_noise",
    "moderate_noise",
    "heavy_noise",
    "combined_worst_case",
    "ppg_motion_burst_spikes",
    "body_temp_bias_minus_0_5c",
    "body_temp_bias_plus_0_5c",
    "ambient_bias_plus_2_0c",
    "missing_ambient_temp",
    "missing_temp_rise_rate",
    "missing_heart_rate",
    "missing_hr_delta",
    "missing_body_temp_critical",
)


def _train_candidate(
    spec: dict[str, Any],
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    X_va_raw: np.ndarray,
    y_va: np.ndarray,
    seed: int,
) -> tuple[Any, StandardScaler]:
    rng = np.random.default_rng(seed)
    X_aug, y_aug = _augment_training(X_tr_raw, y_tr, rng, spec["aug"])
    # Fit scaler STRICTLY on training fold data (never val/test)
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr_s = scaler.transform(X_aug)
    X_va_s = scaler.transform(X_va_raw)

    if spec["kind"] == "logreg":
        clf = LogisticRegression(C=spec["C"], class_weight="balanced", max_iter=2000, random_state=seed)
        clf.fit(X_tr_s, y_aug)
        return clf, scaler

    mlp = EdgeMLP(
        n_features=5,
        hidden1=spec["h1"],
        hidden2=spec["h2"],
        learning_rate=spec["lr"],
        weight_decay=spec["wd"],
        batch_size=spec["bs"],
        max_epochs=180,
        patience=18,
        pos_weight_scale=spec["pos_w"],
        random_seed=seed,
    )
    mlp.fit(X_tr_s, y_aug, X_va_s, y_va)
    return mlp, scaler


def _predict_candidate(spec: dict[str, Any], model: Any, scaler: StandardScaler, X_raw: np.ndarray) -> np.ndarray:
    xs = scaler.transform(X_raw)
    if spec["kind"] == "logreg":
        return model.predict_proba(xs)[:, 1]
    return model.predict_positive_proba(xs)


def _candidate_raw_int8_bytes(spec: dict[str, Any]) -> int:
    if spec["kind"] == "logreg":
        return 6 * 4  # 5 float weights + 1 bias = 24 bytes
    h1, h2 = spec["h1"], spec["h2"]
    return (5 * h1 + h1 * h2 + h2 * 1) + (h1 + h2 + 1) * 4  # int8 weights + int32 biases


def run_hardware_benchmark() -> dict[str, Any]:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    seed = int(cfg["project"]["random_seed"])
    splits = load_splits_json(resolve_path(cfg["paths"]["splits_json"], PROJECT_ROOT))
    df_all, _, _ = load_workbook_sheets(
        resolve_path(cfg["paths"]["raw_excel"], PROJECT_ROOT),
        sensor_sheet=cfg["paths"]["sensor_sheet"],
        dictionary_sheet=cfg["paths"]["dictionary_sheet"],
        summary_sheet=cfg["paths"]["summary_sheet"],
    )
    assert_no_user_leakage(splits, df_all)
    df_all = df_all.copy()
    df_all["elevated_risk"] = (df_all["heat_stroke_risk_label"].to_numpy(dtype=np.int64) >= 2).astype(np.int64)
    df_idx = df_all.set_index("record_id", drop=False)
    feats = list(MODEL_INPUT_COLUMNS)

    candidates: list[dict[str, Any]] = [
        {"name": "tiny_logreg_clean", "kind": "logreg", "C": 1.0, "aug": "none"},
        {"name": "tiny_logreg_noise_aug", "kind": "logreg", "C": 1.0, "aug": "noise_bias_dropout"},
        {"name": "edge_mlp_16_8_noise_aug", "kind": "mlp", "h1": 16, "h2": 8, "lr": 0.005, "wd": 1e-3, "bs": 32, "pos_w": 1.3, "aug": "noise_aug"},
        {"name": "edge_mlp_24_12_clean", "kind": "mlp", "h1": 24, "h2": 12, "lr": 0.005, "wd": 6e-4, "bs": 32, "pos_w": 1.5, "aug": "none"},
        {"name": "edge_mlp_24_12_noise_aug", "kind": "mlp", "h1": 24, "h2": 12, "lr": 0.005, "wd": 1e-3, "bs": 32, "pos_w": 1.5, "aug": "noise_aug"},
        {"name": "edge_mlp_24_12_robust_full", "kind": "mlp", "h1": 24, "h2": 12, "lr": 0.005, "wd": 1e-3, "bs": 32, "pos_w": 1.6, "aug": "noise_bias_dropout"},
    ]

    print(SYNTHETIC_DISCLAIMER)
    print("=== 5-Fold GroupKFold Dev-CV Hardware Model Benchmark (20 Dev Users ONLY) ===")
    cv_summary: dict[str, Any] = {}
    for spec in candidates:
        name = spec["name"]
        oof_y: list[np.ndarray] = []
        oof_clean: list[np.ndarray] = []
        oof_mod: list[np.ndarray] = []
        oof_heavy: list[np.ndarray] = []
        oof_comb: list[np.ndarray] = []
        for f in splits.folds:
            X_tr = df_idx.loc[f.train_record_ids, feats].to_numpy(dtype=np.float64)
            y_tr = df_idx.loc[f.train_record_ids, "elevated_risk"].to_numpy(dtype=np.int64)
            X_va = df_idx.loc[f.val_record_ids, feats].to_numpy(dtype=np.float64)
            y_va = df_idx.loc[f.val_record_ids, "elevated_risk"].to_numpy(dtype=np.int64)
            meds = np.median(X_tr, axis=0)

            model, scaler = _train_candidate(spec, X_tr, y_tr, X_va, y_va, seed + f.fold * 13)
            oof_y.append(y_va)
            oof_clean.append(_predict_candidate(spec, model, scaler, X_va))
            oof_mod.append(_predict_candidate(spec, model, scaler, _apply_stress_scenario(X_va, meds, "moderate_noise", 100 + f.fold)))
            oof_heavy.append(_predict_candidate(spec, model, scaler, _apply_stress_scenario(X_va, meds, "heavy_noise", 200 + f.fold)))
            oof_comb.append(_predict_candidate(spec, model, scaler, _apply_stress_scenario(X_va, meds, "combined_worst_case", 300 + f.fold)))

        yy = np.concatenate(oof_y)
        mc = _metrics(yy, np.concatenate(oof_clean))
        mm = _metrics(yy, np.concatenate(oof_mod))
        mh = _metrics(yy, np.concatenate(oof_heavy))
        mw = _metrics(yy, np.concatenate(oof_comb))
        raw_bytes = _candidate_raw_int8_bytes(spec)
        hw_score = 0.25 * mc["score"] + 0.30 * mm["score"] + 0.20 * mh["score"] + 0.25 * mw["score"]
        cv_summary[name] = {
            "spec": spec,
            "raw_bytes": raw_bytes,
            "under_10kb": raw_bytes < 10240,
            "hw_robust_score": float(hw_score),
            "clean": mc,
            "moderate_noise": mm,
            "heavy_noise": mh,
            "combined_worst_case": mw,
        }
        print(
            f"  {name:28s} | {raw_bytes:4d} B | hw_score={hw_score:.4f} "
            f"| clean_F1={mc['f1']:.4f} | mod_F1={mm['f1']:.4f} | heavy_F1={mh['f1']:.4f} | worst_F1={mw['f1']:.4f} worst_Rec={mw['recall']:.4f}"
        )

    # Select best EdgeMLP candidate strictly from dev CV for firmware/model_data.h export!
    mlp_names = [s["name"] for s in candidates if s["kind"] == "mlp"]
    best_mlp_name = max(mlp_names, key=lambda n: (cv_summary[n]["hw_robust_score"], -cv_summary[n]["combined_worst_case"]["brier"]))
    best_mlp_spec = cv_summary[best_mlp_name]["spec"]
    best_overall_name = max(cv_summary.keys(), key=lambda n: (cv_summary[n]["hw_robust_score"], -cv_summary[n]["combined_worst_case"]["brier"]))
    print(f"\n[SELECT] Best overall tiny model (CV): {best_overall_name}")
    print(f"[SELECT] Best EdgeMLP for firmware/model_data.h (CV): {best_mlp_name}")

    # Fit final best EdgeMLP on 16 internal dev train users (multi-seed best on 4 internal dev val users — ZERO test users!)
    tr_ids = df_all.loc[df_all["user_id"].isin(splits.edge_mlp_final_train_users), "record_id"].astype(int).tolist()
    va_ids = df_all.loc[df_all["user_id"].isin(splits.edge_mlp_final_val_users), "record_id"].astype(int).tolist()
    X_ftr = df_idx.loc[tr_ids, feats].to_numpy(dtype=np.float64)
    y_ftr = df_idx.loc[tr_ids, "elevated_risk"].to_numpy(dtype=np.int64)
    X_fva = df_idx.loc[va_ids, feats].to_numpy(dtype=np.float64)
    y_fva = df_idx.loc[va_ids, "elevated_risk"].to_numpy(dtype=np.int64)

    best_seed_model: EdgeMLP | None = None
    best_seed_scaler: StandardScaler | None = None
    best_seed_score = -1.0
    for s_off in (0, 7, 21, 42, 99):
        m_try, sc_try = _train_candidate(best_mlp_spec, X_ftr, y_ftr, X_fva, y_fva, seed + s_off)
        X_fva_worst = _apply_stress_scenario(X_fva, np.median(X_ftr, axis=0), "combined_worst_case", 700 + s_off)
        pv = _predict_candidate(best_mlp_spec, m_try, sc_try, X_fva_worst)
        sc_val = _metrics(y_fva, pv)["score"]
        if sc_val > best_seed_score:
            best_seed_score = sc_val
            best_seed_model = m_try
            best_seed_scaler = sc_try

    assert best_seed_model is not None and best_seed_scaler is not None

    # Only save promoted model into models/edge_mlp.json if h1==24 & h2==12 (matches existing firmware header arch)
    # or export directly — ml/export.py dynamically writes the layer shapes into firmware/model_data.h!
    models_dir = PROJECT_ROOT / "models"
    best_seed_model.save_json(models_dir / "edge_mlp.json")
    export_summary = export_edge_package(DEFAULT_CONFIG_PATH)

    # Now evaluate FULL 14-scenario stress test + Float32 vs INT8 parity on the 5 untouched held-out test users!
    X_test = df_idx.loc[splits.test_record_ids, feats].to_numpy(dtype=np.float64)
    y_test = df_idx.loc[splits.test_record_ids, "elevated_risk"].to_numpy(dtype=np.int64)
    dev_medians = np.median(df_idx.loc[splits.dev_record_ids, feats].to_numpy(dtype=np.float64), axis=0)

    rng_rep = np.random.default_rng(seed)
    X_rep_s = best_seed_scaler.transform(X_ftr[rng_rep.choice(len(X_ftr), size=min(400, len(X_ftr)), replace=False)])
    qmodel = quantize_edge_mlp(best_seed_model, X_rep_s)

    # Also fit baseline clean EdgeMLP & LogReg for side-by-side held-out stress comparison
    clean_mlp_spec = candidates[3]
    clean_mlp, clean_sc = _train_candidate(clean_mlp_spec, X_ftr, y_ftr, X_fva, y_fva, seed)
    robust_lr_spec = candidates[1]
    X_dev = df_idx.loc[splits.dev_record_ids, feats].to_numpy(dtype=np.float64)
    y_dev = df_idx.loc[splits.dev_record_ids, "elevated_risk"].to_numpy(dtype=np.int64)
    robust_lr, lr_sc = _train_candidate(robust_lr_spec, X_dev, y_dev, X_fva, y_fva, seed)

    stress_rows: list[dict[str, Any]] = []
    for idx_s, scen in enumerate(STRESS_SCENARIOS):
        X_st = _apply_stress_scenario(X_test, dev_medians, scen, 1000 + idx_s)
        X_st_s = best_seed_scaler.transform(X_st)
        p_fp = best_seed_model.predict_positive_proba(X_st_s)
        p_q = qmodel.predict_positive_proba(X_st_s)
        p_clean_mlp = _predict_candidate(clean_mlp_spec, clean_mlp, clean_sc, X_st)
        p_lr = _predict_candidate(robust_lr_spec, robust_lr, lr_sc, X_st)
        agree = float(np.mean((p_fp >= 0.50) == (p_q >= 0.50)) * 100.0)
        max_diff = float(np.max(np.abs(p_fp - p_q)))
        stress_rows.append(
            {
                "scenario": scen,
                "clean_edge_mlp": _metrics(y_test, p_clean_mlp),
                "robust_edge_mlp_fp32": _metrics(y_test, p_fp),
                "robust_edge_mlp_int8": _metrics(y_test, p_q),
                "tiny_logreg_robust": _metrics(y_test, p_lr),
                "int8_agreement_pct": agree,
                "int8_max_abs_diff": max_diff,
            }
        )

    # Monotonicity sweep: body_temp 36.5 -> 41.0 C while other sensors stay warm & steady
    temps = [36.5, 37.0, 37.5, 38.0, 38.5, 39.0, 39.5, 40.0, 40.5, 41.0]
    sweep_arr = np.array([[t, 38.0, 0.06, 125.0, 58.0] for t in temps], dtype=np.float64)
    sweep_probs = qmodel.predict_positive_proba(best_seed_scaler.transform(sweep_arr))
    monotonic = bool(all(sweep_probs[i] <= sweep_probs[i + 1] + 1e-6 for i in range(len(sweep_probs) - 1)))

    # Inference throughput check on Python host
    t0 = time.perf_counter()
    for _ in range(10):
        _ = best_seed_model.predict_positive_proba(best_seed_scaler.transform(X_test))
    lat_ms = ((time.perf_counter() - t0) * 1000.0) / (10 * len(X_test))

    summary = {
        "disclaimer": SYNTHETIC_DISCLAIMER,
        "selected_overall_cv": best_overall_name,
        "selected_edge_mlp_for_firmware": best_mlp_name,
        "best_mlp_spec": best_mlp_spec,
        "best_mlp_host_latency_ms_per_row": float(lat_ms),
        "cv_benchmark": cv_summary,
        "edge_export": export_summary,
        "heldout_test_users": splits.test_users,
        "heldout_stress_tests": stress_rows,
        "monotonic_body_temp_sweep": {
            "passed": monotonic,
            "temps_c": temps,
            "int8_probs": [round(float(p), 5) for p in sweep_probs],
        },
    }
    out_json = PROJECT_ROOT / "reports" / "hardware_model_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write Markdown report
    lines = [
        "# HeatGuard AI — Hardware-Capable Model Benchmark & Stress Report",
        "",
        f"> **CRITICAL DISCLAIMER (Rule 1):** {SYNTHETIC_DISCLAIMER}",
        ">",
        "> **Selection Hygiene (Rule 3):** All candidates, augmentations, and multi-seed restarts were selected strictly on the **20 dev users** (5-fold `GroupKFold` / 16-train 4-val). The **5 held-out test users** (`" + ", ".join(splits.test_users) + "`) were evaluated solely for the stress-test tables below.",
        "",
        "## 1. Dev-CV Hardware Candidate Comparison (20 Dev Users)",
        "",
        "| Candidate | Raw Size | HW Robust Score | Clean F1 | Mod Noise F1 | Heavy Noise F1 | Combined Worst F1 / Rec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, c in cv_summary.items():
        lines.append(
            f"| `{name}` | `{c['raw_bytes']} B` | `{c['hw_robust_score']:.4f}` | "
            f"`{c['clean']['f1']:.4f}` | `{c['moderate_noise']['f1']:.4f}` | "
            f"`{c['heavy_noise']['f1']:.4f}` | `{c['combined_worst_case']['f1']:.4f} / {c['combined_worst_case']['recall']:.4f}` |"
        )
    lines += [
        "",
        f"- **Selected best overall tiny model (CV):** `{best_overall_name}`",
        f"- **Selected & exported EdgeMLP (`firmware/model_data.h`):** `{best_mlp_name}` (`{export_summary['raw_quantized_bytes']} B` raw INT8 weights+biases, host Python latency `{lat_ms:.5f} ms/row`)",
        f"- **Clean Test Float32 vs INT8 agreement:** `{export_summary['prediction_agreement_pct']:.2f}%` (max diff `{export_summary['max_abs_prob_diff']:.5f}`)",
        f"- **TFLM tensor arena (< 20 kB):** `{export_summary['tflm_tensor_arena_status']}`",
        "",
        "## 2. 14-Scenario Stress Test on 5 Held-Out Test Users",
        "",
        "| Scenario | Clean EdgeMLP F1 / Rec | **Promoted Robust EdgeMLP INT8 F1 / Rec** | Tiny LogReg Robust F1 / Rec | INT8 Agree % |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in stress_rows:
        ce = r["clean_edge_mlp"]
        re = r["robust_edge_mlp_int8"]
        lr = r["tiny_logreg_robust"]
        lines.append(
            f"| `{r['scenario']}` | `{ce['f1']:.4f} / {ce['recall']:.4f}` | "
            f"**`{re['f1']:.4f} / {re['recall']:.4f}`** | `{lr['f1']:.4f} / {lr['recall']:.4f}` | "
            f"`{r['int8_agreement_pct']:.2f}%` |"
        )
    lines += [
        "",
        "## 3. Monotonicity Check (INT8 Body Temp Sweep 36.5 → 41.0 °C)",
        "",
        f"- **Monotonic non-decreasing:** `{monotonic}`",
        f"- **INT8 probabilities:** `{[round(float(p), 4) for p in sweep_probs]}`",
        "",
        "> **Hardware note:** Missing `body_temp_c` drops recall severely across ALL models — never deploy without a calibrated `MAX30205` skin-to-core estimator.",
        "",
    ]
    out_md = PROJECT_ROOT / "reports" / "hardware_model_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json.name} and {out_md.name}")
    print(f"[EXPORT] firmware/model_data.h updated ({export_summary['raw_quantized_bytes']} B, agree={export_summary['prediction_agreement_pct']:.2f}%)")
    return summary


if __name__ == "__main__":
    run_hardware_benchmark()
