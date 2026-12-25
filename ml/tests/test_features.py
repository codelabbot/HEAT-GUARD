"""Pytest suite for HeatGuard AI features, targets, user-grouped splits, scalers, and EdgeMLP."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data import DEFAULT_CONFIG_PATH, load_config, load_workbook_sheets, resolve_path  # noqa: E402
from ml.edge_mlp import EdgeMLP  # noqa: E402
from ml.features import (  # noqa: E402
    MODEL_INPUT_COLUMNS,
    assert_no_user_leakage,
    build_feature_matrix,
    create_user_splits,
    fit_fold_scalers,
)


def _load_data():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    excel_path = resolve_path(cfg["paths"]["raw_excel"], PROJECT_ROOT)
    df, _, _ = load_workbook_sheets(
        excel_path,
        sensor_sheet=cfg["paths"]["sensor_sheet"],
        dictionary_sheet=cfg["paths"]["dictionary_sheet"],
        summary_sheet=cfg["paths"]["summary_sheet"],
    )
    return cfg, df


def test_exact_five_model_inputs_and_exclusions() -> None:
    cfg, df = _load_data()
    X, y_bin, y_mc, users = build_feature_matrix(df, cfg)
    assert list(X.columns) == [
        "body_temp_c",
        "ambient_temp_c",
        "temp_rise_rate_c_per_min",
        "heart_rate_bpm",
        "hr_delta_bpm",
    ]
    assert X.shape == (5000, 5)
    assert tuple(X.columns) == MODEL_INPUT_COLUMNS
    excluded = set(cfg["features"]["excluded_columns"])
    assert set(X.columns).isdisjoint(excluded)
    assert np.array_equal(y_bin, (df["heat_stroke_risk_label"].to_numpy() >= 2).astype(np.int64))
    assert np.array_equal(y_mc, df["heat_stroke_risk_label"].to_numpy(dtype=np.int64))
    assert len(set(users)) == 25
    assert cfg["features"]["apply_skin_to_core_formula"] is False


def test_no_user_appears_on_both_sides_of_any_split() -> None:
    cfg, df = _load_data()
    splits = create_user_splits(df, cfg)
    assert len(splits.test_users) == 5
    assert len(splits.dev_users) == 20
    assert len(splits.folds) == 5
    assert set(splits.dev_users).isdisjoint(set(splits.test_users))
    for fold in splits.folds:
        assert set(fold.train_users).isdisjoint(set(fold.val_users))
        assert set(fold.train_users).isdisjoint(set(splits.test_users))
        assert set(fold.val_users).isdisjoint(set(splits.test_users))
    assert_no_user_leakage(splits, df)


def test_user_leakage_assertion_fails_when_user_overlaps() -> None:
    cfg, df = _load_data()
    splits = create_user_splits(df, cfg)
    tampered = copy.deepcopy(splits)
    # Inject a test user into fold 0 train_users
    tampered_fold0 = copy.deepcopy(tampered.folds[0])
    tampered_fold0.train_users.append(tampered.test_users[0])
    object.__setattr__(tampered, "folds", [tampered_fold0, *tampered.folds[1:]])
    raised = False
    try:
        assert_no_user_leakage(tampered, df)
    except AssertionError:
        raised = True
    assert raised, "Expected AssertionError when a test user leaks into fold 0 train_users"


def test_scalers_fit_on_training_folds_only() -> None:
    cfg, df = _load_data()
    splits = create_user_splits(df, cfg)
    feat_names = list(MODEL_INPUT_COLUMNS)
    scalers = fit_fold_scalers(df, splits, feat_names)

    by_rec = df.set_index("record_id")
    full_mean = df[feat_names].mean().to_numpy()
    for fold in splits.folds:
        sc = scalers["folds"][str(fold.fold)]
        tr_mean = by_rec.loc[fold.train_record_ids, feat_names].mean().to_numpy()
        tr_std = by_rec.loc[fold.train_record_ids, feat_names].std(ddof=0).to_numpy()
        assert np.allclose(sc["mean"], tr_mean, atol=1e-10)
        assert np.allclose(sc["std"], tr_std, atol=1e-10)
        assert not np.allclose(sc["mean"], full_mean, atol=1e-6)

    dev_mean = by_rec.loc[splits.dev_record_ids, feat_names].mean().to_numpy()
    assert np.allclose(scalers["dev_full"]["mean"], dev_mean, atol=1e-10)
    assert not np.allclose(scalers["dev_full"]["mean"], full_mean, atol=1e-6)


def test_edge_mlp_architecture_training_and_serialization(tmp_path: Path | None = None) -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(200, 5))
    y_tr = (X_tr[:, 0] > 0.4).astype(np.int64)
    X_va = rng.normal(size=(60, 5))
    y_va = (X_va[:, 0] > 0.4).astype(np.int64)

    mlp = EdgeMLP(n_features=5, hidden1=24, hidden2=12, max_epochs=30, patience=8, random_seed=42)
    assert mlp.n_parameters == 457
    mlp.fit(X_tr, y_tr, X_va, y_va)
    probs = mlp.predict_proba(X_va)
    assert probs.shape == (60, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert mlp.best_epoch_ >= 1

    out_dir = tmp_path if tmp_path is not None else PROJECT_ROOT / "models" / "_tmp_test"
    p = out_dir / "edge_mlp_test.json"
    mlp.save_json(p)
    loaded = EdgeMLP.from_json(p)
    assert np.allclose(mlp.predict_proba(X_va), loaded.predict_proba(X_va), atol=1e-12)
    p.unlink(missing_ok=True)
    if tmp_path is None and out_dir.exists() and not any(out_dir.iterdir()):
        out_dir.rmdir()
