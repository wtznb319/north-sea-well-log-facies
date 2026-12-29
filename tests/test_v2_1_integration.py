"""V2.1 pre-training end-to-end integration tests (real 15/9-14 + small synthetic multi-well)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    EXPERIMENT_CONFIG,
    SAND_SHALE_CODE,
    SANDSTONE_CODE,
    SHALE_CODE,
    SHOWCASE_DEPTH_RANGE,
    SHOWCASE_WELL,
    LIMESTONE_CODE,
    resolve_project_artifacts,
)
from src.data_loader import load_lithostratigraphy, load_scoring_matrix, load_single_well
from src.evaluation import evaluate_binary_lithology_audit
from src.modeling import (
    build_feature_table,
    build_single_well_full_features,
    load_fold_xgb_bundle,
    predict_with_fold_bundle,
    run_full_phase3_pipeline,
    validate_oof_predictions,
)
from src.petrophysics import evaluate_well_petrophysics


def test_15_9_14_full_well_petrophysics_consistency_across_entry_points() -> None:
    """1. Real 15/9-14 full-well petrophysics must match identically across entry points."""
    gt = load_lithostratigraphy("group")
    raw_w = load_single_well(SHOWCASE_WELL, group_tops_df=gt)
    assert len(raw_w) == 22875
    assert int(raw_w["LITHOLOGY_CODE"].notna().sum()) == 20336
    assert raw_w["SAMPLE_ID"].nunique() == len(raw_w)

    # Entry point A: direct full-well evaluate_well_petrophysics
    direct_ev = evaluate_well_petrophysics(raw_w, use_label_shale_baseline=False)
    assert math.isclose(direct_ev.attrs["gr_clean"], 14.630042, abs_tol=1e-4)
    assert math.isclose(direct_ev.attrs["gr_shale"], 87.219177, abs_tol=1e-4)

    # Entry point B: full-well feature builder -> filter labeled -> join back by SAMPLE_ID
    full_feat, stats = build_single_well_full_features(raw_w)
    assert stats["n_raw_rows"] == 22875
    assert stats["n_labeled_rows"] == 20336
    assert math.isclose(full_feat.attrs["gr_clean"], 14.630042, abs_tol=1e-4)
    assert math.isclose(full_feat.attrs["gr_shale"], 87.219177, abs_tol=1e-4)

    sup_feat = full_feat[full_feat["LITHOLOGY_CODE"].notna()].copy()
    a_eval = direct_ev[
        direct_ev["DEPTH_MD"].between(*SHOWCASE_DEPTH_RANGE) & direct_ev["LITHOLOGY_CODE"].notna()
    ].sort_values("SAMPLE_ID").reset_index(drop=True)
    b_eval = sup_feat[
        sup_feat["DEPTH_MD"].between(*SHOWCASE_DEPTH_RANGE)
    ].sort_values("SAMPLE_ID").reset_index(drop=True)

    assert len(a_eval) == 8046
    assert len(b_eval) == 8046
    pd.testing.assert_series_equal(a_eval["SAMPLE_ID"], b_eval["SAMPLE_ID"])
    np.testing.assert_allclose(a_eval["VSH"].to_numpy(dtype=float), b_eval["VSH"].to_numpy(dtype=float), rtol=1e-6, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(a_eval["PHI_E"].to_numpy(dtype=float), b_eval["PHI_E"].to_numpy(dtype=float), rtol=1e-6, atol=1e-6, equal_nan=True)
    pd.testing.assert_series_equal(
        a_eval["CANDIDATE_RES_CUTOFF"].astype(bool),
        b_eval["CANDIDATE_RES_CUTOFF"].astype(bool),
    )

    audit_a = evaluate_binary_lithology_audit(
        a_eval, pred_mask=a_eval["CANDIDATE_RES_CUTOFF"], target_code=SANDSTONE_CODE
    )
    audit_b = evaluate_binary_lithology_audit(
        b_eval, pred_mask=b_eval["CANDIDATE_RES_CUTOFF"], target_code=SANDSTONE_CODE
    )
    assert audit_a["n_pred_pos"] == 5117
    assert audit_a["tp"] == 1732
    assert audit_a == audit_b


def test_removing_labels_keeps_petrophysics_and_neighborhood_features_identical() -> None:
    """2. Setting labels to NaN (without dropping log curves) must not alter features or petrophysics."""
    gt = load_lithostratigraphy("group")
    raw_w = load_single_well(SHOWCASE_WELL, group_tops_df=gt)
    masked_w = raw_w.copy()
    # Mask a contiguous slice of labels around 2800-2900 m WITHOUT removing log rows
    drop_mask = masked_w["DEPTH_MD"].between(2800.0, 2900.0) & masked_w["LITHOLOGY_CODE"].notna()
    assert drop_mask.sum() > 100
    masked_w.loc[drop_mask, "LITHOLOGY_CODE"] = pd.NA

    feat_orig, _ = build_single_well_full_features(raw_w)
    feat_mask, _ = build_single_well_full_features(masked_w)

    keep_ids = feat_mask.loc[feat_mask["LITHOLOGY_CODE"].notna(), "SAMPLE_ID"]
    f1 = feat_orig[feat_orig["SAMPLE_ID"].isin(keep_ids)].sort_values("SAMPLE_ID").reset_index(drop=True)
    f2 = feat_mask[feat_mask["SAMPLE_ID"].isin(keep_ids)].sort_values("SAMPLE_ID").reset_index(drop=True)

    check_cols = [
        "VSH", "PHI_E", "CANDIDATE_RES_CUTOFF",
        "GR_NORM_WELL", "RHOB_DEV_WELL",
        "GR_roll11_mean", "GR_roll11_std", "GR_roll51_mean", "GR_TREND_51",
    ]
    for col in check_cols:
        if f1[col].dtype == bool:
            pd.testing.assert_series_equal(f1[col], f2[col])
        else:
            np.testing.assert_allclose(
                f1[col].to_numpy(dtype=float),
                f2[col].to_numpy(dtype=float),
                rtol=1e-6,
                atol=1e-6,
                equal_nan=True,
            )


def test_two_consecutive_unlabeled_valid_log_samples_participate_in_rolling_window() -> None:
    """3. Two consecutive unlabeled rows with valid logs MUST participate in rolling windows."""
    n = 7
    gr_vals = [10.0, 10.0, 100.0, 100.0, 10.0, 10.0, 10.0]
    lith_vals = [SANDSTONE_CODE, SANDSTONE_CODE, pd.NA, pd.NA, SANDSTONE_CODE, SANDSTONE_CODE, SANDSTONE_CODE]
    df = pd.DataFrame(
        {
            "WELL": ["W_SYN"] * n,
            "DEPTH_MD": [1000.0 + i * 0.15 for i in range(n)],
            "Z_LOC": [-1000.0 - i * 0.15 for i in range(n)],
            "GR": gr_vals,
            "RDEP": [5.0] * n,
            "RMED": [5.0] * n,
            "RHOB": [2.35] * n,
            "NPHI": [0.20] * n,
            "DTC": [80.0] * n,
            "PEF": [2.5] * n,
            "CALI": [8.5] * n,
            "BS": [8.5] * n,
            "GROUP": ["G1"] * n,
            "LITHOLOGY_CODE": pd.Series(lith_vals, dtype="Int64"),
            "CONFIDENCE": [1.0] * n,
        }
    )
    feat_full, stats = build_single_well_full_features(df, gap_threshold_m=0.50)
    assert stats["n_unlabeled_with_valid_logs"] == 2
    assert stats["n_true_depth_gaps"] == 0

    # For window=11 center=True (half-width=5):
    #   idx 0 -> rows [0..5] (includes both unlabeled GR=100 rows): mean=240/6=40.0
    #   idx 1,4,5 -> rows [0..6] (includes both unlabeled GR=100 rows): mean=250/7=35.714286
    #   idx 6 -> rows [1..6] (includes both unlabeled GR=100 rows): mean=240/6=40.0
    sup = feat_full[feat_full["LITHOLOGY_CODE"].notna()]
    assert len(sup) == 5
    expected_means = [
        float(np.mean(gr_vals[0:6])),
        float(np.mean(gr_vals[0:7])),
        float(np.mean(gr_vals[0:7])),
        float(np.mean(gr_vals[0:7])),
        float(np.mean(gr_vals[1:7])),
    ]
    expected_stds = [
        float(np.std(gr_vals[0:6], ddof=1)),
        float(np.std(gr_vals[0:7], ddof=1)),
        float(np.std(gr_vals[0:7], ddof=1)),
        float(np.std(gr_vals[0:7], ddof=1)),
        float(np.std(gr_vals[1:7], ddof=1)),
    ]
    np.testing.assert_allclose(sup["GR_roll11_mean"], expected_means, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(sup["GR_roll11_std"], expected_stds, rtol=1e-5, atol=1e-5)


def test_oof_parquet_save_reload_metric_consistency(tmp_path) -> None:
    """4. OOF parquet save/reload preserves exact metrics and catches tampered/unassigned rows."""
    import pytest

    from src.modeling import evaluate_predictions

    penalty_np = np.ones((12, 12), dtype=float) - np.eye(12, dtype=float)
    oof_df = pd.DataFrame(
        {
            "SAMPLE_ID": ["W1::000000", "W1::000001", "W2::000000", "W2::000001"],
            "WELL": ["W1", "W1", "W2", "W2"],
            "DEPTH_MD": np.array([2500.0, 2500.152, 2600.0, 2600.152], dtype=np.float32),
            "GROUP": ["G1", "G1", "G2", "G2"],
            "FOLD": np.array([0, 0, 1, 1], dtype=np.int32),
            "TRUE_CODE": np.array([SANDSTONE_CODE, SHALE_CODE, LIMESTONE_CODE, SANDSTONE_CODE], dtype=np.int32),
            "PRED_LR": np.array([SHALE_CODE, SHALE_CODE, SHALE_CODE, SANDSTONE_CODE], dtype=np.int32),
            "PRED_RF": np.array([SANDSTONE_CODE, SHALE_CODE, SHALE_CODE, SANDSTONE_CODE], dtype=np.int32),
            "PRED_XGB_RAW": np.array([SANDSTONE_CODE, SHALE_CODE, LIMESTONE_CODE, SHALE_CODE], dtype=np.int32),
            "PRED_XGB_GEO": np.array([SANDSTONE_CODE, SHALE_CODE, LIMESTONE_CODE, SANDSTONE_CODE], dtype=np.int32),
            "PENALTY_RAW": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            "PENALTY_GEO": np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        }
    )
    bench_df = pd.DataFrame(
        [
            {"model": "Logistic Regression\n(Raw Logs)", **evaluate_predictions(oof_df["TRUE_CODE"], oof_df["PRED_LR"], penalty_np)},
            {"model": "Random Forest\n(Raw Logs)", **evaluate_predictions(oof_df["TRUE_CODE"], oof_df["PRED_RF"], penalty_np)},
            {"model": "XGBoost\n(Raw Point Logs)", **evaluate_predictions(oof_df["TRUE_CODE"], oof_df["PRED_XGB_RAW"], penalty_np)},
            {"model": "XGBoost\n(+Geo Context)", **evaluate_predictions(oof_df["TRUE_CODE"], oof_df["PRED_XGB_GEO"], penalty_np)},
        ]
    )
    oof_p = tmp_path / "oof_check.parquet"
    oof_df.to_parquet(oof_p, index=False)
    reloaded = pd.read_parquet(oof_p)
    validate_oof_predictions(reloaded, oof_df["SAMPLE_ID"], penalty_np, bench_df)

    # Duplicate SAMPLE_ID must fail
    bad_dup = reloaded.copy()
    bad_dup.loc[1, "SAMPLE_ID"] = bad_dup.loc[0, "SAMPLE_ID"]
    with pytest.raises(ValueError, match="globally unique"):
        validate_oof_predictions(bad_dup, oof_df["SAMPLE_ID"], penalty_np, bench_df)

    # Unassigned prediction (NaN) must fail
    bad_nan = reloaded.copy()
    bad_nan.loc[0, "PRED_XGB_GEO"] = np.nan
    with pytest.raises(ValueError, match="unassigned"):
        validate_oof_predictions(bad_nan, oof_df["SAMPLE_ID"], penalty_np, bench_df)


def _make_small_multiwell_with_unlabeled() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    groups = ["ROGALAND GP.", "SHETLAND GP.", "VIKING GP."]
    for wi in range(6):
        wid = f"15/9-S{wi:02d}"
        for ri in range(40):
            # Include 4 unlabeled valid-log rows per well
            is_unlabeled = ri in (10, 11, 25, 26)
            cls_idx = (ri + wi) % 4
            lith = pd.NA if is_unlabeled else [SANDSTONE_CODE, SHALE_CODE, SAND_SHALE_CODE, LIMESTONE_CODE][cls_idx]
            rows.append(
                {
                    "WELL": wid,
                    "DEPTH_MD": 2400.0 + ri * 0.152,
                    "Z_LOC": -2380.0 - ri * 0.152,
                    "GR": float(25.0 + cls_idx * 30.0 + rng.normal(0, 2.0)),
                    "RDEP": float(1.5 + cls_idx * 3.0),
                    "RMED": float(1.2 + cls_idx * 2.5),
                    "RHOB": float(2.20 + cls_idx * 0.15),
                    "NPHI": float(0.28 - cls_idx * 0.04),
                    "DTC": float(95.0 - cls_idx * 10.0),
                    "PEF": float(2.0 + cls_idx * 0.9),
                    "CALI": 8.5,
                    "BS": 8.5,
                    "GROUP": groups[ri % 3],
                    "LITHOLOGY_CODE": lith,
                    "CONFIDENCE": np.nan if is_unlabeled else 1.0,
                }
            )
    df = pd.DataFrame(rows)
    df["LITHOLOGY_CODE"] = pd.Series(df["LITHOLOGY_CODE"], dtype="Int64")
    return df


def test_small_multiwell_e2e_oof_models_and_cache_signature(tmp_path) -> None:
    """5. Small multi-well E2E test: OOF parquet, model reload consistency, SAMPLE_ID link & cache invalidation."""
    penalty_df = load_scoring_matrix()
    raw_multi = _make_small_multiwell_with_unlabeled()
    showcase_w = "15/9-S00"

    fast_cfg = {
        **EXPERIMENT_CONFIG,
        "version": "v2.1-test",
        "n_splits": 3,
        "random_state": 99,
        "xgb_controlled_params": {
            "n_estimators": 8,
            "max_depth": 3,
            "learning_rate": 0.2,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "max_bin": 64,
        },
        "rf_baseline_params": {
            "n_estimators": 8,
            "max_depth": 6,
            "min_samples_leaf": 2,
            "max_samples": 0.8,
        },
        "lr_baseline_params": {
            "max_iter": 100,
            "max_train_samples": 1000,
        },
    }

    cache_p = tmp_path / "phase3_v2.pkl"
    oof_p = tmp_path / "oof_predictions_v2.parquet"
    pw_p = tmp_path / "per_well_metrics_v2.csv"
    pl_p = tmp_path / "per_lithology_metrics_v2.csv"
    pg_p = tmp_path / "per_group_metrics_v2.csv"
    splits_p = tmp_path / "cv_well_splits_v2.csv"
    models_d = tmp_path / "models_v2"

    res1 = run_full_phase3_pipeline(
        all_df=raw_multi,
        penalty_matrix_df=penalty_df,
        showcase_well=showcase_w,
        use_cache=True,
        splits_manifest_path=splits_p,
        experiment_config=fast_cfg,
        cache_path=cache_p,
        oof_path=oof_p,
        per_well_path=pw_p,
        per_lith_path=pl_p,
        per_group_path=pg_p,
        save_models=True,
        models_dir=models_d,
        run_leakage_audit_flag=False,
    )

    # All persistence files must exist
    for p in (cache_p, oof_p, pw_p, pl_p, pg_p, splits_p):
        assert p.exists(), f"Missing expected artifact: {p}"
    assert len(res1["saved_model_manifests"]) == 6  # 3 folds x (xgb_raw, xgb_geo)

    # Reload OOF parquet and verify all 5 invariants match benchmark_df exactly
    oof_reloaded = pd.read_parquet(oof_p)
    assert len(oof_reloaded) == 6 * 36  # 4 unlabeled rows dropped AFTER full-well features
    validate_oof_predictions(
        oof_reloaded,
        expected_sample_ids=oof_reloaded["SAMPLE_ID"],
        penalty_matrix_np=penalty_df.to_numpy(dtype=float),
        benchmark_df=res1["benchmark_df"],
    )
    assert len(pd.read_csv(pw_p)) == 6
    assert len(pd.read_csv(pl_p)) == 12
    assert len(pd.read_csv(pg_p)) == 3
    assert res1["shap_scope_meta"]["is_full_5fold_natural_distribution"] is False

    # Verify showcase blind DataFrame petrophysics match full-well evaluate_well_petrophysics via SAMPLE_ID
    feat_full_check, _, _, _ = build_feature_table(raw_multi, filter_labeled=True)
    w_ref = feat_full_check[feat_full_check["WELL_STR"] == showcase_w].sort_values("SAMPLE_ID").reset_index(drop=True)
    w_out = res1["blind_15_9_14_df"].sort_values("SAMPLE_ID").reset_index(drop=True)
    pd.testing.assert_series_equal(w_ref["SAMPLE_ID"], w_out["SAMPLE_ID"])
    np.testing.assert_allclose(w_ref["VSH"].to_numpy(dtype=float), w_out["VSH"].to_numpy(dtype=float), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(w_ref["PHI_E"].to_numpy(dtype=float), w_out["PHI_E"].to_numpy(dtype=float), rtol=1e-6, atol=1e-6)

    # Verify saved XGBoost Raw & Geo bundles reload and match OOF predictions 100%
    for fold_idx in range(3):
        val_sids = set(oof_reloaded.loc[oof_reloaded["FOLD"] == fold_idx, "SAMPLE_ID"])
        val_feat = feat_full_check[feat_full_check["SAMPLE_ID"].isin(val_sids)].sort_values("SAMPLE_ID")
        val_oof = oof_reloaded[oof_reloaded["SAMPLE_ID"].isin(val_sids)].sort_values("SAMPLE_ID")

        raw_bundle = load_fold_xgb_bundle(models_d / f"xgb_raw_fold{fold_idx}_meta.json")
        geo_bundle = load_fold_xgb_bundle(models_d / f"xgb_geo_fold{fold_idx}_meta.json")
        pred_raw_re = predict_with_fold_bundle(raw_bundle, val_feat)
        pred_geo_re = predict_with_fold_bundle(geo_bundle, val_feat)
        np.testing.assert_array_equal(pred_raw_re, val_oof["PRED_XGB_RAW"].to_numpy(dtype=np.int32))
        np.testing.assert_array_equal(pred_geo_re, val_oof["PRED_XGB_GEO"].to_numpy(dtype=np.int32))

    # Cache hit on identical config
    res_hit = run_full_phase3_pipeline(
        all_df=raw_multi,
        penalty_matrix_df=penalty_df,
        showcase_well=showcase_w,
        use_cache=True,
        splits_manifest_path=splits_p,
        experiment_config=fast_cfg,
        cache_path=cache_p,
        oof_path=oof_p,
        per_well_path=pw_p,
        per_lith_path=pl_p,
        per_group_path=pg_p,
        save_models=False,
        models_dir=None,
        run_leakage_audit_flag=False,
    )
    assert res_hit["pipeline_signature"] == res1["pipeline_signature"]

    # Cache invalidation when hyperparameter changes
    changed_cfg = {
        **fast_cfg,
        "xgb_controlled_params": {**fast_cfg["xgb_controlled_params"], "n_estimators": 10},
    }
    res_new = run_full_phase3_pipeline(
        all_df=raw_multi,
        penalty_matrix_df=penalty_df,
        showcase_well=showcase_w,
        use_cache=True,
        splits_manifest_path=splits_p,
        experiment_config=changed_cfg,
        cache_path=cache_p,
        oof_path=oof_p,
        per_well_path=pw_p,
        per_lith_path=pl_p,
        per_group_path=pg_p,
        save_models=False,
        models_dir=None,
        run_leakage_audit_flag=False,
    )
    assert res_new["pipeline_signature"] != res1["pipeline_signature"]


def test_v1_v2_artifact_version_auto_selection(tmp_path) -> None:
    """6. Unified artifact version resolver must accurately detect none/v1_only/v2_partial/v2_complete."""
    # none
    s_none = resolve_project_artifacts(tmp_path, preferred_version="auto")
    assert s_none["overall_status"] == "none"

    # v1_only
    (tmp_path / "phase3_results.pkl").write_bytes(b"v1")
    (tmp_path / "block_15_9_reservoir_summary.csv").write_text("WELL,GROUP\n", encoding="utf-8")
    s_v1 = resolve_project_artifacts(tmp_path, preferred_version="auto")
    assert s_v1["overall_status"] == "v1_only"
    assert s_v1["phase3_version"] == "v1.0"
    assert s_v1["block15_version"] == "v1.0"
    assert s_v1["is_mixed"] is False

    # v2_partial (mixed: V2 phase3 + V1 block15)
    (tmp_path / "phase3_results_v2.pkl").write_bytes(b"v2")
    s_part = resolve_project_artifacts(tmp_path, preferred_version="auto")
    assert s_part["overall_status"] == "v2_partial"
    assert s_part["is_mixed"] is True
    assert s_part["phase3_version"] == "v2"
    assert s_part["block15_version"] == "v1.0"

    # explicit v2 mode must NOT fall back to v1 block15
    s_only_v2 = resolve_project_artifacts(tmp_path, preferred_version="v2")
    assert s_only_v2["block15_path"] is None
    assert s_only_v2["block15_version"] == "none"

    # explicit v1 mode picks v1 only
    s_only_v1 = resolve_project_artifacts(tmp_path, preferred_version="v1")
    assert s_only_v1["overall_status"] == "v1_only"
    assert s_only_v1["phase3_version"] == "v1.0"

    # v2_complete
    (tmp_path / "oof_predictions_v2.parquet").write_bytes(b"oof")
    (tmp_path / "block_15_9_reservoir_summary_v2.csv").write_text("WELL,GROUP\n", encoding="utf-8")
    s_comp = resolve_project_artifacts(tmp_path, preferred_version="auto")
    assert s_comp["overall_status"] == "v2_complete"
    assert s_comp["is_mixed"] is False
    assert s_comp["phase3_version"] == "v2"
    assert s_comp["block15_version"] == "v2"
    assert s_comp["oof_version"] == "v2"
