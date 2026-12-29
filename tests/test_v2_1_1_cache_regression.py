"""V2.1.1 regression tests for cache isolation, full data fingerprinting, and artifact integrity."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    EXPERIMENT_CONFIG,
    LAS_DIR,
    LIMESTONE_CODE,
    SAND_SHALE_CODE,
    SANDSTONE_CODE,
    SHALE_CODE,
    SUPERVISED_FEATURES_V2_PATH,
)
from src.data_loader import find_well_las_path, load_lithostratigraphy, load_scoring_matrix
from src.modeling import (
    build_feature_table,
    build_supervised_feature_table_from_las,
    compute_data_fingerprint,
    run_full_phase3_pipeline,
    verify_experiment_artifacts,
)


def _stage_three_real_las(tmp_path: Path) -> Path:
    las_tmp = tmp_path / "las"
    las_tmp.mkdir(parents=True, exist_ok=True)
    for wid in ("15/9-14", "15/9-15", "15/9-23"):
        src = find_well_las_path(wid, LAS_DIR)
        shutil.copy2(src, las_tmp / src.name)
    return las_tmp


def _make_tiny_multiwell_df() -> pd.DataFrame:
    rng = np.random.default_rng(17)
    rows = []
    groups = ["ROGALAND GP.", "SHETLAND GP.", "VIKING GP."]
    for wi in range(6):
        wid = f"15/9-M{wi:02d}"
        for ri in range(32):
            cls_idx = (ri + wi) % 4
            lith = [SANDSTONE_CODE, SHALE_CODE, SAND_SHALE_CODE, LIMESTONE_CODE][cls_idx]
            rows.append(
                {
                    "WELL": wid,
                    "DEPTH_MD": 2400.0 + ri * 0.152,
                    "Z_LOC": -2380.0 - ri * 0.152,
                    "GR": float(25.0 + cls_idx * 30.0 + rng.normal(0, 1.5)),
                    "RDEP": float(1.5 + cls_idx * 2.5),
                    "RMED": float(1.3 + cls_idx * 2.0),
                    "RHOB": float(2.22 + cls_idx * 0.14),
                    "NPHI": float(0.28 - cls_idx * 0.04),
                    "DTC": float(95.0 - cls_idx * 9.0),
                    "PEF": float(2.0 + cls_idx * 0.8),
                    "CALI": 8.5,
                    "BS": 8.5,
                    "GROUP": groups[ri % 3],
                    "LITHOLOGY_CODE": lith,
                    "CONFIDENCE": 1.0,
                }
            )
    df = pd.DataFrame(rows)
    df["LITHOLOGY_CODE"] = pd.Series(df["LITHOLOGY_CODE"], dtype="Int64")
    return df


def _fast_cfg() -> dict[str, object]:
    return {
        **EXPERIMENT_CONFIG,
        "version": "v2.1.1-test",
        "n_splits": 3,
        "random_state": 42,
        "xgb_controlled_params": {
            "n_estimators": 6,
            "max_depth": 3,
            "learning_rate": 0.2,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "max_bin": 64,
        },
        "rf_baseline_params": {
            "n_estimators": 6,
            "max_depth": 6,
            "min_samples_leaf": 2,
            "max_samples": 0.8,
        },
        "lr_baseline_params": {
            "max_iter": 100,
            "max_train_samples": 1000,
        },
    }


def test_subset_cache_never_reused_for_full_request_and_cannot_overwrite_official(tmp_path) -> None:
    """1. Subset cache must NEVER be reused when well_ids=None, nor overwrite official full cache."""
    las_tmp = _stage_three_real_las(tmp_path)
    gt = load_lithostratigraphy("group")
    tmp_cache = tmp_path / "features_cache.parquet"

    # Subset of 2 wells
    df_sub, _, _, meta_sub = build_supervised_feature_table_from_las(
        las_dir=las_tmp,
        group_tops_df=gt,
        well_ids=["15/9-14", "15/9-15"],
        save_path=tmp_cache,
    )
    assert sorted(df_sub["WELL_STR"].unique()) == ["15/9-14", "15/9-15"]
    assert meta_sub["is_full_dataset"] is False
    assert tmp_cache.with_suffix(".manifest.json").exists()

    # Full request (well_ids=None) pointing at the SAME temp cache must REBUILD all 3 wells!
    df_full, _, _, meta_full = build_supervised_feature_table_from_las(
        las_dir=las_tmp,
        group_tops_df=gt,
        well_ids=None,
        save_path=tmp_cache,
    )
    assert meta_full["loaded_from_cache"] is False
    assert meta_full["is_full_dataset"] is True
    assert sorted(df_full["WELL_STR"].unique()) == ["15/9-14", "15/9-15", "15/9-23"]
    assert len(df_full) > len(df_sub)

    # Calling again with identical full request SHOULD hit cache
    df_hit, _, _, meta_hit = build_supervised_feature_table_from_las(
        las_dir=las_tmp,
        group_tops_df=gt,
        well_ids=None,
        save_path=tmp_cache,
    )
    assert meta_hit["loaded_from_cache"] is True
    assert len(df_hit) == len(df_full)

    # Subset run targeting the official full supervised cache path MUST fail loudly
    with pytest.raises(ValueError, match="NOT allowed to write"):
        build_supervised_feature_table_from_las(
            las_dir=las_tmp,
            group_tops_df=gt,
            well_ids=["15/9-14"],
            save_path=SUPERVISED_FEATURES_V2_PATH,
        )


def test_same_count_different_well_names_cache_not_reused(tmp_path) -> None:
    """2. Cache with identical well count (2) but different well names MUST trigger rebuild."""
    las_tmp = _stage_three_real_las(tmp_path)
    gt = load_lithostratigraphy("group")
    tmp_cache = tmp_path / "pair_cache.parquet"

    df_ab, _, _, _ = build_supervised_feature_table_from_las(
        las_dir=las_tmp,
        group_tops_df=gt,
        well_ids=["15/9-14", "15/9-15"],
        save_path=tmp_cache,
    )
    assert sorted(df_ab["WELL_STR"].unique()) == ["15/9-14", "15/9-15"]

    df_ac, _, _, meta_ac = build_supervised_feature_table_from_las(
        las_dir=las_tmp,
        group_tops_df=gt,
        well_ids=["15/9-14", "15/9-23"],
        save_path=tmp_cache,
    )
    assert meta_ac["loaded_from_cache"] is False
    assert sorted(df_ac["WELL_STR"].unique()) == ["15/9-14", "15/9-23"]


def test_rhob_change_changes_data_fingerprint_and_penalty_matrix() -> None:
    """3. Changing RHOB (keeping SAMPLE_ID/LITHOLOGY_CODE/GR constant) MUST change fingerprint."""
    raw = _make_tiny_multiwell_df()
    feat, _, _, _ = build_feature_table(raw, filter_labeled=True)
    penalty = load_scoring_matrix()

    fp_base = compute_data_fingerprint(feat, penalty_matrix_df=penalty)

    feat_rhob = feat.copy()
    feat_rhob["RHOB"] = np.float32(2.0)
    fp_rhob = compute_data_fingerprint(feat_rhob, penalty_matrix_df=penalty)
    assert fp_rhob != fp_base

    # Penalty matrix modification must also change fingerprint
    penalty_mod = penalty.copy()
    penalty_mod.iloc[0, 2] = float(penalty_mod.iloc[0, 2]) + 1.0
    fp_pen = compute_data_fingerprint(feat, penalty_matrix_df=penalty_mod)
    assert fp_pen != fp_base


def test_group_change_invalidates_experiment_cache(tmp_path) -> None:
    """4. Changing GROUP labels MUST change signature and invalidate experiment cache."""
    penalty = load_scoring_matrix()
    df_a = _make_tiny_multiwell_df()
    cfg = _fast_cfg()
    paths = dict(
        cache_path=tmp_path / "p3.pkl",
        oof_path=tmp_path / "oof.parquet",
        splits_manifest_path=tmp_path / "splits.csv",
        per_well_path=tmp_path / "pw.csv",
        per_lith_path=tmp_path / "pl.csv",
        per_group_path=tmp_path / "pg.csv",
        models_dir=tmp_path / "models",
    )

    res_a = run_full_phase3_pipeline(
        all_df=df_a,
        penalty_matrix_df=penalty,
        showcase_well="15/9-M00",
        use_cache=True,
        experiment_config=cfg,
        save_models=True,
        run_leakage_audit_flag=False,
        **paths,
    )

    df_b = df_a.copy()
    df_b.loc[df_b["WELL"] == "15/9-M01", "GROUP"] = "CHANGED GP."
    res_b = run_full_phase3_pipeline(
        all_df=df_b,
        penalty_matrix_df=penalty,
        showcase_well="15/9-M00",
        use_cache=True,
        experiment_config=cfg,
        save_models=True,
        run_leakage_audit_flag=False,
        **paths,
    )
    assert res_b["pipeline_signature"] != res_a["pipeline_signature"]
    assert res_b["data_fingerprint"] != res_a["data_fingerprint"]


def test_rolling_window_and_gap_threshold_change_invalidates_feature_cache(tmp_path) -> None:
    """5. Changing gap_threshold_m or rolling_short_window MUST invalidate feature cache."""
    las_tmp = _stage_three_real_las(tmp_path)
    gt = load_lithostratigraphy("group")
    tmp_cache = tmp_path / "win_cache.parquet"

    df_base, _, _, meta_base = build_supervised_feature_table_from_las(
        las_dir=las_tmp,
        group_tops_df=gt,
        well_ids=["15/9-14", "15/9-15"],
        gap_threshold_m=0.50,
        rolling_short_window=11,
        save_path=tmp_cache,
    )
    assert meta_base["loaded_from_cache"] is False

    # Change gap threshold -> rebuild
    _, _, _, meta_gap = build_supervised_feature_table_from_las(
        las_dir=las_tmp,
        group_tops_df=gt,
        well_ids=["15/9-14", "15/9-15"],
        gap_threshold_m=1.00,
        rolling_short_window=11,
        save_path=tmp_cache,
    )
    assert meta_gap["loaded_from_cache"] is False

    # Change rolling_short_window -> rebuild and verify values actually change
    df_win5, _, _, meta_win5 = build_supervised_feature_table_from_las(
        las_dir=las_tmp,
        group_tops_df=gt,
        well_ids=["15/9-14", "15/9-15"],
        gap_threshold_m=1.00,
        rolling_short_window=5,
        save_path=tmp_cache,
    )
    assert meta_win5["loaded_from_cache"] is False
    a = df_base.sort_values("SAMPLE_ID")["GR_roll11_mean"].to_numpy(dtype=float)
    b = df_win5.sort_values("SAMPLE_ID")["GR_roll11_mean"].to_numpy(dtype=float)
    assert not np.allclose(a, b, atol=1e-5, equal_nan=True)


def test_incomplete_artifacts_detected_and_csv_recovered_from_oof(tmp_path) -> None:
    """6. Missing CSV recovers from OOF without retraining; missing model is flagged incomplete."""
    penalty = load_scoring_matrix()
    df = _make_tiny_multiwell_df()
    cfg = _fast_cfg()
    paths = dict(
        cache_path=tmp_path / "p3.pkl",
        oof_path=tmp_path / "oof.parquet",
        splits_manifest_path=tmp_path / "splits.csv",
        per_well_path=tmp_path / "pw.csv",
        per_lith_path=tmp_path / "pl.csv",
        per_group_path=tmp_path / "pg.csv",
        models_dir=tmp_path / "models",
    )

    res1 = run_full_phase3_pipeline(
        all_df=df,
        penalty_matrix_df=penalty,
        showcase_well="15/9-M00",
        use_cache=True,
        experiment_config=cfg,
        save_models=True,
        run_leakage_audit_flag=False,
        **paths,
    )
    assert res1["artifact_completeness"]["complete"] is True
    orig_pw = paths["per_well_path"].read_text(encoding="utf-8-sig")

    # Case A: Delete per_well CSV -> detect recoverable & regenerate from OOF without retraining
    paths["per_well_path"].unlink()
    comp_a = verify_experiment_artifacts(
        save_models=True, n_splits=3, **paths
    )
    assert comp_a["complete"] is False
    assert comp_a["recoverable_csvs"] == [str(paths["per_well_path"])]
    assert comp_a["missing_models"] == []

    res_rec = run_full_phase3_pipeline(
        all_df=df,
        penalty_matrix_df=penalty,
        showcase_well="15/9-M00",
        use_cache=True,
        experiment_config=cfg,
        save_models=True,
        run_leakage_audit_flag=False,
        **paths,
    )
    assert paths["per_well_path"].exists()
    assert paths["per_well_path"].read_text(encoding="utf-8-sig") == orig_pw
    assert res_rec["runtime_sec"] == res1["runtime_sec"]  # recovered, NOT retrained
    assert res_rec["artifact_completeness"]["complete"] is True

    # Case B: Delete a saved fold model -> MUST be flagged incomplete (never claimed complete!)
    model_file = paths["models_dir"] / "xgb_geo_fold0.json"
    model_file.unlink()
    comp_b = verify_experiment_artifacts(save_models=True, n_splits=3, **paths)
    assert comp_b["complete"] is False
    assert "xgb_geo_fold0.json" in comp_b["missing_models"]

    res_inc = run_full_phase3_pipeline(
        all_df=df,
        penalty_matrix_df=penalty,
        showcase_well="15/9-M00",
        use_cache=True,
        experiment_config=cfg,
        save_models=True,
        run_leakage_audit_flag=False,
        require_complete_artifacts=False,
        **paths,
    )
    assert res_inc["artifact_completeness"]["complete"] is False
    assert "xgb_geo_fold0.json" in res_inc["artifact_completeness"]["missing_models"]
