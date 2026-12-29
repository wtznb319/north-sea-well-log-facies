"""Automated V2.0 scientific rigor tests for north-sea-well-log-facies."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CHALK_CODE,
    DOLOMITE_CODE,
    LIMESTONE_CODE,
    MARL_CODE,
    SAND_SHALE_CODE,
    SANDSTONE_CODE,
    SHALE_CODE,
    UNKNOWN_GROUP_CODE,
)
from src.data_loader import load_scoring_matrix
from src.evaluation import evaluate_binary_lithology_audit
from src.modeling import (
    FORBIDDEN_FEATURE_COLS,
    SCORING_CODE_ORDER,
    StratigraphicGroupEncoder,
    build_feature_table,
    evaluate_predictions,
    get_or_create_well_splits,
    validate_scoring_matrix_alignment,
)
from src.petrophysics import (
    compute_porosities,
    compute_sample_md_lengths,
    compute_vsh_gr,
    evaluate_well_petrophysics,
    summarize_group_reservoir,
)


def _make_synthetic_multiwell_df(n_wells: int = 10, rows_per_well: int = 30) -> pd.DataFrame:
    """Create a small synthetic multi-well dataset with realistic column schema."""
    rng = np.random.default_rng(123)
    records = []
    groups = ["ROGALAND GP.", "SHETLAND GP.", "VIKING GP."]
    for wi in range(n_wells):
        wid = f"15/9-T{wi:02d}"
        for ri in range(rows_per_well):
            lith = SANDSTONE_CODE if ri % 3 == 0 else (SHALE_CODE if ri % 3 == 1 else LIMESTONE_CODE)
            records.append(
                {
                    "WELL": wid,
                    "DEPTH_MD": 2000.0 + ri * 0.152,
                    "Z_LOC": -1980.0 - ri * 0.152,
                    "GR": float(40.0 + ri * 1.5 + rng.normal(0, 1.0)),
                    "RDEP": float(2.0 + (ri % 5)),
                    "RMED": float(1.8 + (ri % 4)),
                    "RHOB": float(2.25 + (ri % 6) * 0.05),
                    "NPHI": float(0.18 + (ri % 4) * 0.03),
                    "DTC": float(75.0 + ri * 0.5),
                    "PEF": float(2.5 + (ri % 3) * 0.8),
                    "CALI": 8.5,
                    "BS": 8.5,
                    "GROUP": groups[ri % len(groups)],
                    "LITHOLOGY_CODE": lith,
                    "CONFIDENCE": 1.0,
                }
            )
    return pd.DataFrame(records)


def test_train_val_wells_disjoint_and_manifest_roundtrip(tmp_path) -> None:
    """1. Train and validation wells must be strictly disjoint and reload identically."""
    df = _make_synthetic_multiwell_df(n_wells=10, rows_per_well=20)
    feat_df, _, _, _ = build_feature_table(df)
    manifest_path = tmp_path / "cv_splits.csv"

    folds_a, manifest_a = get_or_create_well_splits(
        feat_df, n_splits=5, manifest_path=manifest_path, force=True
    )
    assert manifest_path.exists()
    assert len(manifest_a) == 10
    assert set(manifest_a["well_id"]) == set(feat_df["WELL_STR"].unique())

    wells_arr = feat_df["WELL_STR"].to_numpy()
    for fold_i, (tr_idx, va_idx) in enumerate(folds_a):
        tr_wells = set(wells_arr[tr_idx])
        va_wells = set(wells_arr[va_idx])
        assert tr_wells.isdisjoint(va_wells), f"Fold {fold_i} overlaps: {tr_wells & va_wells}"
        assert len(va_wells) > 0

    folds_b, manifest_b = get_or_create_well_splits(
        feat_df, n_splits=5, manifest_path=manifest_path, force=False
    )
    pd.testing.assert_frame_equal(manifest_a, manifest_b)
    for (tr_a, va_a), (tr_b, va_b) in zip(folds_a, folds_b):
        np.testing.assert_array_equal(tr_a, tr_b)
        np.testing.assert_array_equal(va_a, va_b)


def test_each_valid_sample_has_single_oof_prediction(tmp_path) -> None:
    """2. Every valid sample must appear in out-of-fold validation predictions exactly once."""
    df = _make_synthetic_multiwell_df(n_wells=10, rows_per_well=18)
    feat_df, _, _, _ = build_feature_table(df)
    folds, _ = get_or_create_well_splits(
        feat_df, n_splits=5, manifest_path=tmp_path / "splits.csv", force=True
    )

    counts = np.zeros(len(feat_df), dtype=int)
    for _, va_idx in folds:
        counts[va_idx] += 1
    assert np.all(counts == 1)
    assert int(counts.sum()) == len(feat_df)


def test_rolling_windows_do_not_cross_wells_or_depth_gaps() -> None:
    """3. Rolling windows must NOT cross well boundaries OR depth gaps > gap_threshold_m."""
    rows = []
    # Well A segment 0: 5 samples with GR = 10
    for i in range(5):
        rows.append(
            {
                "WELL": "W_A",
                "DEPTH_MD": 1000.0 + i * 0.15,
                "Z_LOC": -1000.0,
                "GR": 10.0,
                "RDEP": 10.0,
                "RMED": 10.0,
                "RHOB": 2.3,
                "NPHI": 0.2,
                "DTC": 80.0,
                "PEF": 2.0,
                "CALI": 8.5,
                "BS": 8.5,
                "GROUP": "G1",
                "LITHOLOGY_CODE": SANDSTONE_CODE,
                "CONFIDENCE": 1.0,
            }
        )
    # Well A segment 1 after a 5.0 m gap: 5 samples with GR = 200
    for i in range(5):
        rows.append(
            {
                "WELL": "W_A",
                "DEPTH_MD": 1005.6 + i * 0.15,
                "Z_LOC": -1005.6,
                "GR": 200.0,
                "RDEP": 1.0,
                "RMED": 1.0,
                "RHOB": 2.6,
                "NPHI": 0.35,
                "DTC": 110.0,
                "PEF": 4.0,
                "CALI": 8.5,
                "BS": 8.5,
                "GROUP": "G1",
                "LITHOLOGY_CODE": SHALE_CODE,
                "CONFIDENCE": 1.0,
            }
        )
    # Well B continuous depths close to Well A end, but GR = 50
    for i in range(5):
        rows.append(
            {
                "WELL": "W_B",
                "DEPTH_MD": 1006.35 + i * 0.15,
                "Z_LOC": -1006.35,
                "GR": 50.0,
                "RDEP": 5.0,
                "RMED": 5.0,
                "RHOB": 2.4,
                "NPHI": 0.25,
                "DTC": 90.0,
                "PEF": 3.0,
                "CALI": 8.5,
                "BS": 8.5,
                "GROUP": "G1",
                "LITHOLOGY_CODE": SAND_SHALE_CODE,
                "CONFIDENCE": 1.0,
            }
        )

    df = pd.DataFrame(rows)
    feat_df, _, _, _ = build_feature_table(df, gap_threshold_m=0.50)

    seg_a0 = feat_df[(feat_df["WELL_STR"] == "W_A") & (feat_df["DEPTH_SEG_ID"] == 0)]
    seg_a1 = feat_df[(feat_df["WELL_STR"] == "W_A") & (feat_df["DEPTH_SEG_ID"] == 1)]
    seg_b0 = feat_df[feat_df["WELL_STR"] == "W_B"]

    assert len(seg_a0) == 5 and len(seg_a1) == 5 and len(seg_b0) == 5
    np.testing.assert_allclose(seg_a0["GR_roll11_mean"], 10.0, atol=1e-5)
    np.testing.assert_allclose(seg_a0["GR_roll51_mean"], 10.0, atol=1e-5)
    np.testing.assert_allclose(seg_a1["GR_roll11_mean"], 200.0, atol=1e-5)
    np.testing.assert_allclose(seg_a1["GR_roll51_mean"], 200.0, atol=1e-5)
    np.testing.assert_allclose(seg_b0["GR_roll11_mean"], 50.0, atol=1e-5)
    np.testing.assert_allclose(seg_b0["GR_roll51_mean"], 50.0, atol=1e-5)
    np.testing.assert_allclose(seg_a0["GR_roll11_std"], 0.0, atol=1e-5)
    np.testing.assert_allclose(seg_a1["GR_roll11_std"], 0.0, atol=1e-5)
    np.testing.assert_allclose(seg_b0["GR_roll11_std"], 0.0, atol=1e-5)
    # GROUP_CODE must stay at placeholder until fitted inside each training fold
    np.testing.assert_allclose(feat_df["GROUP_CODE"], UNKNOWN_GROUP_CODE, atol=1e-5)


def test_features_exclude_labels_and_petrophysics_is_label_free() -> None:
    """4. Feature lists exclude true labels AND default petrophysics never reads labels."""
    df = _make_synthetic_multiwell_df(n_wells=2, rows_per_well=40)
    feat_df, raw_cols, geo_cols, _ = build_feature_table(df)
    assert FORBIDDEN_FEATURE_COLS.isdisjoint(raw_cols)
    assert FORBIDDEN_FEATURE_COLS.isdisjoint(geo_cols)
    assert len(raw_cols) == 10
    assert len(geo_cols) == 28

    # Perturb or remove LITHOLOGY_CODE and verify default V2 petrophysics outputs stay identical
    w_orig = df[df["WELL"] == "15/9-T00"].copy()
    w_no_label = w_orig.drop(columns=["LITHOLOGY_CODE"])
    w_flipped_label = w_orig.copy()
    w_flipped_label["LITHOLOGY_CODE"] = SHALE_CODE

    ev_orig = evaluate_well_petrophysics(w_orig)
    ev_no_lbl = evaluate_well_petrophysics(w_no_label)
    ev_flip = evaluate_well_petrophysics(w_flipped_label)

    for col in ("VSH", "PHI_D", "PHI_S", "PHI_ND", "PHI_E", "CANDIDATE_RES_CUTOFF"):
        pd.testing.assert_series_equal(ev_orig[col], ev_no_lbl[col])
        pd.testing.assert_series_equal(ev_orig[col], ev_flip[col])
    assert ev_orig.attrs["phi_sh_source"] != "v1_label_shale_median"


def test_force_penalty_matrix_code_alignment() -> None:
    """5. Official FORCE penalty matrix Excel rows/cols must match SCORING_CODE_ORDER exactly."""
    matrix_df = load_scoring_matrix()
    validate_scoring_matrix_alignment(matrix_df)
    assert len(SCORING_CODE_ORDER) == 12
    assert matrix_df.shape == (12, 12)
    np.testing.assert_allclose(np.diag(matrix_df.to_numpy(dtype=float)), 0.0)


def test_shetland_fp_statistics_hand_calculated() -> None:
    """6. Hand-calculated synthetic audit verifying exact FP decomposition, FPR, and FDR."""
    # 12 labeled rows:
    #   Index 0..6 inside SHETLAND GP.:
    #     0: Sandstone (30000), pred=True  -> TP (NOT FP!)
    #     1: Limestone (70000), pred=True  -> SHETLAND FP (limestone, carbonate)
    #     2: Chalk     (70032), pred=True  -> SHETLAND FP (chalk, carbonate)
    #     3: Dolomite  (74000), pred=True  -> SHETLAND FP (dolomite, carbonate)
    #     4: Marl      (80000), pred=True  -> SHETLAND FP (marl, carbonate+marl)
    #     5: Shale     (65000), pred=True  -> SHETLAND FP (other non-target)
    #     6: Limestone (70000), pred=False -> TN
    #   Index 7..11 outside SHETLAND GP. (ROGALAND GP.):
    #     7: Sandstone (30000), pred=True  -> TP
    #     8: Sandstone (30000), pred=False -> FN
    #     9: Shale     (65000), pred=True  -> FP (non-SHETLAND)
    #    10: Shale     (65000), pred=False -> TN
    #    11: Limestone (70000), pred=False -> TN
    df = pd.DataFrame(
        {
            "DEPTH_MD": np.arange(12, dtype=float) + 2500.0,
            "GROUP": ["SHETLAND GP."] * 7 + ["ROGALAND GP."] * 5,
            "LITHOLOGY_CODE": [
                SANDSTONE_CODE, LIMESTONE_CODE, CHALK_CODE, DOLOMITE_CODE, MARL_CODE, SHALE_CODE, LIMESTONE_CODE,
                SANDSTONE_CODE, SANDSTONE_CODE, SHALE_CODE, SHALE_CODE, LIMESTONE_CODE,
            ],
        }
    )
    pred = pd.Series([True, True, True, True, True, True, False, True, False, True, False, False])

    res = evaluate_binary_lithology_audit(
        df=df, pred_mask=pred, target_code=SANDSTONE_CODE, target_group="SHETLAND GP."
    )
    assert res["n_eval"] == 12
    assert res["n_true_target"] == 3
    assert res["n_true_non_target"] == 9
    assert res["tp"] == 2
    assert res["fp"] == 6
    assert res["tn"] == 3
    assert res["fn"] == 1
    assert res["n_pred_pos"] == 8

    assert math.isclose(res["precision"], 2 / 8, rel_tol=1e-9)
    assert math.isclose(res["recall"], 2 / 3, rel_tol=1e-9)
    assert math.isclose(res["f1"], 2 * (2 / 8) * (2 / 3) / ((2 / 8) + (2 / 3)), rel_tol=1e-9)
    assert math.isclose(res["fpr"], 6 / 9, rel_tol=1e-9)
    assert math.isclose(res["fdr"], 6 / 8, rel_tol=1e-9)

    assert res["group_n_eval"] == 7
    assert res["group_true_target"] == 1
    assert res["group_true_non_target"] == 6
    assert res["group_pred_pos_total"] == 6
    assert res["group_true_target_tp"] == 1
    assert res["group_non_target_fp"] == 5  # NOT 6! True Sandstone inside SHETLAND is excluded
    assert res["group_limestone_fp"] == 1
    assert res["group_chalk_fp"] == 1
    assert res["group_dolomite_fp"] == 1
    assert res["group_marl_fp"] == 1
    assert res["group_carbonate_fp"] == 3  # 70000 + 70032 + 74000
    assert res["group_carbonate_incl_marl_fp"] == 4  # + 80000
    assert res["group_other_non_target_fp"] == 1  # Shale inside SHETLAND
    assert math.isclose(res["group_fp_share_of_pred_pos"], 5 / 8, rel_tol=1e-9)
    assert math.isclose(res["group_fp_share_of_all_fp"], 5 / 6, rel_tol=1e-9)
    assert math.isclose(res["group_fpr"], 5 / 6, rel_tol=1e-9)


def test_vsh_and_porosity_formulas_hand_calculated() -> None:
    """7. Hand-calculated Vsh (linear & Larionov) and porosity formulas must match exactly."""
    df = pd.DataFrame(
        {
            "GR": [20.0, 60.0, 100.0],
            "RHOB": [2.32, 2.485, 2.65],
            "NPHI": [0.20, 0.15, 0.00],
            "DTC": [82.2, 68.85, 55.5],
        }
    )
    out = compute_vsh_gr(df, gr_clean=20.0, gr_shale=100.0)
    out = compute_porosities(out, rho_ma=2.65, rho_fl=1.0, dt_ma=55.5, dt_fl=189.0, phi_sh=0.20)

    # Row 0: IGR=0 -> VSH=0; PHI_D=0.33/1.65=0.20; PHI_ND=(0.20+0.20)/2=0.20; PHI_E=0.20
    # Row 1: IGR=0.5; VSH_LAR_TERT=0.083*(2**1.85 - 1); VSH_LAR_OLD=0.33*(2**1.0 - 1)=0.33
    #        PHI_D=0.165/1.65=0.10; PHI_S=13.35/133.5=0.10; PHI_ND=(0.10+0.15)/2=0.125
    # Row 2: IGR=1.0; VSH_LAR_TERT=0.083*(2**3.7 - 1) clipped to 1.0; PHI_D=0; PHI_S=0; PHI_E=0
    expected_vsh_tert_mid = 0.083 * (2.0 ** (3.7 * 0.5) - 1.0)
    expected_vsh_old_mid = 0.33 * (2.0 ** (2.0 * 0.5) - 1.0)
    expected_phi_e_mid = 0.125 - expected_vsh_tert_mid * 0.20

    np.testing.assert_allclose(out["IGR"], [0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(out["VSH_LIN"], [0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(out["VSH_LAR_TERT"], [0.0, expected_vsh_tert_mid, min(0.083 * (2.0**3.7 - 1.0), 1.0)], atol=1e-6)
    np.testing.assert_allclose(out["VSH_LAR_OLD"], [0.0, expected_vsh_old_mid, 0.99], atol=1e-6)
    np.testing.assert_allclose(out["PHI_D"], [0.20, 0.10, 0.0], atol=1e-6)
    np.testing.assert_allclose(out["PHI_S"], [0.20, 0.10, 0.0], atol=1e-6)
    np.testing.assert_allclose(out["PHI_ND"], [0.20, 0.125, 0.0], atol=1e-6)
    np.testing.assert_allclose(out["PHI_E"], [0.20, expected_phi_e_mid, 0.0], atol=1e-6)


def test_non_uniform_step_duplicate_and_gap_thickness() -> None:
    """8. MD length integration must handle non-uniform steps, duplicates, gaps, and coverage."""
    # Segment 1: depths [100.0, 100.2, 100.2 (dup), 100.6]
    #   Unique: [100.0, 100.2, 100.6] -> diffs [0.2, 0.4]
    #   Weights: [0.1, 0.3, 0.0 (dup), 0.2] -> sum = 0.6 m
    # Gap of 1.4 m (> 0.5 m)
    # Segment 2: depths [102.0, 102.4]
    #   Unique: [102.0, 102.4] -> diff [0.4]
    #   Weights: [0.2, 0.2] -> sum = 0.4 m
    # Total observed MD length = 1.0 m exactly!
    depths = [100.0, 100.2, 100.2, 100.6, 102.0, 102.4]
    w, qc = compute_sample_md_lengths(depths, gap_threshold_m=0.5)
    np.testing.assert_allclose(w, [0.1, 0.3, 0.0, 0.2, 0.2, 0.2], atol=1e-9)
    assert qc["n_duplicate_depths"] == 1
    assert qc["n_depth_gaps"] == 1
    assert math.isclose(qc["max_gap_m"], 1.4, rel_tol=1e-6)

    df = pd.DataFrame(
        {
            "DEPTH_MD": depths,
            "GROUP": ["G1"] * 6,
            "GR": [30.0, 30.0, 30.0, np.nan, 40.0, 40.0],
            "RHOB": [2.3, 2.3, 2.3, 2.3, 2.4, 2.4],
            "DTC": [80.0, 80.0, 80.0, 80.0, 85.0, 85.0],
            "LITHOLOGY_CODE": [SANDSTONE_CODE, SAND_SHALE_CODE, SANDSTONE_CODE, np.nan, SANDSTONE_CODE, SHALE_CODE],
            "CANDIDATE_RES_CUTOFF": [True, False, False, False, True, False],
        }
    )
    summary = summarize_group_reservoir(
        well_dfs={"W1": df},
        target_groups=["G1"],
        gap_threshold_m=0.5,
        valid_log_cols=("GR", "RHOB", "DTC"),
    )
    row = summary.iloc[0]
    # observed = 1.0; valid_log excludes idx 3 (0.2) -> 0.8; valid_label excludes idx 3 (0.2) -> 0.8
    # sandstone = idx 0 (0.1) + idx 2 (0.0 dup) + idx 4 (0.2) = 0.3
    # sand+sandshale = 0.3 + idx 1 (0.3) = 0.6
    # candidate_res = idx 0 (0.1) + idx 4 (0.2) = 0.3
    assert math.isclose(row["observed_md_m"], 1.0, abs_tol=1e-6)
    assert math.isclose(row["valid_log_md_m"], 0.8, abs_tol=1e-6)
    assert math.isclose(row["valid_label_md_m"], 0.8, abs_tol=1e-6)
    assert math.isclose(row["sandstone_md_m"], 0.3, abs_tol=1e-6)
    assert math.isclose(row["sand_and_sandshale_md_m"], 0.6, abs_tol=1e-6)
    assert math.isclose(row["candidate_reservoir_md_m"], 0.3, abs_tol=1e-6)
    assert math.isclose(row["label_coverage_pct"], 80.0, abs_tol=1e-2)
    assert math.isclose(row["sandstone_pct_of_labeled"], 37.5, abs_tol=1e-2)
    assert math.isclose(row["sandstone_pct_of_observed"], 30.0, abs_tol=1e-2)


def test_metrics_and_group_encoder_unseen_and_missing_classes() -> None:
    """9. Encoder and evaluation metrics must handle unseen classes and missing labels reliably."""
    enc = StratigraphicGroupEncoder()
    tr_ids = enc.fit_transform(pd.Series(["ROGALAND GP.", "SHETLAND GP."]))
    np.testing.assert_array_equal(tr_ids, [0.0, 1.0])
    va_ids = enc.transform(pd.Series(["SHETLAND GP.", "UNSEEN GP.", None, np.nan]))
    np.testing.assert_array_equal(
        va_ids, [1.0, UNKNOWN_GROUP_CODE, UNKNOWN_GROUP_CODE, UNKNOWN_GROUP_CODE]
    )

    # Penalty matrix with 0 diagonal and 1 off-diagonal
    pen = np.ones((12, 12), dtype=float) - np.eye(12, dtype=float)
    y_true = np.array([SANDSTONE_CODE, SHALE_CODE, np.nan], dtype=float)
    y_pred = np.array([SANDSTONE_CODE, LIMESTONE_CODE, SHALE_CODE], dtype=float)
    metrics = evaluate_predictions(y_true, y_pred, pen, drop_missing_truth=True)
    assert metrics["n_eval"] == 2
    assert math.isclose(metrics["accuracy"], 0.5, rel_tol=1e-9)
    assert math.isclose(metrics["mean_penalty"], 0.5, rel_tol=1e-9)
    assert math.isclose(metrics["macro_f1_present"], 0.5, rel_tol=1e-9)
    assert math.isclose(metrics["macro_f1"], 1.0 / 12.0, rel_tol=1e-9)

    # All-missing ground truth should return NaN metrics cleanly without crash
    empty_m = evaluate_predictions([np.nan], [SHALE_CODE], pen, drop_missing_truth=True)
    assert empty_m["n_eval"] == 0
    assert math.isnan(empty_m["accuracy"])

    # Binary audit edge cases: zero predicted positives & missing target group
    df_edge = pd.DataFrame(
        {
            "DEPTH_MD": [2400.0, 2401.0],
            "GROUP": ["OTHER GP.", "OTHER GP."],
            "LITHOLOGY_CODE": [SHALE_CODE, np.nan],
        }
    )
    audit_edge = evaluate_binary_lithology_audit(
        df=df_edge, pred_mask=pd.Series([False, True]), target_code=SANDSTONE_CODE, target_group="SHETLAND GP."
    )
    assert audit_edge["n_eval"] == 1
    assert audit_edge["precision"] == 0.0
    assert audit_edge["recall"] == 0.0
    assert audit_edge["f1"] == 0.0
    assert math.isnan(audit_edge["fdr"])
    assert math.isnan(audit_edge["group_fpr"])
    assert math.isnan(audit_edge["group_fp_share_of_all_fp"])

    # Unknown lithology code raises explicit ValueError
    with pytest.raises(ValueError, match="Unknown FORCE lithology codes"):
        evaluate_predictions([99999], [SHALE_CODE], pen)
