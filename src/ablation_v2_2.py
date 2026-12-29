"""Controlled V2.2 feature-ablation study (A-E) and SHETLAND local sandstone audit.

Reuses V2.1.1 persisted supervised feature table, 5-fold well splits, hyperparameters,
random seeds, penalty matrix, and existing A (Raw) & E (Geo) OOF predictions.
Trains ONLY B, C, and D so D vs E isolates the exact effect of ``GROUP_CODE``.
"""

from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CV_WELL_SPLITS_PATH,
    EXPERIMENT_CONFIG,
    LAS_DIR,
    LITHOLOGY_INFO,
    OOF_PREDICTIONS_V2_PATH,
    SAND_SHALE_CODE,
    SANDSTONE_CODE,
    SHALE_CODE,
    SUPERVISED_FEATURES_V2_PATH,
    V2_2_FIGURES_DIR,
    V2_2_MODELS_DIR,
    V2_2_OOF_PATH,
    V2_2_RESULTS_DIR,
)
from src.data_loader import load_lithostratigraphy, load_scoring_matrix, load_single_well
from src.modeling import (
    CODE_TO_IDX,
    RAW_FEATURES,
    SCORING_CODE_ORDER,
    _fit_predict_xgb,
    _get_geo_feature_names,
    _validate_well_splits,
    evaluate_predictions,
    save_fold_xgb_bundle,
    validate_scoring_matrix_alignment,
)
from src.petrophysics import clean_log_outliers

PETRO_WELLNORM_FEATURES: list[str] = [
    "LOG10_RDEP_RMED_DIFF",
    "ND_CROSSOVER",
    "PHI_D_APPROX",
    "GR_NORM_WELL",
    "RHOB_DEV_WELL",
]

VERTICAL_CONTEXT_FEATURES: list[str] = [
    "GR_roll11_mean",
    "GR_roll11_std",
    "RHOB_roll11_mean",
    "RHOB_roll11_std",
    "NPHI_roll11_mean",
    "NPHI_roll11_std",
    "DTC_roll11_mean",
    "DTC_roll11_std",
    "LOG10_RDEP_roll11_mean",
    "LOG10_RDEP_roll11_std",
    "GR_roll51_mean",
    "GR_TREND_51",
]

ABLATION_GROUPS: dict[str, list[str]] = {
    "A": RAW_FEATURES.copy(),
    "B": RAW_FEATURES + PETRO_WELLNORM_FEATURES,
    "C": RAW_FEATURES + VERTICAL_CONTEXT_FEATURES,
    "D": RAW_FEATURES + PETRO_WELLNORM_FEATURES + VERTICAL_CONTEXT_FEATURES,
    "E": RAW_FEATURES + PETRO_WELLNORM_FEATURES + VERTICAL_CONTEXT_FEATURES + ["GROUP_CODE"],
}

ABLATION_LABELS: dict[str, str] = {
    "A": "A: 原始测井 (10维, 复用V2.1.1)",
    "B": "B: 原始+岩石物理/单井归一 (15维)",
    "C": "C: 原始+纵向邻域 (22维)",
    "D": "D: 全部增强去GROUP_CODE (27维)",
    "E": "E: 全部增强含GROUP_CODE (28维, 复用V2.1.1)",
}

assert set(ABLATION_GROUPS["E"]) - set(ABLATION_GROUPS["D"]) == {"GROUP_CODE"}
assert ABLATION_GROUPS["E"] == _get_geo_feature_names()

CLASTIC_3CLASS_CODES: list[int] = [SANDSTONE_CODE, SAND_SHALE_CODE, SHALE_CODE]
NON_EVAPORITE_10CLASS_CODES: list[int] = [c for c in SCORING_CODE_ORDER if c not in (88000, 86000)]
FOCUS_WELLS: list[str] = ["15/9-14", "25/10-10", "34/12-1", "34/8-7 R"]


def compute_auxiliary_f1_metrics(
    y_true_codes: np.ndarray | pd.Series,
    y_pred_codes: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute auxiliary decomposition F1 averages (never replace official 12-class Macro-F1)."""
    yt = np.asarray(y_true_codes, dtype=np.int32)
    yp = np.asarray(y_pred_codes, dtype=np.int32)
    clastic_3 = float(
        f1_score(yt, yp, labels=CLASTIC_3CLASS_CODES, average="macro", zero_division=0)
    )
    non_evap_10 = float(
        f1_score(yt, yp, labels=NON_EVAPORITE_10CLASS_CODES, average="macro", zero_division=0)
    )
    return {
        "clastic_3class_macro_f1": clastic_3,
        "non_evaporite_10class_macro_f1": non_evap_10,
    }


def compute_binary_sandstone_confusion(
    df: pd.DataFrame,
    pred_col: str,
    scope_name: str,
    group_filter: str | None = None,
    well_filter: set[str] | None = None,
    target_code: int = SANDSTONE_CODE,
) -> dict[str, object]:
    """Compute exact binary sandstone confusion matrix strictly within the specified scope."""
    sub = df
    if group_filter is not None:
        sub = sub[sub["GROUP"].astype(str) == group_filter]
    if well_filter is not None:
        sub = sub[sub["WELL"].astype(str).isin(well_filter)]

    yt = (sub["TRUE_CODE"].to_numpy(dtype=np.int32) == int(target_code))
    yp = (sub[pred_col].to_numpy(dtype=np.int32) == int(target_code))

    tp = int((yt & yp).sum())
    fp = int((~yt & yp).sum())
    tn = int((~yt & ~yp).sum())
    fn = int((yt & ~yp).sum())
    n_true_sand = tp + fn
    n_true_non = tn + fp

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / n_true_sand) if n_true_sand > 0 else float("nan")
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (np.isfinite(recall) and (precision + recall) > 0)
        else (0.0 if n_true_sand > 0 else float("nan"))
    )
    fpr = float(fp / n_true_non) if n_true_non > 0 else float("nan")
    fdr = float(fp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    specificity = float(tn / n_true_non) if n_true_non > 0 else float("nan")
    bal_acc = (
        float(0.5 * (recall + specificity))
        if (np.isfinite(recall) and np.isfinite(specificity))
        else float("nan")
    )

    return {
        "scope": scope_name,
        "n_wells": int(sub["WELL"].nunique()) if len(sub) else 0,
        "n_eval": int(len(sub)),
        "n_true_sand": n_true_sand,
        "n_true_non_sand": n_true_non,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fdr": fdr,
        "specificity": specificity,
        "balanced_accuracy": bal_acc,
    }


def _contiguous_bed_lengths_m(mask: np.ndarray, depths: np.ndarray, step_m: float = 0.152) -> dict[str, float | int]:
    """Summarize contiguous measured-depth (MD) bed lengths for True entries in ``mask``."""
    if not mask.any():
        return {"n_beds": 0, "min_m": 0.0, "median_m": 0.0, "max_m": 0.0, "total_m": 0.0}
    idx = np.flatnonzero(mask)
    breaks = np.where((np.diff(idx) > 1) | (np.diff(depths[idx]) > 0.50))[0] + 1
    runs = np.split(idx, breaks)
    lengths = [float(len(r) * step_m) for r in runs]
    return {
        "n_beds": len(lengths),
        "min_m": round(float(min(lengths)), 2),
        "median_m": round(float(np.median(lengths)), 2),
        "max_m": round(float(max(lengths)), 2),
        "total_m": round(float(sum(lengths)), 2),
    }


def _summarize_curve_stats(sub: pd.DataFrame, curve_cols: list[str]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for col in curve_cols:
        if col not in sub.columns:
            out[col] = {"missing_pct": 100.0, "median": None, "p25": None, "p75": None}
            continue
        s = pd.to_numeric(sub[col], errors="coerce")
        miss_pct = float(s.isna().mean() * 100.0) if len(s) else 100.0
        valid = s.dropna()
        if len(valid) == 0:
            out[col] = {"missing_pct": round(miss_pct, 2), "median": None, "p25": None, "p75": None}
        else:
            q25, q50, q75 = np.percentile(valid, [25, 50, 75])
            out[col] = {
                "missing_pct": round(miss_pct, 2),
                "median": round(float(q50), 3),
                "p25": round(float(q25), 3),
                "p75": round(float(q75), 3),
            }
    return out


def run_focus_wells_audit(
    oof_ab: pd.DataFrame,
    group_tops_df: pd.DataFrame,
) -> tuple[dict[str, object], dict[str, pd.DataFrame]]:
    """Audit 15/9-14, 25/10-10, 34/12-1 (SHETLAND focus) and 34/8-7 R (full-well regression)."""
    audit_curves = ["GR", "RHOB", "NPHI", "PEF", "DTC", "RDEP", "RMED", "CALI", "BS"]
    audit_results: dict[str, object] = {}
    joined_wells: dict[str, pd.DataFrame] = {}

    for wid in FOCUS_WELLS:
        w_oof = oof_ab[oof_ab["WELL"] == wid].copy()
        raw_w = load_single_well(wid, group_tops_df=group_tops_df)
        qc_w = clean_log_outliers(raw_w)

        raw_cols_keep = ["SAMPLE_ID", "GR", "RHOB", "NPHI", "PEF", "DTC", "RDEP", "RMED", "CALI", "BS"]
        raw_cols_keep = [c for c in raw_cols_keep if c in raw_w.columns]
        # Attach both raw missingness info and QC-cleaned curves via SAMPLE_ID
        merged = w_oof.merge(
            qc_w[raw_cols_keep], on="SAMPLE_ID", how="left", validate="one_to_one"
        ).sort_values("DEPTH_MD", kind="mergesort").reset_index(drop=True)
        for c in ("CALI", "BS", "RDEP", "RMED", "PEF", "GR", "RHOB", "NPHI", "DTC"):
            if c not in merged.columns:
                merged[c] = np.nan
        merged["IS_WASHOUT"] = (
            merged["CALI"].notna() & merged["BS"].notna() & (merged["CALI"] > merged["BS"] + 1.5)
        )
        joined_wells[wid] = merged

        # Verify actual stratigraphic group coverage
        group_counts = {str(k): int(v) for k, v in merged["GROUP"].value_counts().items()}
        has_shetland = bool((merged["GROUP"] == "SHETLAND GP.").any())
        focus_scope = "SHETLAND GP." if (wid != "34/8-7 R" and has_shetland) else "FULL_WELL"
        seg = merged[merged["GROUP"] == "SHETLAND GP."].copy() if focus_scope == "SHETLAND GP." else merged.copy()

        # Target subset for sandstone transitions in SHETLAND wells; full segment for overall transitions
        t_code = seg["TRUE_CODE"].to_numpy(dtype=np.int32)
        a_ok = seg["PRED_A"].to_numpy(dtype=np.int32) == t_code
        d_ok = seg["PRED_D"].to_numpy(dtype=np.int32) == t_code
        e_ok = seg["PRED_E"].to_numpy(dtype=np.int32) == t_code

        def _transition_block(df_seg: pd.DataFrame, a_m: np.ndarray, d_m: np.ndarray, e_m: np.ndarray) -> dict[str, object]:
            buckets = {
                "A_ok_E_err": a_m & (~e_m),
                "A_err_E_ok": (~a_m) & e_m,
                "E_err_D_ok": (~e_m) & d_m,
                "E_err_D_err": (~e_m) & (~d_m),
                "A_ok_E_err_D_ok": a_m & (~e_m) & d_m,
                "A_ok_E_err_D_err": a_m & (~e_m) & (~d_m),
            }
            out_b: dict[str, object] = {}
            for bname, bmask in buckets.items():
                bsub = df_seg[bmask]
                e_pred_cn = {
                    LITHOLOGY_INFO[int(k)]["cn"]: int(v)
                    for k, v in bsub["PRED_E"].value_counts().head(5).items()
                }
                d_pred_cn = {
                    LITHOLOGY_INFO[int(k)]["cn"]: int(v)
                    for k, v in bsub["PRED_D"].value_counts().head(5).items()
                }
                out_b[bname] = {
                    "count": int(bmask.sum()),
                    "washout_pct": round(float(bsub["IS_WASHOUT"].mean() * 100.0), 2) if len(bsub) else 0.0,
                    "curve_stats": _summarize_curve_stats(bsub, audit_curves),
                    "E_pred_top5": e_pred_cn,
                    "D_pred_top5": d_pred_cn,
                    "group_top5": {str(k): int(v) for k, v in bsub["GROUP"].value_counts().head(5).items()},
                }
            return out_b

        seg_lith_dist = {
            LITHOLOGY_INFO[int(k)]["cn"]: int(v)
            for k, v in seg["TRUE_CODE"].value_counts().items()
        }
        well_rec: dict[str, object] = {
            "well_id": wid,
            "fold": int(merged["FOLD"].iloc[0]),
            "total_labeled_samples": int(len(merged)),
            "group_counts": group_counts,
            "has_shetland": has_shetland,
            "focus_scope": focus_scope,
            "focus_depth_md_range": [
                round(float(seg["DEPTH_MD"].min()), 2),
                round(float(seg["DEPTH_MD"].max()), 2),
            ],
            "focus_n_samples": int(len(seg)),
            "focus_washout_pct": round(float(seg["IS_WASHOUT"].mean() * 100.0), 2),
            "focus_lithology_dist": seg_lith_dist,
            "focus_curve_stats": _summarize_curve_stats(seg, audit_curves),
            "model_accuracies_in_focus": {
                g: round(float((seg[f"PRED_{g}"] == seg["TRUE_CODE"]).mean()), 6)
                for g in ("A", "B", "C", "D", "E")
            },
            "model_mean_penalties_in_focus": {
                g: round(float(seg[f"PENALTY_{g}"].mean()), 6)
                for g in ("A", "B", "C", "D", "E")
            },
            "focus_all_transitions": _transition_block(seg, a_ok, d_ok, e_ok),
        }

        if focus_scope == "SHETLAND GP.":
            sand_mask = (seg["TRUE_CODE"] == SANDSTONE_CODE).to_numpy(dtype=bool)
            sand_seg = seg[sand_mask].copy()
            well_rec["shetland_sand_n"] = int(sand_mask.sum())
            well_rec["shetland_sand_beds_md"] = _contiguous_bed_lengths_m(
                sand_mask, seg["DEPTH_MD"].to_numpy(dtype=float)
            )
            well_rec["shetland_sand_correct_by_model"] = {
                g: int((sand_seg[f"PRED_{g}"] == SANDSTONE_CODE).sum())
                for g in ("A", "B", "C", "D", "E")
            }
            well_rec["shetland_sand_fp_by_model"] = {
                g: int(((seg["TRUE_CODE"] != SANDSTONE_CODE) & (seg[f"PRED_{g}"] == SANDSTONE_CODE)).sum())
                for g in ("A", "B", "C", "D", "E")
            }
            if len(sand_seg) > 0:
                well_rec["shetland_sand_transitions"] = _transition_block(
                    sand_seg,
                    (sand_seg["PRED_A"] == SANDSTONE_CODE).to_numpy(),
                    (sand_seg["PRED_D"] == SANDSTONE_CODE).to_numpy(),
                    (sand_seg["PRED_E"] == SANDSTONE_CODE).to_numpy(),
                )
            else:
                well_rec["shetland_sand_transitions"] = None
        else:
            # 34/8-7 R: full-well per-group degradation table
            per_grp_rows = []
            for gname, gdf in merged.groupby("GROUP", sort=True):
                per_grp_rows.append(
                    {
                        "group": str(gname),
                        "n": int(len(gdf)),
                        "acc_A": round(float((gdf["PRED_A"] == gdf["TRUE_CODE"]).mean()), 4),
                        "acc_D": round(float((gdf["PRED_D"] == gdf["TRUE_CODE"]).mean()), 4),
                        "acc_E": round(float((gdf["PRED_E"] == gdf["TRUE_CODE"]).mean()), 4),
                        "pen_A": round(float(gdf["PENALTY_A"].mean()), 4),
                        "pen_D": round(float(gdf["PENALTY_D"].mean()), 4),
                        "pen_E": round(float(gdf["PENALTY_E"].mean()), 4),
                        "delta_pen_E_minus_D": round(float(gdf["PENALTY_E"].mean() - gdf["PENALTY_D"].mean()), 4),
                        "delta_pen_E_minus_A": round(float(gdf["PENALTY_E"].mean() - gdf["PENALTY_A"].mean()), 4),
                    }
                )
            well_rec["full_well_group_breakdown"] = per_grp_rows
            # Top error pairs introduced from D -> E and A -> E
            e_err_d_ok = merged[(merged["PRED_E"] != merged["TRUE_CODE"]) & (merged["PRED_D"] == merged["TRUE_CODE"])]
            well_rec["D_ok_E_err_pairs_top8"] = [
                {
                    "true_cn": LITHOLOGY_INFO[int(t)]["cn"],
                    "pred_E_cn": LITHOLOGY_INFO[int(p)]["cn"],
                    "group": str(g),
                    "count": int(cnt),
                }
                for (t, p, g), cnt in e_err_d_ok.groupby(["TRUE_CODE", "PRED_E", "GROUP"]).size().sort_values(ascending=False).head(8).items()
            ]
            e_err_a_ok = merged[(merged["PRED_E"] != merged["TRUE_CODE"]) & (merged["PRED_A"] == merged["TRUE_CODE"])]
            well_rec["A_ok_E_err_pairs_top8"] = [
                {
                    "true_cn": LITHOLOGY_INFO[int(t)]["cn"],
                    "pred_E_cn": LITHOLOGY_INFO[int(p)]["cn"],
                    "group": str(g),
                    "count": int(cnt),
                }
                for (t, p, g), cnt in e_err_a_ok.groupby(["TRUE_CODE", "PRED_E", "GROUP"]).size().sort_values(ascending=False).head(8).items()
            ]

        audit_results[wid] = well_rec

    return audit_results, joined_wells


def run_v2_2_ablation_study(generate_figures: bool = True) -> dict[str, object]:
    """Execute controlled V2.2 ablation (training B, C, D only), audits, and 9 figures."""
    t0 = time.time()
    start_ts = datetime.datetime.now().astimezone().isoformat()
    V2_2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    V2_2_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    V2_2_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading persisted V2.1.1 supervised features, splits, OOF, and penalty matrix ...")
    feat_df = pd.read_parquet(SUPERVISED_FEATURES_V2_PATH)
    oof_v2 = pd.read_parquet(OOF_PREDICTIONS_V2_PATH)
    splits_df = pd.read_csv(CV_WELL_SPLITS_PATH)
    penalty_df = load_scoring_matrix()
    validate_scoring_matrix_alignment(penalty_df)
    penalty_np = penalty_df.to_numpy(dtype=np.float64)

    # Strict 1-to-1 SAMPLE_ID alignment between feature table and V2.1.1 OOF
    feat_df = feat_df.sort_values("SAMPLE_ID", kind="mergesort").reset_index(drop=True)
    oof_v2 = oof_v2.sort_values("SAMPLE_ID", kind="mergesort").reset_index(drop=True)
    assert len(feat_df) == len(oof_v2), f"Row mismatch: feat={len(feat_df)} vs oof={len(oof_v2)}"
    assert (feat_df["SAMPLE_ID"].astype(str).to_numpy() == oof_v2["SAMPLE_ID"].astype(str).to_numpy()).all(), (
        "SAMPLE_ID alignment mismatch between supervised_features_v2.parquet and oof_predictions_v2.parquet!"
    )
    assert (feat_df["LITHOLOGY_CODE"].to_numpy(dtype=np.int32) == oof_v2["TRUE_CODE"].to_numpy(dtype=np.int32)).all(), (
        "TRUE_CODE mismatch between feature table and V2.1.1 OOF!"
    )

    wells_arr = feat_df["WELL_STR"].astype(str).to_numpy()
    well_to_fold = dict(zip(splits_df["well_id"].astype(str), splits_df["fold"].astype(int)))
    assert set(wells_arr) == set(well_to_fold.keys()), "Well set mismatch vs cv_well_splits_v2.csv!"

    all_indices = np.arange(len(feat_df), dtype=np.int64)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    n_splits = int(EXPERIMENT_CONFIG["n_splits"])
    for k in range(n_splits):
        va_mask = np.array([well_to_fold[w] == k for w in wells_arr], dtype=bool)
        folds.append((all_indices[~va_mask], all_indices[va_mask]))
    _validate_well_splits(wells_arr, folds)

    y_all = oof_v2["TRUE_CODE"].to_numpy(dtype=np.int32)
    xgb_params = dict(EXPERIMENT_CONFIG["xgb_controlled_params"])
    base_seed = int(EXPERIMENT_CONFIG["random_state"])

    config_record = {
        "version": "v2.2",
        "start_time_local": start_ts,
        "reused_groups": ["A (V2.1.1 PRED_XGB_RAW)", "E (V2.1.1 PRED_XGB_GEO)"],
        "newly_trained_groups": ["B", "C", "D"],
        "feature_groups": {k: {"n_features": len(v), "features": v} for k, v in ABLATION_GROUPS.items()},
        "xgb_controlled_params": xgb_params,
        "random_state_base": base_seed,
        "sample_weight": EXPERIMENT_CONFIG["sample_weight"],
        "missing_value_policy": EXPERIMENT_CONFIG["missing_value_policy"],
        "n_splits": n_splits,
        "n_wells": int(len(well_to_fold)),
        "n_samples": int(len(y_all)),
        "source_artifacts": {
            "supervised_features": str(SUPERVISED_FEATURES_V2_PATH),
            "cv_splits": str(CV_WELL_SPLITS_PATH),
            "oof_v2_1_1": str(OOF_PREDICTIONS_V2_PATH),
        },
    }
    (V2_2_RESULTS_DIR / "ablation_config_and_features.json").write_text(
        json.dumps(config_record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Step 2: Train ONLY B, C, D across the exact same 5 folds
    preds: dict[str, np.ndarray] = {
        "A": oof_v2["PRED_XGB_RAW"].to_numpy(dtype=np.int32),
        "E": oof_v2["PRED_XGB_GEO"].to_numpy(dtype=np.int32),
    }
    timings: dict[str, float] = {}
    for gname in ("B", "C", "D"):
        tg = time.time()
        fcols = ABLATION_GROUPS[gname]
        print(f"[2/6] Training Group {gname} ({len(fcols)} features) across {n_splits} identical folds ...")
        X = feat_df[fcols].to_numpy(dtype=np.float32)
        oof_g = np.empty_like(y_all)
        for fold_i, (tr_idx, va_idx) in enumerate(folds, start=1):
            tf = time.time()
            fold_params = {**xgb_params, "random_state": base_seed + fold_i}
            pred_va, clf, uniq = _fit_predict_xgb(X[tr_idx], y_all[tr_idx], X[va_idx], **fold_params)
            oof_g[va_idx] = pred_va
            tr_wells = sorted(set(wells_arr[tr_idx]))
            va_wells = sorted(set(wells_arr[va_idx]))
            save_fold_xgb_bundle(
                clf=clf,
                feature_names=fcols,
                uniq_classes=uniq,
                fold_idx=fold_i - 1,
                model_tag=f"xgb_{gname}",
                models_dir=V2_2_MODELS_DIR,
                train_wells=tr_wells,
                val_wells=va_wells,
                random_state=base_seed + fold_i,
                experiment_config=config_record,
                group_encoder=None,
                preprocessing_params={"missing_value_policy": "native_nan", "ablation_group": gname},
            )
            print(f"    Group {gname} Fold {fold_i}/{n_splits} done in {time.time() - tf:.1f}s")
        preds[gname] = oof_g
        timings[gname] = round(time.time() - tg, 2)

    # Step 3: Build & persist unified 5-group OOF table
    print("[3/6] Persisting unified V2.2 ablation OOF parquet and evaluation tables ...")
    true_idx_all = np.array([CODE_TO_IDX[int(c)] for c in y_all], dtype=np.int32)
    oof_ab = oof_v2[["SAMPLE_ID", "WELL", "DEPTH_MD", "GROUP", "FOLD", "TRUE_CODE"]].copy()
    for gname in ("A", "B", "C", "D", "E"):
        oof_ab[f"PRED_{gname}"] = preds[gname].astype(np.int32)
        p_idx = np.array([CODE_TO_IDX[int(c)] for c in preds[gname]], dtype=np.int32)
        oof_ab[f"PENALTY_{gname}"] = penalty_np[true_idx_all, p_idx].astype(np.float64)
    oof_ab.to_parquet(V2_2_OOF_PATH, index=False)

    # Summary metrics (primary + auxiliary decomposition metrics)
    sum_rows = []
    for gname in ("A", "B", "C", "D", "E"):
        m = evaluate_predictions(y_all, preds[gname], penalty_np)
        aux = compute_auxiliary_f1_metrics(y_all, preds[gname])
        sum_rows.append(
            {
                "group": gname,
                "label": ABLATION_LABELS[gname],
                "n_features": len(ABLATION_GROUPS[gname]),
                "accuracy": m["accuracy"],
                "weighted_f1": m["weighted_f1"],
                "macro_f1": m["macro_f1"],
                "sandstone_f1": m["sandstone_f1"],
                "mean_penalty": m["mean_penalty"],
                "force_score": m["force_score"],
                "clastic_3class_macro_f1": aux["clastic_3class_macro_f1"],
                "non_evaporite_10class_macro_f1": aux["non_evaporite_10class_macro_f1"],
            }
        )
    summary_df = pd.DataFrame(sum_rows)
    summary_df.to_csv(V2_2_RESULTS_DIR / "ablation_summary_v2_2.csv", index=False, encoding="utf-8-sig")

    # 12-class per-lithology metrics across A-E
    lith_rows = []
    for code in SCORING_CODE_ORDER:
        t_mask = y_all == code
        support = int(t_mask.sum())
        rec: dict[str, object] = {
            "lithology_code": int(code),
            "lithology_cn": LITHOLOGY_INFO[code]["cn"],
            "lithology_en": LITHOLOGY_INFO[code]["en"],
            "support": support,
            "n_wells_present": int(oof_ab.loc[t_mask, "WELL"].nunique()) if support else 0,
        }
        for gname in ("A", "B", "C", "D", "E"):
            yp = preds[gname]
            p_mask = yp == code
            tp = int((t_mask & p_mask).sum())
            fp = int((~t_mask & p_mask).sum())
            fn = int((t_mask & ~p_mask).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0.0
            rec[f"{gname}_precision"] = round(prec, 6)
            rec[f"{gname}_recall"] = round(recall, 6)
            rec[f"{gname}_f1"] = round(f1, 6)
            rec[f"{gname}_mean_penalty"] = round(float(oof_ab.loc[t_mask, f"PENALTY_{gname}"].mean()), 6) if support else np.nan
        lith_rows.append(rec)
    per_lith_df = pd.DataFrame(lith_rows)
    per_lith_df.to_csv(V2_2_RESULTS_DIR / "ablation_per_lithology_v2_2.csv", index=False, encoding="utf-8-sig")

    # Per-well metrics across A-E
    well_rows = []
    for wid, gdf in oof_ab.groupby("WELL", sort=True):
        yt = gdf["TRUE_CODE"].to_numpy(dtype=np.int32)
        wrec: dict[str, object] = {
            "WELL": str(wid),
            "FOLD": int(gdf["FOLD"].iloc[0]),
            "n_samples": int(len(gdf)),
            "n_true_classes": int(pd.Series(yt).nunique()),
        }
        for gname in ("A", "B", "C", "D", "E"):
            mg = evaluate_predictions(yt, gdf[f"PRED_{gname}"].to_numpy(dtype=np.int32), penalty_np)
            wrec[f"{gname}_accuracy"] = round(mg["accuracy"], 6)
            wrec[f"{gname}_macro_f1_present"] = round(mg["macro_f1_present"], 6)
            wrec[f"{gname}_sandstone_f1"] = round(mg["sandstone_f1"], 6)
            wrec[f"{gname}_mean_penalty"] = round(mg["mean_penalty"], 6)
        well_rows.append(wrec)
    per_well_df = pd.DataFrame(well_rows)
    per_well_df.to_csv(V2_2_RESULTS_DIR / "ablation_per_well_v2_2.csv", index=False, encoding="utf-8-sig")

    # Per-group metrics across A-E
    grp_rows = []
    for g_str, gdf in oof_ab.groupby(oof_ab["GROUP"].astype(str), sort=True):
        yt = gdf["TRUE_CODE"].to_numpy(dtype=np.int32)
        grec: dict[str, object] = {
            "GROUP": str(g_str),
            "n_wells": int(gdf["WELL"].nunique()),
            "n_samples": int(len(gdf)),
            "n_true_sandstone": int((yt == SANDSTONE_CODE).sum()),
        }
        for gname in ("A", "B", "C", "D", "E"):
            mg = evaluate_predictions(yt, gdf[f"PRED_{gname}"].to_numpy(dtype=np.int32), penalty_np)
            grec[f"{gname}_accuracy"] = round(mg["accuracy"], 6)
            grec[f"{gname}_sandstone_f1"] = round(mg["sandstone_f1"], 6)
            grec[f"{gname}_mean_penalty"] = round(mg["mean_penalty"], 6)
        grec["delta_acc_E_minus_D_pp"] = round((grec["E_accuracy"] - grec["D_accuracy"]) * 100.0, 3)
        grec["delta_sand_f1_E_minus_D_pp"] = round((grec["E_sandstone_f1"] - grec["D_sandstone_f1"]) * 100.0, 3)
        grec["delta_pen_E_minus_D"] = round(grec["E_mean_penalty"] - grec["D_mean_penalty"], 6)
        grp_rows.append(grec)
    per_group_df = pd.DataFrame(grp_rows).sort_values("n_samples", ascending=False).reset_index(drop=True)
    per_group_df.to_csv(V2_2_RESULTS_DIR / "ablation_per_group_v2_2.csv", index=False, encoding="utf-8-sig")

    # Step 4: SHETLAND-interior binary confusion matrix across all 4 scopes x 5 models
    print("[4/6] Running SHETLAND GP. interior binary sandstone confusion & 34-well breakdown ...")
    shet_df = oof_ab[oof_ab["GROUP"] == "SHETLAND GP."]
    sand_bearing_wells = set(shet_df.loc[shet_df["TRUE_CODE"] == SANDSTONE_CODE, "WELL"].astype(str).unique())
    zero_sand_wells = set(shet_df["WELL"].astype(str).unique()) - sand_bearing_wells

    scopes = [
        ("full_dataset", None, None),
        ("shetland_interior_all", "SHETLAND GP.", None),
        ("shetland_sand_bearing_wells", "SHETLAND GP.", sand_bearing_wells),
        ("shetland_zero_sand_wells", "SHETLAND GP.", zero_sand_wells),
    ]
    conf_rows = []
    for s_name, grp_f, w_f in scopes:
        for gname in ("A", "B", "C", "D", "E"):
            conf_rows.append(
                {
                    "model": gname,
                    **compute_binary_sandstone_confusion(
                        oof_ab, pred_col=f"PRED_{gname}", scope_name=s_name, group_filter=grp_f, well_filter=w_f
                    ),
                }
            )
    shet_conf_df = pd.DataFrame(conf_rows)
    shet_conf_df.to_csv(V2_2_RESULTS_DIR / "shetland_binary_confusion_v2_2.csv", index=False, encoding="utf-8-sig")

    # Per-well breakdown for the 34 SHETLAND sand-bearing wells
    w34_rows = []
    for wid in sorted(sand_bearing_wells):
        wdf = shet_df[shet_df["WELL"] == wid]
        ts = (wdf["TRUE_CODE"] == SANDSTONE_CODE)
        n_s = int(ts.sum())
        row: dict[str, object] = {
            "WELL": wid,
            "FOLD": int(wdf["FOLD"].iloc[0]),
            "shetland_n": int(len(wdf)),
            "n_true_sand": n_s,
        }
        for gname in ("A", "B", "C", "D", "E"):
            ps = (wdf[f"PRED_{gname}"] == SANDSTONE_CODE)
            tp = int((ts & ps).sum())
            fp = int((~ts & ps).sum())
            row[f"{gname}_tp"] = tp
            row[f"{gname}_fp"] = fp
            row[f"{gname}_recall"] = round(tp / n_s, 6) if n_s else np.nan
        row["D_minus_A_tp"] = row["D_tp"] - row["A_tp"]
        row["E_minus_D_tp"] = row["E_tp"] - row["D_tp"]
        row["E_minus_A_tp"] = row["E_tp"] - row["A_tp"]
        w34_rows.append(row)
    w34_df = pd.DataFrame(w34_rows).sort_values("n_true_sand", ascending=False).reset_index(drop=True)
    w34_df.to_csv(V2_2_RESULTS_DIR / "shetland_34_sand_wells_v2_2.csv", index=False, encoding="utf-8-sig")

    # Step 5: 4-well deep anomaly audit
    print("[5/6] Auditing 4 focus wells (15/9-14, 25/10-10, 34/12-1, 34/8-7 R) ...")
    group_tops = load_lithostratigraphy("group")
    focus_audit, joined_wells = run_focus_wells_audit(oof_ab, group_tops)
    (V2_2_RESULTS_DIR / "focus_wells_audit_v2_2.json").write_text(
        json.dumps(focus_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Save runtime summary metadata
    elapsed = round(time.time() - t0, 2)
    run_meta = {
        **config_record,
        "end_time_local": datetime.datetime.now().astimezone().isoformat(),
        "training_timings_sec": timings,
        "total_elapsed_sec": elapsed,
        "n_shetland_wells_total": len(sand_bearing_wells) + len(zero_sand_wells),
        "n_shetland_sand_bearing_wells": len(sand_bearing_wells),
        "n_shetland_zero_sand_wells": len(zero_sand_wells),
    }
    (V2_2_RESULTS_DIR / "run_metadata_v2_2.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Step 6: Generate all 9 publication figures
    if generate_figures:
        print("[6/6] Generating 9 publication figures into figures/v2_2/ ...")
        from src.plotting_v2_2 import generate_all_v2_2_figures

        generate_all_v2_2_figures(
            summary_df=summary_df,
            per_lith_df=per_lith_df,
            oof_ab=oof_ab,
            shet_conf_df=shet_conf_df,
            w34_df=w34_df,
            per_group_df=per_group_df,
            joined_wells=joined_wells,
            out_dir=V2_2_FIGURES_DIR,
        )

    print(f"[DONE] V2.2 ablation & SHETLAND study finished in {elapsed}s -> {V2_2_RESULTS_DIR}")
    return {
        "summary_df": summary_df,
        "per_lith_df": per_lith_df,
        "per_well_df": per_well_df,
        "per_group_df": per_group_df,
        "shet_conf_df": shet_conf_df,
        "w34_df": w34_df,
        "focus_audit": focus_audit,
        "timings_sec": timings,
        "elapsed_sec": elapsed,
    }


if __name__ == "__main__":
    run_v2_2_ablation_study(generate_figures=True)
