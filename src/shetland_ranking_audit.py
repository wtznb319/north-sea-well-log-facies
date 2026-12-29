"""V2.2.1 SHETLAND matched-FP & ranking diagnostic (observational post-hoc replay).

Replays the persisted per-fold ``xgb_D_fold{0..4}`` and ``xgb_geo_fold{0..4}`` models
on their corresponding validation folds inside ``SHETLAND GP.`` without retraining.

IMPORTANT METHODOLOGICAL BOUNDARY:
Aligning false-positive budgets via ``negative[limit]`` uses validation-fold true labels
``y`` to construct an ideal post-hoc operating point. This is an **observational
diagnostic** to separate operating-point (prior threshold) shift from true ranking
degradation — it does **NOT** produce a deployable threshold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    MODELS_V2_DIR,
    SANDSTONE_CODE,
    SUPERVISED_FEATURES_V2_PATH,
    V2_2_FIGURES_DIR,
    V2_2_MODELS_DIR,
    V2_2_OOF_PATH,
    V2_2_RESULTS_DIR,
)
from src.data_loader import load_scoring_matrix
from src.modeling import SCORING_CODE_ORDER, load_fold_xgb_bundle

SHETLAND_GROUP = "SHETLAND GP."
FOCUS_RECOVERY_WELLS: list[str] = [
    "25/10-10",
    "34/12-1",
    "34/2-4",
    "35/6-2 S",
    "34/4-10 R",
    "15/9-14",
]
MATCHED_FP_CSV_PATH: Path = V2_2_RESULTS_DIR / "shetland_matched_fp_comparison_v2_2.csv"
RANKING_AUDIT_JSON_PATH: Path = V2_2_RESULTS_DIR / "shetland_ranking_audit_summary_v2_2.json"
MATCHED_FP_FIG_PATH: Path = V2_2_FIGURES_DIR / "10_shetland_matched_fp_and_fold_ranking.png"


def compute_sandstone_margin(probabilities: np.ndarray, sand_col: int) -> np.ndarray:
    """Compute sandstone probability minus the strongest competing class probability.

    Mathematically, ``margin > 0`` is strictly equivalent to 12-class ``argmax == sandstone``
    (aside from exact numerical ties).
    """
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] < 2:
        raise ValueError(f"Expected 2D probability matrix with >=2 classes, got {probs.shape}.")
    competitors = np.delete(probs, sand_col, axis=1)
    return probs[:, sand_col] - competitors.max(axis=1)


def apply_strict_fp_budget(score: np.ndarray, y_true_sand: np.ndarray, limit: int) -> tuple[np.ndarray, float]:
    """Select samples strictly exceeding the ``limit``-th highest negative score.

    Using strict ``>`` avoids arbitrarily splitting boundary ties; returns ``(pred_mask, threshold)``.
    """
    y = np.asarray(y_true_sand, dtype=bool)
    sc = np.asarray(score, dtype=np.float64)
    negative = np.sort(sc[~y])[::-1]
    if limit < 0 or limit >= len(negative):
        raise ValueError(f"FP limit {limit} out of valid range [0, {len(negative) - 1}].")
    threshold = float(negative[limit])
    return sc > threshold, threshold


def replay_shetland_d_vs_e(
    oof_path: Path = V2_2_OOF_PATH,
    features_path: Path = SUPERVISED_FEATURES_V2_PATH,
    models_d_dir: Path = V2_2_MODELS_DIR,
    models_e_dir: Path = MODELS_V2_DIR,
) -> pd.DataFrame:
    """Replay persisted fold models D (no GROUP_CODE) and E (+GROUP_CODE) on SHETLAND GP."""
    query = [("GROUP", "=", SHETLAND_GROUP)]
    original = pd.read_parquet(oof_path, filters=query)
    features = pd.read_parquet(features_path, filters=query)
    frame = original.merge(
        features.drop(columns=["WELL", "DEPTH_MD", "GROUP"], errors="ignore"),
        on="SAMPLE_ID",
        validate="1:1",
        how="left",
    )
    assert frame["TRUE_CODE"].eq(frame["LITHOLOGY_CODE"]).all(), "TRUE_CODE != LITHOLOGY_CODE mismatch."
    assert frame["WELL"].nunique() == 101, f"Expected 101 SHETLAND wells, got {frame['WELL'].nunique()}."
    assert len(frame) == 308316, f"Expected 308316 SHETLAND rows, got {len(frame)}."
    assert int(frame["TRUE_CODE"].eq(SANDSTONE_CODE).sum()) == 3615, "SHETLAND true sandstone count mismatch."
    assert frame.groupby("WELL")["FOLD"].nunique().max() == 1, "Well assigned to multiple folds."
    assert set(frame["FOLD"].astype(int).unique()) == set(range(5)), "Expected folds 0..4."

    for fold, sub in frame.groupby("FOLD"):
        fold_i = int(fold)
        files = {
            "D": models_d_dir / f"xgb_D_fold{fold_i}_meta.json",
            "E": models_e_dir / f"xgb_geo_fold{fold_i}_meta.json",
        }
        for name, meta_path in files.items():
            bundle = load_fold_xgb_bundle(meta_path)
            model = bundle["model"].set_params(device="cpu")  # type: ignore[union-attr]
            x = sub.copy()
            if name == "E":
                x["GROUP_CODE"] = bundle["group_encoder"].transform(x["GROUP"])  # type: ignore[union-attr]
            probabilities = model.predict_proba(x[bundle["feature_names"]].to_numpy(np.float32))
            classes = bundle["uniq_classes"]
            np.testing.assert_array_equal(
                classes[probabilities.argmax(axis=1)],
                sub[f"PRED_{name}"].to_numpy(),
            )
            sand_col = list(classes).index(SANDSTONE_CODE)
            frame.loc[sub.index, name] = probabilities[:, sand_col]
            frame.loc[sub.index, f"{name}_margin"] = compute_sandstone_margin(probabilities, sand_col)
    return frame


def evaluate_matched_fp_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the 40-row pooled & per-fold matched-FP comparison table (compatible with shetland_comparison.csv)."""
    rows: list[dict[str, object]] = []
    scopes = [("全部折合并", frame)] + [(f"折{int(k)}", v) for k, v in frame.groupby("FOLD")]
    for scope, sub in scopes:
        y = sub["TRUE_CODE"].eq(SANDSTONE_CODE).to_numpy()
        budgets = [2570, 10931] if scope == "全部折合并" else [int((~y).sum() * 0.01)]
        for model in ("D", "E"):
            for key, method in ((model, "砂岩分数"), (f"{model}_margin", "砂岩与最强竞争类分差")):
                score = sub[key].to_numpy(dtype=np.float64)
                ap = float(average_precision_score(y, score))
                auc = float(roc_auc_score(y, score))
                limits: list[int | None] = ([None] if method == "砂岩分数" else []) + budgets
                for limit in limits:
                    if limit is None:
                        pred = sub[f"PRED_{model}"].eq(SANDSTONE_CODE).to_numpy()
                    else:
                        pred, _ = apply_strict_fp_budget(score, y, int(limit))
                    tp = int((pred & y).sum())
                    fp = int((pred & ~y).sum())
                    rows.append(
                        {
                            "范围": scope,
                            "模型": model,
                            "规则": "12类最高分" if limit is None else method,
                            "误报上限": limit,
                            "实际误报": fp,
                            "正确识别砂岩": tp,
                            "真实砂岩": int(y.sum()),
                            "召回率": float(tp / y.sum()),
                            "假阳性率": float(fp / (~y).sum()),
                            "排序AP": ap if limit is not None else np.nan,
                            "排序AUC": auc if limit is not None else np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def compute_extended_ranking_summary(frame: pd.DataFrame) -> dict[str, object]:
    """Compute score distributions, well recovery, 34-well subset AP/AUC, FORCE penalty, and fold stats."""
    y = frame["TRUE_CODE"].eq(SANDSTONE_CODE).to_numpy()

    score_distributions: dict[str, dict[str, float]] = {}
    for m in ("D", "E"):
        prob = frame[m].to_numpy(dtype=np.float64)
        margin = frame[f"{m}_margin"].to_numpy(dtype=np.float64)
        _, m_thr_2570 = apply_strict_fp_budget(margin, y, 2570)
        _, m_thr_10931 = apply_strict_fp_budget(margin, y, 10931)
        _, p_thr_2570 = apply_strict_fp_budget(prob, y, 2570)
        _, p_thr_10931 = apply_strict_fp_budget(prob, y, 10931)
        score_distributions[m] = {
            "prob_median_sand": round(float(np.median(prob[y])), 6),
            "prob_median_non_sand": round(float(np.median(prob[~y])), 6),
            "margin_median_sand": round(float(np.median(margin[y])), 6),
            "margin_median_non_sand": round(float(np.median(margin[~y])), 6),
            "prob_threshold_fp2570": round(p_thr_2570, 6),
            "prob_threshold_fp10931": round(p_thr_10931, 6),
            "margin_threshold_fp2570": round(m_thr_2570, 6),
            "margin_threshold_fp10931": round(m_thr_10931, 6),
        }

    d_at_2570, _ = apply_strict_fp_budget(frame["D_margin"].to_numpy(dtype=np.float64), y, 2570)
    e_at_10931, _ = apply_strict_fp_budget(frame["E_margin"].to_numpy(dtype=np.float64), y, 10931)

    # Gap decomposition (pooled margin alignment to D_argmax FP=10,931)
    d_tp_arg = int((frame["PRED_D"].eq(SANDSTONE_CODE).to_numpy() & y).sum())
    e_tp_arg = int((frame["PRED_E"].eq(SANDSTONE_CODE).to_numpy() & y).sum())
    e_tp_10931 = int((e_at_10931 & y).sum())
    raw_gap = e_tp_arg - d_tp_arg  # negative
    residual_gap = e_tp_10931 - d_tp_arg
    operating_point_share = float((raw_gap - residual_gap) / raw_gap) if raw_gap != 0 else 0.0

    # Focus-well recovery
    focus_well_recovery: list[dict[str, object]] = []
    work = frame.copy()
    work["_d_at_2570"] = d_at_2570
    work["_e_at_10931"] = e_at_10931
    for wid in FOCUS_RECOVERY_WELLS:
        w = work[work["WELL"] == wid]
        wy = w["TRUE_CODE"].eq(SANDSTONE_CODE).to_numpy()
        pd_arg = w["PRED_D"].eq(SANDSTONE_CODE).to_numpy()
        pe_arg = w["PRED_E"].eq(SANDSTONE_CODE).to_numpy()
        pd_2570 = w["_d_at_2570"].to_numpy()
        pe_10931 = w["_e_at_10931"].to_numpy()
        focus_well_recovery.append(
            {
                "well": wid,
                "fold": int(w["FOLD"].iloc[0]),
                "n_samples": int(len(w)),
                "n_true_sand": int(wy.sum()),
                "D_argmax_tp": int((pd_arg & wy).sum()),
                "D_argmax_fp": int((pd_arg & ~wy).sum()),
                "D_at_2570_tp": int((pd_2570 & wy).sum()),
                "D_at_2570_fp": int((pd_2570 & ~wy).sum()),
                "E_argmax_tp": int((pe_arg & wy).sum()),
                "E_argmax_fp": int((pe_arg & ~wy).sum()),
                "E_at_10931_tp": int((pe_10931 & wy).sum()),
                "E_at_10931_fp": int((pe_10931 & ~wy).sum()),
            }
        )

    # 34 sand-bearing wells subset AP & AUC
    sand_wells = set(frame.loc[frame["TRUE_CODE"].eq(SANDSTONE_CODE), "WELL"].unique())
    s34 = frame[frame["WELL"].isin(sand_wells)]
    y34 = s34["TRUE_CODE"].eq(SANDSTONE_CODE).to_numpy()
    sand_wells_34_ranking: dict[str, dict[str, float]] = {}
    for key in ("D", "E", "D_margin", "E_margin"):
        sc34 = s34[key].to_numpy(dtype=np.float64)
        sand_wells_34_ranking[key] = {
            "ap": round(float(average_precision_score(y34, sc34)), 6),
            "roc_auc": round(float(roc_auc_score(y34, sc34)), 6),
        }

    # Full SHETLAND 12-class FORCE penalty & accuracy after shifting E margin to FP=10,931
    pm = load_scoring_matrix().to_numpy(dtype=np.float64)
    c2i = {c: i for i, c in enumerate(SCORING_CODE_ORDER)}
    t_idx = frame["TRUE_CODE"].map(c2i).to_numpy()
    p_d = frame["PRED_D"].map(c2i).to_numpy()
    p_e = frame["PRED_E"].map(c2i).to_numpy()
    assert np.allclose(pm[t_idx, p_d], frame["PENALTY_D"].to_numpy(dtype=np.float64))
    assert np.allclose(pm[t_idx, p_e], frame["PENALTY_E"].to_numpy(dtype=np.float64))

    pred_e_shift = frame["PRED_E"].to_numpy().copy()
    pred_e_shift[e_at_10931] = SANDSTONE_CODE
    p_es = pd.Series(pred_e_shift).map(c2i).to_numpy()
    true_arr = frame["TRUE_CODE"].to_numpy()

    force_penalty_comparison = {
        "D_argmax_mean_penalty": round(float(pm[t_idx, p_d].mean()), 6),
        "E_argmax_mean_penalty": round(float(pm[t_idx, p_e].mean()), 6),
        "E_shifted_to_FP10931_mean_penalty": round(float(pm[t_idx, p_es].mean()), 6),
        "D_argmax_accuracy": round(float((frame["PRED_D"].to_numpy() == true_arr).mean()), 6),
        "E_argmax_accuracy": round(float((frame["PRED_E"].to_numpy() == true_arr).mean()), 6),
        "E_shifted_to_FP10931_accuracy": round(float((pred_e_shift == true_arr).mean()), 6),
    }

    # Per-fold sandstone composition summary
    fold_stats: list[dict[str, object]] = []
    total_sand = int(y.sum())
    for f_id, sub in frame.groupby("FOLD"):
        sw = sub[sub["TRUE_CODE"].eq(SANDSTONE_CODE)].groupby("WELL").size().sort_values(ascending=False)
        n_sand = int(sw.sum())
        fold_stats.append(
            {
                "fold": int(f_id),
                "n_samples": int(len(sub)),
                "n_wells": int(sub["WELL"].nunique()),
                "n_true_sand": n_sand,
                "sand_share_pct": round(100.0 * n_sand / total_sand, 2),
                "n_sand_wells": int(len(sw)),
                "top3_sand_wells": [{"well": str(k), "n_true_sand": int(v)} for k, v in sw.head(3).items()],
            }
        )

    return {
        "version": "v2.2.1",
        "methodological_note": (
            "Observational post-hoc diagnostic using validation-fold true labels to align FP counts. "
            "Thresholds are NOT deployable; pooled OOF mixes 5 fold-specific calibration scales."
        ),
        "shetland_n_samples": int(len(frame)),
        "shetland_n_wells": int(frame["WELL"].nunique()),
        "shetland_n_true_sand": total_sand,
        "shetland_sand_prevalence": round(float(total_sand / len(frame)), 6),
        "pooled_gap_decomposition_at_fp10931": {
            "D_argmax_tp": d_tp_arg,
            "E_argmax_tp": e_tp_arg,
            "E_margin_at_fp10931_tp": e_tp_10931,
            "raw_gap_E_minus_D": raw_gap,
            "residual_ranking_gap_E_minus_D": residual_gap,
            "operating_point_shift_share": round(operating_point_share, 6),
        },
        "score_distributions": score_distributions,
        "focus_well_recovery": focus_well_recovery,
        "sand_wells_34_ranking": sand_wells_34_ranking,
        "force_penalty_comparison": force_penalty_comparison,
        "fold_stats": fold_stats,
    }


def run_shetland_ranking_audit(
    csv_out: Path = MATCHED_FP_CSV_PATH,
    json_out: Path = RANKING_AUDIT_JSON_PATH,
    fig_out: Path = MATCHED_FP_FIG_PATH,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run full V2.2.1 replay, persist CSV + JSON summary, and render Figure 10."""
    from src.plotting_v2_2 import plot_10_shetland_matched_fp_diagnostic

    frame = replay_shetland_d_vs_e()
    comp_df = evaluate_matched_fp_table(frame)
    summary = compute_extended_ranking_summary(frame)

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(csv_out, index=False, encoding="utf-8-sig", float_format="%.8g")
    json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_10_shetland_matched_fp_diagnostic(comp_df, summary, fig_out)
    return comp_df, summary


if __name__ == "__main__":
    df_out, sum_out = run_shetland_ranking_audit()
    print(df_out[df_out["范围"] == "全部折合并"].to_string(index=False))
    print("\nSaved:")
    print(f"  CSV : {MATCHED_FP_CSV_PATH}")
    print(f"  JSON: {RANKING_AUDIT_JSON_PATH}")
    print(f"  FIG : {MATCHED_FP_FIG_PATH}")
    gap = sum_out["pooled_gap_decomposition_at_fp10931"]
    pen = sum_out["force_penalty_comparison"]
    print(f"\nGap decomposition: {gap}")
    print(f"FORCE penalty    : {pen}")
