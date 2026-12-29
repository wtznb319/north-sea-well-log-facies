"""Unified evaluation and false-positive audit utilities for V2.0 rigor.

Clearly separates three distinct analytical tasks:
1. ``pure_sandstone_classification`` — predicting pure sandstone lithology (FORCE 30000).
2. ``candidate_reservoir_screening`` — petrophysical cutoff screening (e.g. Vsh <= 0.40, PHI_E >= 0.10).
3. ``cutoff_as_sandstone_proxy_audit`` — auditing the limitations of using deterministic
   petrophysical cutoffs as a proxy for pure sandstone lithology.

All lithology codes are imported from ``src.config`` (derived from ``LITHOLOGY_INFO``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    CARBONATE_AND_MARL_CODES,
    CARBONATE_CODES,
    CHALK_CODE,
    DOLOMITE_CODE,
    LIMESTONE_CODE,
    LITHOLOGY_INFO,
    MARL_CODE,
    SANDSTONE_CODE,
    SHOWCASE_DEPTH_RANGE,
    THICKNESS_GAP_THRESHOLD_M,
)


def _safe_ratio(num: int | float, den: int | float, default: float = np.nan) -> float:
    return float(num) / float(den) if den > 0 else float(default)


def filter_evaluation_interval(
    df: pd.DataFrame,
    depth_range: tuple[float, float] | None = SHOWCASE_DEPTH_RANGE,
    require_labeled: bool = True,
) -> pd.DataFrame:
    """Filter a well DataFrame consistently by measured depth (MD) and optional label presence."""
    out = df
    if depth_range is not None and "DEPTH_MD" in out.columns:
        lo, hi = float(depth_range[0]), float(depth_range[1])
        depth = pd.to_numeric(out["DEPTH_MD"], errors="coerce")
        out = out[(depth >= lo) & (depth <= hi)]
    if require_labeled and "LITHOLOGY_CODE" in out.columns:
        out = out[out["LITHOLOGY_CODE"].notna()]
    return out.copy()


def evaluate_binary_lithology_audit(
    df: pd.DataFrame,
    pred_mask: pd.Series | np.ndarray,
    target_code: int = SANDSTONE_CODE,
    target_group: str = "SHETLAND GP.",
    depth_range: tuple[float, float] | None = None,
    task_type: str = "pure_sandstone_classification",
) -> dict[str, object]:
    """Compute exact binary confusion metrics and group-level non-target FP breakdown.

    Unlike V1 inline code that counted ``pred_mask & (GROUP == target_group)`` directly as
    false positives, this function strictly checks ``LITHOLOGY_CODE != target_code`` and
    separates Limestone, Chalk, Dolomite, Marl, pure carbonates (70000/70032/74000), and
    carbonates + Marl (70000/70032/74000/80000).

    Notes on rate conventions
    -------------------------
    - Fractions are returned in ``[0, 1]`` (multiply by 100 for ``%``).
    - ``precision``, ``recall``, and ``f1`` default to ``0.0`` when denominator is 0.
    - ``fpr``, ``fdr``, ``group_fp_share_of_pred_pos``, ``group_fp_share_of_all_fp``, and
      ``group_fpr`` return ``np.nan`` when their denominator is 0 to avoid misleading zeros.
    """
    if isinstance(pred_mask, pd.Series):
        if len(pred_mask) == len(df) and not pred_mask.index.equals(df.index):
            pred_series = pd.Series(pred_mask.to_numpy(), index=df.index)
        else:
            pred_series = pred_mask.reindex(df.index)
    else:
        arr = np.asarray(pred_mask)
        if len(arr) != len(df):
            raise ValueError(
                f"pred_mask length ({len(arr)}) does not match df length ({len(df)})."
            )
        pred_series = pd.Series(arr, index=df.index)

    work = df.copy()
    work["_PRED_POS"] = pred_series.fillna(False).astype(bool)
    sub = filter_evaluation_interval(work, depth_range=depth_range, require_labeled=True)

    if sub.empty:
        return {
            "task_type": task_type,
            "target_code": int(target_code),
            "target_group": target_group,
            "n_eval": 0,
            "n_true_target": 0,
            "n_true_non_target": 0,
            "n_pred_pos": 0,
            "n_pred_neg": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "fpr": np.nan,
            "fdr": np.nan,
            "group_n_eval": 0,
            "group_true_target": 0,
            "group_true_non_target": 0,
            "group_pred_pos_total": 0,
            "group_true_target_tp": 0,
            "group_non_target_fp": 0,
            "group_limestone_fp": 0,
            "group_chalk_fp": 0,
            "group_dolomite_fp": 0,
            "group_marl_fp": 0,
            "group_carbonate_fp": 0,
            "group_carbonate_incl_marl_fp": 0,
            "group_other_non_target_fp": 0,
            "group_fp_share_of_pred_pos": np.nan,
            "group_fp_share_of_all_fp": np.nan,
            "group_fpr": np.nan,
        }

    lith = pd.to_numeric(sub["LITHOLOGY_CODE"], errors="raise").round().astype(int)
    pred = sub["_PRED_POS"].to_numpy(dtype=bool)
    true_target = (lith == int(target_code)).to_numpy(dtype=bool)
    true_non_target = ~true_target

    tp = int((pred & true_target).sum())
    fp = int((pred & true_non_target).sum())
    tn = int((~pred & true_non_target).sum())
    fn = int((~pred & true_target).sum())

    n_eval = int(len(sub))
    n_true_target = int(true_target.sum())
    n_true_non_target = int(true_non_target.sum())
    n_pred_pos = tp + fp
    n_pred_neg = tn + fn

    precision = _safe_ratio(tp, tp + fp, default=0.0)
    recall = _safe_ratio(tp, tp + fn, default=0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = _safe_ratio(fp, fp + tn, default=np.nan)
    fdr = _safe_ratio(fp, tp + fp, default=np.nan)

    if "GROUP" in sub.columns:
        in_group = (sub["GROUP"].astype(str) == target_group).to_numpy(dtype=bool)
    else:
        in_group = np.zeros(n_eval, dtype=bool)

    grp_true_target = in_group & true_target
    grp_true_non_target = in_group & true_non_target
    grp_pred_pos = in_group & pred
    grp_tp = grp_pred_pos & true_target
    grp_fp = grp_pred_pos & true_non_target

    lith_np = lith.to_numpy(dtype=int)
    grp_limestone_fp = int((grp_fp & (lith_np == LIMESTONE_CODE)).sum())
    grp_chalk_fp = int((grp_fp & (lith_np == CHALK_CODE)).sum())
    grp_dolomite_fp = int((grp_fp & (lith_np == DOLOMITE_CODE)).sum())
    grp_marl_fp = int((grp_fp & (lith_np == MARL_CODE)).sum())
    grp_carbonate_fp = int((grp_fp & np.isin(lith_np, CARBONATE_CODES)).sum())
    grp_carbonate_incl_marl_fp = int((grp_fp & np.isin(lith_np, CARBONATE_AND_MARL_CODES)).sum())
    grp_non_target_fp = int(grp_fp.sum())
    grp_other_non_target_fp = grp_non_target_fp - grp_carbonate_incl_marl_fp

    return {
        "task_type": task_type,
        "target_code": int(target_code),
        "target_group": target_group,
        "n_eval": n_eval,
        "n_true_target": n_true_target,
        "n_true_non_target": n_true_non_target,
        "n_pred_pos": n_pred_pos,
        "n_pred_neg": n_pred_neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fdr": fdr,
        "group_n_eval": int(in_group.sum()),
        "group_true_target": int(grp_true_target.sum()),
        "group_true_non_target": int(grp_true_non_target.sum()),
        "group_pred_pos_total": int(grp_pred_pos.sum()),
        "group_true_target_tp": int(grp_tp.sum()),
        "group_non_target_fp": grp_non_target_fp,
        "group_limestone_fp": grp_limestone_fp,
        "group_chalk_fp": grp_chalk_fp,
        "group_dolomite_fp": grp_dolomite_fp,
        "group_marl_fp": grp_marl_fp,
        "group_carbonate_fp": grp_carbonate_fp,
        "group_carbonate_incl_marl_fp": grp_carbonate_incl_marl_fp,
        "group_other_non_target_fp": grp_other_non_target_fp,
        "group_fp_share_of_pred_pos": _safe_ratio(grp_non_target_fp, n_pred_pos, default=np.nan),
        "group_fp_share_of_all_fp": _safe_ratio(grp_non_target_fp, fp, default=np.nan),
        "group_fpr": _safe_ratio(grp_non_target_fp, int(grp_true_non_target.sum()), default=np.nan),
    }


def evaluate_candidate_reservoir_screening(
    df: pd.DataFrame,
    flag_col: str = "CANDIDATE_RES_CUTOFF",
    depth_range: tuple[float, float] | None = None,
    valid_log_cols: tuple[str, ...] = ("GR", "RHOB", "DTC"),
    gap_threshold_m: float = THICKNESS_GAP_THRESHOLD_M,
) -> dict[str, object]:
    """Evaluate petrophysical candidate-reservoir screening independently of lithology classification.

    All length metrics are cumulative measured-depth (MD) interval lengths, NOT true
    stratigraphic thickness (TST).
    """
    from src.petrophysics import compute_sample_md_lengths

    if flag_col not in df.columns and "NET_RES_CLASTIC_CUTOFF" in df.columns:
        flag_col = "NET_RES_CLASTIC_CUTOFF"

    sub = filter_evaluation_interval(df, depth_range=depth_range, require_labeled=False)
    if sub.empty:
        return {
            "task_type": "candidate_reservoir_screening",
            "observed_md_m": 0.0,
            "valid_log_md_m": 0.0,
            "candidate_reservoir_md_m": 0.0,
            "candidate_share_of_valid_log": np.nan,
            "n_flagged": 0,
            "mean_vsh_flagged": np.nan,
            "mean_phi_e_flagged": np.nan,
            "lithology_breakdown": pd.DataFrame(),
        }

    md_w, md_stats = compute_sample_md_lengths(sub["DEPTH_MD"], gap_threshold_m=gap_threshold_m)
    present_cols = [c for c in valid_log_cols if c in sub.columns]
    if present_cols:
        valid_log_mask = sub[present_cols].notna().all(axis=1).to_numpy(dtype=bool)
    else:
        valid_log_mask = np.zeros(len(sub), dtype=bool)

    flag_mask = (
        sub[flag_col].fillna(False).to_numpy(dtype=bool)
        if flag_col in sub.columns
        else np.zeros(len(sub), dtype=bool)
    )
    flagged = sub[flag_mask].copy()
    observed_md_m = float(md_w.sum())
    valid_log_md_m = float(md_w[valid_log_mask].sum())
    candidate_md_m = float(md_w[flag_mask].sum())

    if not flagged.empty and "LITHOLOGY_CODE" in flagged.columns:
        fl_w = pd.Series(md_w[flag_mask], index=flagged.index, name="_MD_W")
        fl_labeled = flagged[flagged["LITHOLOGY_CODE"].notna()].copy()
        fl_labeled["_MD_W"] = fl_w.loc[fl_labeled.index]
        fl_labeled["_LITH_CODE"] = pd.to_numeric(fl_labeled["LITHOLOGY_CODE"], errors="coerce").round().astype(int)
        fl_labeled["LITHOLOGY_CN"] = fl_labeled["_LITH_CODE"].map(
            lambda c: LITHOLOGY_INFO.get(int(c), {"cn": f"未知({c})"})["cn"]
        )
        grp_col = "GROUP" if "GROUP" in fl_labeled.columns else None
        group_keys = ["LITHOLOGY_CN", grp_col] if grp_col else ["LITHOLOGY_CN"]
        bd = (
            fl_labeled.groupby(group_keys, observed=True)
            .agg(count=("_MD_W", "size"), md_length_m=("_MD_W", "sum"))
            .reset_index()
            .sort_values("count", ascending=False)
            .reset_index(drop=True)
        )
        bd["share_of_flagged_labeled_pct"] = (
            bd["count"] / max(int(len(fl_labeled)), 1) * 100.0
        ).round(2)
        bd["md_length_m"] = bd["md_length_m"].round(2)
    else:
        bd = pd.DataFrame()

    return {
        "task_type": "candidate_reservoir_screening",
        "observed_md_m": round(observed_md_m, 2),
        "valid_log_md_m": round(valid_log_md_m, 2),
        "candidate_reservoir_md_m": round(candidate_md_m, 2),
        "candidate_share_of_valid_log": _safe_ratio(candidate_md_m, valid_log_md_m, default=np.nan),
        "n_flagged": int(flag_mask.sum()),
        "mean_vsh_flagged": (
            float(pd.to_numeric(flagged["VSH"], errors="coerce").mean())
            if (not flagged.empty and "VSH" in flagged.columns and flagged["VSH"].notna().any())
            else np.nan
        ),
        "mean_phi_e_flagged": (
            float(pd.to_numeric(flagged["PHI_E"], errors="coerce").mean())
            if (not flagged.empty and "PHI_E" in flagged.columns and flagged["PHI_E"].notna().any())
            else np.nan
        ),
        "depth_qc": md_stats,
        "lithology_breakdown": bd,
    }


def compare_cutoff_proxy_vs_ml_sandstone(
    df: pd.DataFrame,
    cutoff_col: str = "CANDIDATE_RES_CUTOFF",
    pred_col: str = "PRED_CODE_GEO",
    target_group: str = "SHETLAND GP.",
    depth_range: tuple[float, float] | None = SHOWCASE_DEPTH_RANGE,
) -> pd.DataFrame:
    """Compare cutoff-as-sandstone proxy audit vs blind ML pure-sandstone classification."""
    if cutoff_col not in df.columns and "NET_RES_CLASTIC_CUTOFF" in df.columns:
        cutoff_col = "NET_RES_CLASTIC_CUTOFF"

    cutoff_mask = df[cutoff_col].fillna(False).astype(bool)
    ml_mask = (pd.to_numeric(df[pred_col], errors="coerce").round() == SANDSTONE_CODE).fillna(False)

    rows = [
        {
            "method": "传统物性截止值（作纯砂岩代理指标审计）",
            **evaluate_binary_lithology_audit(
                df=df,
                pred_mask=cutoff_mask,
                target_code=SANDSTONE_CODE,
                target_group=target_group,
                depth_range=depth_range,
                task_type="cutoff_as_sandstone_proxy_audit",
            ),
        },
        {
            "method": "盲井 XGBoost（纯砂岩岩性分类）",
            **evaluate_binary_lithology_audit(
                df=df,
                pred_mask=ml_mask,
                target_code=SANDSTONE_CODE,
                target_group=target_group,
                depth_range=depth_range,
                task_type="pure_sandstone_classification",
            ),
        },
    ]
    return pd.DataFrame(rows)
