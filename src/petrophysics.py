"""Classic deterministic petrophysics calculations for open-hole clastic/carbonate logs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_PHI_CUTOFF,
    DEFAULT_VSH_CUTOFF,
    PHYSICAL_QC_BOUNDS,
    SAND_SHALE_CODE,
    SANDSTONE_CODE,
    SHALE_CODE,
    THICKNESS_GAP_THRESHOLD_M,
)


def clean_log_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physically impossible open-hole log spikes with NaN based on QC bounds.

    Notably flags high ``PEF`` spikes (> 15 b/e), which may be affected by borehole
    environment or drilling mud (e.g., possible barite-weighted mud systems; exact
    cause requires verification against mud-log/end-of-well records), as well as
    negative gamma-ray values and extreme density/neutron/sonic artifacts.
    """
    out = df.copy()
    for col, (low, high) in PHYSICAL_QC_BOUNDS.items():
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce")
            out[col] = vals.where((vals >= low) & (vals <= high), np.nan)
    return out


def compute_vsh_gr(
    df: pd.DataFrame,
    gr_clean: float | None = None,
    gr_shale: float | None = None,
) -> pd.DataFrame:
    """Compute linear and Larionov gamma-ray shale volume (``Vsh``) indicators.

    Parameters
    ----------
    df : pd.DataFrame
        Well DataFrame containing a ``GR`` column.
    gr_clean, gr_shale : float, optional
        Clean-sand and pure-shale GR baselines (API). Defaults to valid P5 and P95 percentiles.
    """
    out = df.copy()
    if "GR" not in out.columns or out["GR"].dropna().empty:
        for col in ("IGR", "VSH_LIN", "VSH_LAR_TERT", "VSH_LAR_OLD", "VSH"):
            out[col] = np.nan
        return out

    gr = pd.to_numeric(out["GR"], errors="coerce")
    valid_gr = gr.dropna()
    if gr_clean is None:
        gr_clean = float(np.percentile(valid_gr, 5))
    if gr_shale is None:
        gr_shale = float(np.percentile(valid_gr, 95))

    denom = max(gr_shale - gr_clean, 1e-6)
    igr = np.clip((gr - gr_clean) / denom, 0.0, 1.0)
    vsh_tert = np.clip(0.083 * (np.power(2.0, 3.7 * igr) - 1.0), 0.0, 1.0)
    vsh_old = np.clip(0.33 * (np.power(2.0, 2.0 * igr) - 1.0), 0.0, 1.0)

    out["IGR"] = igr
    out["VSH_LIN"] = igr
    out["VSH_LAR_TERT"] = vsh_tert
    out["VSH_LAR_OLD"] = vsh_old
    # Larionov Tertiary curve is widely used for North Sea Mesozoic-Cenozoic clastics
    out["VSH"] = vsh_tert
    out.attrs["gr_clean"] = gr_clean
    out.attrs["gr_shale"] = gr_shale
    return out


def compute_porosities(
    df: pd.DataFrame,
    rho_ma: float = 2.65,
    rho_fl: float = 1.0,
    dt_ma: float = 55.5,
    dt_fl: float = 189.0,
    phi_sh: float | None = None,
    use_label_shale_baseline: bool = False,
) -> pd.DataFrame:
    """Compute density, Wyllie sonic, neutron-density total, and effective porosities.

    Default matrix parameters correspond to quartz sandstone (``rho_ma=2.65 g/cm³``,
    ``dt_ma=55.5 μs/ft``) saturated with water-based filtrate (``rho_fl=1.0 g/cm³``,
    ``dt_fl=189.0 μs/ft``).

    V2.0 leakage fix
    ----------------
    By default (``use_label_shale_baseline=False``), ``phi_sh`` is estimated **without
    inspecting true lithology labels** (using the median ``PHI_ND`` of high-``VSH``
    intervals ``VSH >= 0.85``, or fallback constant ``0.15``). Set
    ``use_label_shale_baseline=True`` only when reproducing V1 label-calibrated runs.
    """
    out = df.copy()

    if "RHOB" in out.columns:
        rhob = pd.to_numeric(out["RHOB"], errors="coerce")
        phi_d = np.clip((rho_ma - rhob) / (rho_ma - rho_fl), 0.0, 0.55)
    else:
        phi_d = pd.Series(np.nan, index=out.index)

    if "DTC" in out.columns:
        dtc = pd.to_numeric(out["DTC"], errors="coerce")
        phi_s = np.clip((dtc - dt_ma) / (dt_fl - dt_ma), 0.0, 0.55)
    else:
        phi_s = pd.Series(np.nan, index=out.index)

    if "NPHI" in out.columns:
        nphi = pd.to_numeric(out["NPHI"], errors="coerce")
        phi_nd_raw = (phi_d + nphi) / 2.0
        phi_nd = phi_nd_raw.where(phi_d.notna() & nphi.notna(), phi_d)
    else:
        phi_nd = phi_d.copy()
    phi_nd = np.clip(phi_nd, 0.0, 0.55)

    vsh = (
        pd.to_numeric(out.get("VSH"), errors="coerce")
        if "VSH" in out.columns
        else pd.Series(0.0, index=out.index)
    )

    if phi_sh is not None:
        phi_sh_val = float(phi_sh)
        phi_sh_source = "user_specified"
    elif use_label_shale_baseline and "LITHOLOGY_CODE" in out.columns:
        shale_vals = phi_nd[out["LITHOLOGY_CODE"] == SHALE_CODE].dropna()
        if len(shale_vals) >= 20:
            phi_sh_val = float(np.clip(shale_vals.median(), 0.08, 0.25))
            phi_sh_source = "v1_label_shale_median"
        else:
            phi_sh_val = 0.15
            phi_sh_source = "default_constant_0.15"
    else:
        high_vsh_vals = phi_nd[(vsh >= 0.85)].dropna() if "VSH" in out.columns else pd.Series(dtype=float)
        if len(high_vsh_vals) >= 20:
            phi_sh_val = float(np.clip(high_vsh_vals.median(), 0.08, 0.25))
            phi_sh_source = "high_vsh_log_baseline"
        else:
            phi_sh_val = 0.15
            phi_sh_source = "default_constant_0.15"

    phi_e = np.clip(phi_nd - vsh * phi_sh_val, 0.0, 0.50)

    out["PHI_D"] = phi_d
    out["PHI_S"] = phi_s
    out["PHI_ND"] = phi_nd
    out["PHI_E"] = phi_e
    out.attrs["phi_sh"] = phi_sh_val
    out.attrs["phi_sh_source"] = phi_sh_source
    return out


def flag_net_reservoir(
    df: pd.DataFrame,
    vsh_cutoff: float = DEFAULT_VSH_CUTOFF,
    phi_cutoff: float = DEFAULT_PHI_CUTOFF,
) -> pd.DataFrame:
    """Apply deterministic petrophysical screening cutoffs for **candidate reservoirs**.

    Important: ``Vsh <= vsh_cutoff & PHI_E >= phi_cutoff`` is a **candidate reservoir
    petrophysical screening indicator** (``CANDIDATE_RES_CUTOFF``), NOT a pure-sandstone
    lithology classifier. ``NET_RES_CLASTIC_CUTOFF`` is retained as a backward-compatible
    alias for V1 notebooks and cached tables.
    """
    out = df.copy()
    vsh = pd.to_numeric(out.get("VSH"), errors="coerce") if "VSH" in out.columns else pd.Series(np.nan, index=out.index)
    phi_e = pd.to_numeric(out.get("PHI_E"), errors="coerce") if "PHI_E" in out.columns else pd.Series(np.nan, index=out.index)
    candidate_flag = (vsh <= vsh_cutoff) & (phi_e >= phi_cutoff)
    out["CANDIDATE_RES_CUTOFF"] = candidate_flag
    out["NET_RES_CLASTIC_CUTOFF"] = candidate_flag

    if "CALI" in out.columns and "BS" in out.columns:
        cali = pd.to_numeric(out["CALI"], errors="coerce")
        bs = pd.to_numeric(out["BS"], errors="coerce")
        out["IS_WASHOUT"] = (cali.notna() & bs.notna() & (cali > bs + 1.5))
    else:
        out["IS_WASHOUT"] = False
    return out


def evaluate_well_petrophysics(
    well_df: pd.DataFrame,
    vsh_cutoff: float = DEFAULT_VSH_CUTOFF,
    phi_cutoff: float = DEFAULT_PHI_CUTOFF,
    phi_sh: float | None = None,
    use_label_shale_baseline: bool = False,
) -> pd.DataFrame:
    """Run the full deterministic petrophysical evaluation pipeline for one well."""
    out = clean_log_outliers(well_df)
    out = compute_vsh_gr(out)
    gr_clean = out.attrs.get("gr_clean")
    gr_shale = out.attrs.get("gr_shale")
    out = compute_porosities(
        out,
        phi_sh=phi_sh,
        use_label_shale_baseline=use_label_shale_baseline,
    )
    phi_sh_val = out.attrs.get("phi_sh")
    phi_sh_source = out.attrs.get("phi_sh_source")
    out = flag_net_reservoir(out, vsh_cutoff=vsh_cutoff, phi_cutoff=phi_cutoff)
    if gr_clean is not None:
        out.attrs["gr_clean"] = gr_clean
    if gr_shale is not None:
        out.attrs["gr_shale"] = gr_shale
    if phi_sh_val is not None:
        out.attrs["phi_sh"] = phi_sh_val
    if phi_sh_source is not None:
        out.attrs["phi_sh_source"] = phi_sh_source
    return out


def compute_sample_md_lengths(
    depth_md: pd.Series | np.ndarray,
    gap_threshold_m: float = THICKNESS_GAP_THRESHOLD_M,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Compute duplicate-safe, gap-aware per-sample measured-depth (MD) interval lengths.

    Important geological distinction
    --------------------------------
    The returned weights represent **measured-depth (MD) cumulative well-interval lengths**,
    NOT TVD (true vertical depth), TVDSS (subsea TVD), or TST (true stratigraphic thickness).
    Without reliable directional survey and formation-dip data, MD lengths MUST NOT be
    reported as true stratigraphic thickness.

    Method
    ------
    1. Non-finite depths receive length ``0.0``.
    2. Valid depths are sorted ascending; duplicate depths receive length ``0.0`` after
       their first occurrence (preventing double-counting).
    3. Unique sorted depths are split into contiguous segments whenever
       ``diff(DEPTH_MD) > gap_threshold_m``.
    4. Within each contiguous segment ``d[0..k-1]``:
       - If ``k == 1``, the isolated point receives ``0.0``.
       - If ``k >= 2``, trapezoidal midpoint weights are assigned so
         ``sum(weights_segment) == d[-1] - d[0]`` exactly.
    """
    d_arr = pd.to_numeric(pd.Series(depth_md), errors="coerce").to_numpy(dtype=float)
    n = len(d_arr)
    weights = np.zeros(n, dtype=float)
    if n == 0:
        return weights, {
            "median_step_m": float("nan"),
            "n_duplicate_depths": 0,
            "n_depth_gaps": 0,
            "max_gap_m": 0.0,
        }

    valid_idx = np.flatnonzero(np.isfinite(d_arr))
    if len(valid_idx) == 0:
        return weights, {
            "median_step_m": float("nan"),
            "n_duplicate_depths": 0,
            "n_depth_gaps": 0,
            "max_gap_m": 0.0,
        }

    order = np.argsort(d_arr[valid_idx], kind="mergesort")
    sorted_idx = valid_idx[order]
    sorted_d = d_arr[sorted_idx]

    # Deduplicate depths while keeping the first occurrence in original sorted order
    is_unique = np.ones(len(sorted_d), dtype=bool)
    if len(sorted_d) > 1:
        is_unique[1:] = np.diff(sorted_d) > 0.0
    n_dups = int((~is_unique).sum())

    uniq_idx = sorted_idx[is_unique]
    uniq_d = sorted_d[is_unique]

    if len(uniq_d) == 1:
        return weights, {
            "median_step_m": float("nan"),
            "n_duplicate_depths": n_dups,
            "n_depth_gaps": 0,
            "max_gap_m": 0.0,
        }

    diffs = np.diff(uniq_d)
    median_step = float(np.median(diffs))
    gap_mask = diffs > gap_threshold_m
    n_gaps = int(gap_mask.sum())
    max_gap = float(diffs[gap_mask].max()) if n_gaps > 0 else 0.0

    # Split unique depths into contiguous segments bounded by gaps > gap_threshold_m
    seg_starts = np.concatenate(([0], np.flatnonzero(gap_mask) + 1))
    seg_ends = np.concatenate((np.flatnonzero(gap_mask) + 1, [len(uniq_d)]))
    for s_i, e_i in zip(seg_starts, seg_ends):
        k = e_i - s_i
        if k < 2:
            continue
        seg_d = uniq_d[s_i:e_i]
        seg_idx = uniq_idx[s_i:e_i]
        seg_diffs = np.diff(seg_d)
        seg_w = np.zeros(k, dtype=float)
        seg_w[0] = 0.5 * seg_diffs[0]
        seg_w[-1] = 0.5 * seg_diffs[-1]
        if k > 2:
            seg_w[1:-1] = 0.5 * (seg_diffs[:-1] + seg_diffs[1:])
        weights[seg_idx] = seg_w

    return weights, {
        "median_step_m": round(median_step, 4),
        "n_duplicate_depths": n_dups,
        "n_depth_gaps": n_gaps,
        "max_gap_m": round(max_gap, 3),
    }


def summarize_group_reservoir(
    well_dfs: dict[str, pd.DataFrame],
    target_groups: list[str],
    gap_threshold_m: float = THICKNESS_GAP_THRESHOLD_M,
    valid_log_cols: tuple[str, ...] = ("GR", "RHOB", "DTC"),
    step_m: float | None = None,
) -> pd.DataFrame:
    """Build a multi-well, multi-group MD interval-length and quality summary.

    V2.0 rectification
    ------------------
    - Does **NOT** pre-filter to labeled rows before measuring interval lengths.
    - Integrates per-sample measured-depth (MD) intervals with duplicate-depth deduplication
      and gap splitting (``gap_threshold_m``), ignoring ``step_m`` (retained only as an
      unused keyword for V1 notebook signature compatibility).
    - All lengths are **cumulative measured-depth (MD) well-interval lengths**, NOT true
      stratigraphic thickness (TST), TVD, or TVDSS.
    - Reports explicit denominators for sandstone proportions:
      ``sandstone_pct_of_labeled`` vs ``sandstone_pct_of_observed``.
    """
    _ = step_m  # deprecated V1 fixed-step parameter, retained for call compatibility
    rows: list[dict[str, object]] = []
    for well_id, df in well_dfs.items():
        if df.empty or "DEPTH_MD" not in df.columns or "GROUP" not in df.columns:
            continue

        # Compute MD weights on the full well depth grid so group boundaries are respected
        full_md_w, _ = compute_sample_md_lengths(df["DEPTH_MD"], gap_threshold_m=gap_threshold_m)
        work = df.copy()
        work["_MD_W"] = full_md_w

        for grp_name in target_groups:
            sub = work[work["GROUP"] == grp_name]
            if sub.empty:
                rows.append(
                    {
                        "WELL": well_id,
                        "GROUP": grp_name,
                        "present": False,
                        "observed_md_m": 0.0,
                        "valid_log_md_m": 0.0,
                        "valid_label_md_m": 0.0,
                        "sandstone_md_m": 0.0,
                        "sand_and_sandshale_md_m": 0.0,
                        "candidate_reservoir_md_m": 0.0,
                        "label_coverage_pct": np.nan,
                        "sandstone_pct_of_labeled": np.nan,
                        "sandstone_pct_of_observed": np.nan,
                        "sand_sandshale_pct_of_labeled": np.nan,
                        "median_step_m": np.nan,
                        "n_duplicate_depths": 0,
                        "n_depth_gaps": 0,
                        "max_gap_m": 0.0,
                        # Backward-compatible aliases (MD length semantics)
                        "gross_m": 0.0,
                        "net_sand_m": 0.0,
                        "net_sand_shale_m": 0.0,
                        "ntg_sand_pct": np.nan,
                        "cutoff_net_m": 0.0,
                        "mean_vsh": np.nan,
                        "sand_mean_vsh": np.nan,
                        "mean_phi_e": np.nan,
                        "sand_mean_phi_e": np.nan,
                        "sand_mean_phi_d": np.nan,
                        "sand_mean_phi_s": np.nan,
                        "washout_pct": np.nan,
                    }
                )
                continue

            _, grp_qc = compute_sample_md_lengths(sub["DEPTH_MD"], gap_threshold_m=gap_threshold_m)
            w = sub["_MD_W"].to_numpy(dtype=float)

            # Valid core logs mask (all specified log curves finite & non-null)
            present_log_cols = [c for c in valid_log_cols if c in sub.columns]
            if present_log_cols:
                valid_log_mask = sub[present_log_cols].apply(pd.to_numeric, errors="coerce").notna().all(axis=1).to_numpy(dtype=bool)
            else:
                valid_log_mask = np.zeros(len(sub), dtype=bool)

            labeled_mask = sub["LITHOLOGY_CODE"].notna().to_numpy(dtype=bool) if "LITHOLOGY_CODE" in sub.columns else np.zeros(len(sub), dtype=bool)
            lith_num = pd.to_numeric(sub["LITHOLOGY_CODE"], errors="coerce").round() if "LITHOLOGY_CODE" in sub.columns else pd.Series(np.nan, index=sub.index)
            sand_mask = (labeled_mask & (lith_num == SANDSTONE_CODE).fillna(False).to_numpy(dtype=bool))
            ssh_mask = (labeled_mask & lith_num.isin([SANDSTONE_CODE, SAND_SHALE_CODE]).fillna(False).to_numpy(dtype=bool))

            cand_col = (
                "CANDIDATE_RES_CUTOFF"
                if "CANDIDATE_RES_CUTOFF" in sub.columns
                else "NET_RES_CLASTIC_CUTOFF"
            )
            cand_mask = (
                sub[cand_col].fillna(False).to_numpy(dtype=bool)
                if cand_col in sub.columns
                else np.zeros(len(sub), dtype=bool)
            )

            observed_md_m = float(w.sum())
            valid_log_md_m = float(w[valid_log_mask].sum())
            valid_label_md_m = float(w[labeled_mask].sum())
            sandstone_md_m = float(w[sand_mask].sum())
            sand_and_sandshale_md_m = float(w[ssh_mask].sum())
            candidate_reservoir_md_m = float(w[cand_mask].sum())

            label_cov_pct = (valid_label_md_m / observed_md_m * 100.0) if observed_md_m > 0 else np.nan
            sand_pct_lbl = (sandstone_md_m / valid_label_md_m * 100.0) if valid_label_md_m > 0 else np.nan
            sand_pct_obs = (sandstone_md_m / observed_md_m * 100.0) if observed_md_m > 0 else np.nan
            ssh_pct_lbl = (sand_and_sandshale_md_m / valid_label_md_m * 100.0) if valid_label_md_m > 0 else np.nan

            sand_sub = sub[sand_mask]
            rows.append(
                {
                    "WELL": well_id,
                    "GROUP": grp_name,
                    "present": True,
                    "observed_md_m": round(observed_md_m, 2),
                    "valid_log_md_m": round(valid_log_md_m, 2),
                    "valid_label_md_m": round(valid_label_md_m, 2),
                    "sandstone_md_m": round(sandstone_md_m, 2),
                    "sand_and_sandshale_md_m": round(sand_and_sandshale_md_m, 2),
                    "candidate_reservoir_md_m": round(candidate_reservoir_md_m, 2),
                    "label_coverage_pct": round(label_cov_pct, 2) if np.isfinite(label_cov_pct) else np.nan,
                    "sandstone_pct_of_labeled": round(sand_pct_lbl, 2) if np.isfinite(sand_pct_lbl) else np.nan,
                    "sandstone_pct_of_observed": round(sand_pct_obs, 2) if np.isfinite(sand_pct_obs) else np.nan,
                    "sand_sandshale_pct_of_labeled": round(ssh_pct_lbl, 2) if np.isfinite(ssh_pct_lbl) else np.nan,
                    "median_step_m": grp_qc["median_step_m"],
                    "n_duplicate_depths": grp_qc["n_duplicate_depths"],
                    "n_depth_gaps": grp_qc["n_depth_gaps"],
                    "max_gap_m": grp_qc["max_gap_m"],
                    # Backward-compatible aliases (explicitly MD interval lengths)
                    "gross_m": round(observed_md_m, 2),
                    "net_sand_m": round(sandstone_md_m, 2),
                    "net_sand_shale_m": round(sand_and_sandshale_md_m, 2),
                    "ntg_sand_pct": round(sand_pct_lbl, 2) if np.isfinite(sand_pct_lbl) else np.nan,
                    "cutoff_net_m": round(candidate_reservoir_md_m, 2),
                    "mean_vsh": round(float(sub["VSH"].mean()), 3) if "VSH" in sub.columns and sub["VSH"].notna().any() else np.nan,
                    "sand_mean_vsh": round(float(sand_sub["VSH"].mean()), 3) if len(sand_sub) >= 10 and "VSH" in sand_sub.columns and sand_sub["VSH"].notna().any() else np.nan,
                    "mean_phi_e": round(float(sub["PHI_E"].mean()), 3) if "PHI_E" in sub.columns and sub["PHI_E"].notna().any() else np.nan,
                    "sand_mean_phi_e": round(float(sand_sub["PHI_E"].mean()), 3) if len(sand_sub) >= 10 and "PHI_E" in sand_sub.columns and sand_sub["PHI_E"].notna().any() else np.nan,
                    "sand_mean_phi_d": round(float(sand_sub["PHI_D"].mean()), 3) if len(sand_sub) >= 10 and "PHI_D" in sand_sub.columns and sand_sub["PHI_D"].notna().any() else np.nan,
                    "sand_mean_phi_s": round(float(sand_sub["PHI_S"].mean()), 3) if len(sand_sub) >= 10 and "PHI_S" in sand_sub.columns and sand_sub["PHI_S"].notna().any() else np.nan,
                    "washout_pct": round(float(sub["IS_WASHOUT"].fillna(False).mean() * 100.0), 1) if "IS_WASHOUT" in sub.columns else np.nan,
                }
            )
    return pd.DataFrame(rows)
