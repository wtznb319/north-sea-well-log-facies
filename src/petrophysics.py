"""Classic deterministic petrophysics calculations for open-hole clastic/carbonate logs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import PHYSICAL_QC_BOUNDS


def clean_log_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physically impossible open-hole log spikes with NaN based on QC bounds.

    Notably removes barite-weighted mud spikes on ``PEF`` (> 15 b/e) as well as negative
    gamma-ray values and extreme density/neutron/sonic artifacts.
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
) -> pd.DataFrame:
    """Compute density, Wyllie sonic, neutron-density total, and effective porosities.

    Default matrix parameters correspond to quartz sandstone (``rho_ma=2.65 g/cm³``,
    ``dt_ma=55.5 μs/ft``) saturated with water-based filtrate (``rho_fl=1.0 g/cm³``,
    ``dt_fl=189.0 μs/ft``).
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

    if phi_sh is None:
        if "LITHOLOGY_CODE" in out.columns:
            shale_vals = phi_nd[out["LITHOLOGY_CODE"] == 65000].dropna()
            if len(shale_vals) >= 20:
                phi_sh = float(np.clip(shale_vals.median(), 0.08, 0.25))
            else:
                phi_sh = 0.15
        else:
            phi_sh = 0.15

    vsh = pd.to_numeric(out.get("VSH"), errors="coerce") if "VSH" in out.columns else pd.Series(0.0, index=out.index)
    phi_e = np.clip(phi_nd - vsh * phi_sh, 0.0, 0.50)

    out["PHI_D"] = phi_d
    out["PHI_S"] = phi_s
    out["PHI_ND"] = phi_nd
    out["PHI_E"] = phi_e
    out.attrs["phi_sh"] = phi_sh
    return out


def flag_net_reservoir(
    df: pd.DataFrame,
    vsh_cutoff: float = 0.40,
    phi_cutoff: float = 0.10,
) -> pd.DataFrame:
    """Apply deterministic clastic net-reservoir cutoffs and flag borehole washouts."""
    out = df.copy()
    vsh = pd.to_numeric(out.get("VSH"), errors="coerce") if "VSH" in out.columns else pd.Series(np.nan, index=out.index)
    phi_e = pd.to_numeric(out.get("PHI_E"), errors="coerce") if "PHI_E" in out.columns else pd.Series(np.nan, index=out.index)
    out["NET_RES_CLASTIC_CUTOFF"] = (vsh <= vsh_cutoff) & (phi_e >= phi_cutoff)

    if "CALI" in out.columns and "BS" in out.columns:
        cali = pd.to_numeric(out["CALI"], errors="coerce")
        bs = pd.to_numeric(out["BS"], errors="coerce")
        out["IS_WASHOUT"] = (cali.notna() & bs.notna() & (cali > bs + 1.5))
    else:
        out["IS_WASHOUT"] = False
    return out


def evaluate_well_petrophysics(
    well_df: pd.DataFrame,
    vsh_cutoff: float = 0.40,
    phi_cutoff: float = 0.10,
) -> pd.DataFrame:
    """Run the full deterministic petrophysical evaluation pipeline for one well."""
    out = clean_log_outliers(well_df)
    out = compute_vsh_gr(out)
    gr_clean = out.attrs.get("gr_clean")
    gr_shale = out.attrs.get("gr_shale")
    out = compute_porosities(out)
    phi_sh = out.attrs.get("phi_sh")
    out = flag_net_reservoir(out, vsh_cutoff=vsh_cutoff, phi_cutoff=phi_cutoff)
    if gr_clean is not None:
        out.attrs["gr_clean"] = gr_clean
    if gr_shale is not None:
        out.attrs["gr_shale"] = gr_shale
    if phi_sh is not None:
        out.attrs["phi_sh"] = phi_sh
    return out


def summarize_group_reservoir(
    well_dfs: dict[str, pd.DataFrame],
    target_groups: list[str],
    step_m: float = 0.152,
) -> pd.DataFrame:
    """Build a multi-well, multi-group reservoir thickness and petrophysical quality summary."""
    rows: list[dict[str, object]] = []
    for well_id, df in well_dfs.items():
        labeled = df[df["LITHOLOGY_CODE"].notna()].copy()
        for grp_name in target_groups:
            sub = labeled[labeled["GROUP"] == grp_name]
            if sub.empty:
                rows.append(
                    {
                        "WELL": well_id,
                        "GROUP": grp_name,
                        "present": False,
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

            gross_pts = len(sub)
            sand_sub = sub[sub["LITHOLOGY_CODE"] == 30000]
            ssh_pts = int(sub["LITHOLOGY_CODE"].isin([30000, 65030]).sum())
            cutoff_pts = int(sub["NET_RES_CLASTIC_CUTOFF"].fillna(False).sum())

            gross_m = gross_pts * step_m
            net_sand_m = len(sand_sub) * step_m
            net_sand_shale_m = ssh_pts * step_m
            cutoff_net_m = cutoff_pts * step_m

            rows.append(
                {
                    "WELL": well_id,
                    "GROUP": grp_name,
                    "present": True,
                    "gross_m": round(gross_m, 1),
                    "net_sand_m": round(net_sand_m, 1),
                    "net_sand_shale_m": round(net_sand_shale_m, 1),
                    "ntg_sand_pct": round(net_sand_m / gross_m * 100.0, 1) if gross_m > 0 else np.nan,
                    "cutoff_net_m": round(cutoff_net_m, 1),
                    "mean_vsh": round(float(sub["VSH"].mean()), 3) if sub["VSH"].notna().any() else np.nan,
                    "sand_mean_vsh": round(float(sand_sub["VSH"].mean()), 3) if len(sand_sub) >= 10 and sand_sub["VSH"].notna().any() else np.nan,
                    "mean_phi_e": round(float(sub["PHI_E"].mean()), 3) if sub["PHI_E"].notna().any() else np.nan,
                    "sand_mean_phi_e": round(float(sand_sub["PHI_E"].mean()), 3) if len(sand_sub) >= 10 and sand_sub["PHI_E"].notna().any() else np.nan,
                    "sand_mean_phi_d": round(float(sand_sub["PHI_D"].mean()), 3) if len(sand_sub) >= 10 and sand_sub["PHI_D"].notna().any() else np.nan,
                    "sand_mean_phi_s": round(float(sand_sub["PHI_S"].mean()), 3) if len(sand_sub) >= 10 and sand_sub["PHI_S"].notna().any() else np.nan,
                    "washout_pct": round(float(sub["IS_WASHOUT"].fillna(False).mean() * 100.0), 1),
                }
            )
    return pd.DataFrame(rows)
