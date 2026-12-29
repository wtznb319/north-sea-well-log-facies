"""Publication-grade well-log QC, composite log, and petrophysical crossplot figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    COVERAGE_CURVES,
    DEFAULT_PHI_CUTOFF,
    DEFAULT_VSH_CUTOFF,
    LITHOLOGY_INFO,
    LITHOLOGY_ORDER,
    MATRIX_PARAMS,
    PHYSICAL_QC_BOUNDS,
    SHOWCASE_DEPTH_RANGE,
    SHOWCASE_WELL,
    configure_matplotlib_style,
)


def _save_if_requested(fig: plt.Figure, save_path: Path | str | None) -> None:
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")


def plot_dataset_qc_overview(
    well_summary: pd.DataFrame,
    all_df: pd.DataFrame,
    highlight_well: str = SHOWCASE_WELL,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 2x2 publication figure summarizing FORCE 2020 dataset QC and distribution."""
    configure_matplotlib_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    fig.subplots_adjust(hspace=0.33, wspace=0.28, top=0.90)
    fig.suptitle(
        "FORCE 2020 挪威北海测井数据集全局质控（QC）与特征概览（118 口井）",
        fontsize=16,
        fontweight="bold",
        y=0.96,
    )

    # ---- Panel (a): Well Spatial Distribution ----
    ax = axes[0, 0]
    valid_xy = well_summary.dropna(subset=["x_loc", "y_loc"]).copy()
    x_km = valid_xy["x_loc"] / 1000.0
    y_km = valid_xy["y_loc"] / 1000.0
    sc = ax.scatter(
        x_km,
        y_km,
        c=valid_xy["avg_core_cov"] * 100.0,
        cmap="viridis",
        vmin=40,
        vmax=100,
        s=55,
        edgecolors="#2C3E50",
        linewidths=0.45,
        alpha=0.9,
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label("核心测井曲线平均覆盖率 (%)", fontsize=9)

    block_15_9 = valid_xy[valid_xy["well_id"].str.startswith("15/9-")]
    if not block_15_9.empty:
        ax.scatter(
            block_15_9["x_loc"] / 1000.0,
            block_15_9["y_loc"] / 1000.0,
            facecolors="none",
            edgecolors="#E74C3C",
            s=125,
            linewidths=1.4,
            zorder=4,
            label="15/9 邻井群",
        )
    star = valid_xy[valid_xy["well_id"] == highlight_well]
    if not star.empty:
        sx = float(star["x_loc"].iloc[0]) / 1000.0
        sy = float(star["y_loc"].iloc[0]) / 1000.0
        ax.scatter(
            [sx],
            [sy],
            marker="*",
            s=270,
            color="#E74C3C",
            edgecolors="black",
            linewidths=0.7,
            zorder=5,
            label=f"示范井 {highlight_well}",
        )
        ax.annotate(
            highlight_well,
            xy=(sx, sy),
            xytext=(-44, -28),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#B03A2E",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85, "edgecolor": "#E74C3C", "lw": 0.6},
            arrowprops={"arrowstyle": "->", "color": "#B03A2E", "lw": 0.9},
        )
    ax.set_title("(a) 118 口井井位空间分布（UTM km）", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_xlabel("X 坐标 (km)")
    ax.set_ylabel("Y 坐标 (km)")
    ax.legend(loc="upper left", fontsize=8.5)

    # ---- Panel (b): Curve Coverage ----
    ax = axes[0, 1]
    curve_names = list(reversed(COVERAGE_CURVES))
    well_cov = []
    sample_cov = []
    for c in curve_names:
        if c in all_df.columns:
            # Well has curve if at least 1 non-null sample exists in well
            w_has = all_df.groupby("WELL", observed=True)[c].apply(lambda s: s.notna().any()).mean() * 100.0
            s_has = float(all_df[c].notna().mean() * 100.0)
        else:
            w_has, s_has = 0.0, 0.0
        well_cov.append(w_has)
        sample_cov.append(s_has)

    y_pos = np.arange(len(curve_names))
    bar_h = 0.37
    ax.barh(y_pos + bar_h / 2, well_cov, height=bar_h, color="#2E86C1", label="井覆盖率 (% of 118 wells)")
    ax.barh(y_pos - bar_h / 2, sample_cov, height=bar_h, color="#F39C12", label="有效采样点覆盖率 (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(curve_names, fontsize=9)
    ax.set_xlim(0, 114)
    ax.set_xlabel("覆盖率 (%)")
    ax.set_title("(b) 主要测井曲线井级与采样点覆盖率对比", fontsize=11.5, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8.5)

    # ---- Panel (c): Lithology Class Distribution (Log Scale) ----
    ax = axes[1, 0]
    vc = all_df["LITHOLOGY_CODE"].value_counts()
    total_n = len(all_df)
    codes_sorted = sorted(LITHOLOGY_INFO.keys(), key=lambda k: int(vc.get(k, 0)))
    labels = [f"{LITHOLOGY_INFO[k]['cn']} ({LITHOLOGY_INFO[k]['short_en']})" for k in codes_sorted]
    counts = [int(vc.get(k, 0)) for k in codes_sorted]
    colors = [LITHOLOGY_INFO[k]["color"] for k in codes_sorted]

    bars = ax.barh(range(len(codes_sorted)), counts, color=colors, edgecolor="#34495E", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_xlim(60, total_n * 8.0)
    ax.set_yticks(range(len(codes_sorted)))
    ax.set_yticklabels(labels, fontsize=8.8)
    for bar, cnt in zip(bars, counts):
        pct = cnt / total_n * 100.0
        pct_txt = f"{pct:.2f}%" if pct < 0.1 else f"{pct:.1f}%"
        ax.text(
            cnt * 1.15,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} ({pct_txt})",
            va="center",
            fontsize=7.8,
            color="#2C3E50",
        )
    ax.set_xlabel("采样点数量（对数坐标，总计 {:,} 点）".format(total_n))
    ax.set_title("(c) 12 类岩相样本不均衡分布", fontsize=11.5, fontweight="bold", pad=8)

    # ---- Panel (d): Physical Out-of-Bounds QC Summary ----
    ax = axes[1, 1]
    qc_curves = list(reversed(PHYSICAL_QC_BOUNDS.keys()))
    oob_rates = []
    oob_labels = []
    for c in qc_curves:
        low, high = PHYSICAL_QC_BOUNDS[c]
        if c in all_df.columns:
            s = all_df[c].dropna()
            oob_cnt = int(((s < low) | (s > high)).sum())
            rate = oob_cnt / len(s) * 100.0 if len(s) else 0.0
        else:
            oob_cnt, rate = 0, 0.0
        oob_rates.append(rate)
        oob_labels.append(f"{oob_cnt:,} ({rate:.3f}%)")

    bar_colors = ["#E74C3C" if r > 0.2 else "#27AE60" if r < 0.01 else "#E67E22" for r in oob_rates]
    bars_d = ax.barh(range(len(qc_curves)), oob_rates, color=bar_colors, edgecolor="#34495E", linewidth=0.5)
    max_rate = max(oob_rates) if oob_rates else 1.0
    ax.set_xlim(0, max(max_rate * 1.48, 0.5))
    ax.set_yticks(range(len(qc_curves)))
    ax.set_yticklabels(
        [f"{c} [{PHYSICAL_QC_BOUNDS[c][0]:g}, {PHYSICAL_QC_BOUNDS[c][1]:g}]" for c in qc_curves],
        fontsize=8.6,
    )
    for bar, txt in zip(bars_d, oob_labels):
        ax.text(
            bar.get_width() + max(max_rate * 0.02, 0.01),
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.0,
            color="#2C3E50",
        )
    ax.set_xlabel("超出物理合理范围的采样点占比 (%)")
    ax.set_title("(d) 核心测井曲线物理异常值质控（QC）", fontsize=11.5, fontweight="bold", pad=8)

    _save_if_requested(fig, save_path)
    return fig


def _style_top_axis(ax: plt.Axes, label: str, color: str, offset_pt: float, xlim: tuple[float, float], ticks=None) -> plt.Axes:
    """Create a clean top-positioned twin x-axis stacked vertically above a track."""
    twin = ax.twiny()
    twin.spines["top"].set_position(("outward", offset_pt))
    twin.spines["top"].set_edgecolor(color)
    twin.spines["top"].set_linewidth(1.1)
    twin.spines["bottom"].set_visible(False)
    twin.spines["left"].set_visible(False)
    twin.spines["right"].set_visible(False)
    twin.set_xlim(*xlim)
    if ticks is not None:
        twin.set_xticks(ticks)
    twin.tick_params(axis="x", colors=color, labelsize=7.5, pad=2, length=3)
    twin.set_xlabel(label, color=color, fontsize=8.5, fontweight="bold", labelpad=3)
    twin.grid(False)
    return twin


def plot_single_well_composite(
    well_df: pd.DataFrame,
    well_id: str,
    group_tops: pd.DataFrame | None = None,
    depth_range: tuple[float, float] | None = None,
    title_suffix: str = "",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot an industry-standard 6-track composite well log with lithofacies and NPD groups."""
    configure_matplotlib_style()
    df = well_df.sort_values("DEPTH_MD").copy()
    if depth_range is not None:
        df = df[(df["DEPTH_MD"] >= depth_range[0]) & (df["DEPTH_MD"] <= depth_range[1])].copy()
    df = df.dropna(subset=["DEPTH_MD"]).reset_index(drop=True)

    d_min = float(df["DEPTH_MD"].min())
    d_max = float(df["DEPTH_MD"].max())
    depth = df["DEPTH_MD"].to_numpy(dtype=float)

    fig, axes = plt.subplots(
        1,
        6,
        figsize=(16.2, 11.8),
        sharey=True,
        gridspec_kw={"width_ratios": [1.25, 1.18, 1.32, 1.22, 0.55, 0.88], "wspace": 0.16},
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.81, bottom=0.10)

    title = f"单井综合测井柱状图：{well_id}"
    if title_suffix:
        title += f" — {title_suffix}"
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.965)

    # Track 1: GR + CALI (+ BS)
    ax1 = axes[0]
    ax1.set_xlim(0, 150)
    ax1.set_xticks([0, 50, 100, 150])
    ax1.tick_params(axis="x", colors="#1E8449", labelsize=7.5)
    ax1.xaxis.set_label_position("top")
    ax1.xaxis.tick_top()
    ax1.set_xlabel("GR (API)", color="#1E8449", fontsize=8.5, fontweight="bold", labelpad=3)
    ax1.spines["top"].set_edgecolor("#1E8449")
    ax1.spines["top"].set_linewidth(1.1)

    if "GR" in df.columns:
        gr = df["GR"].to_numpy(dtype=float)
        ax1.plot(gr, depth, color="#1E8449", lw=0.75)
        ax1.fill_betweenx(depth, gr, 75.0, where=(gr <= 75.0), color="#F9E79F", alpha=0.55, interpolate=True)
        ax1.fill_betweenx(depth, 75.0, gr, where=(gr > 75.0), color="#BDC3C7", alpha=0.50, interpolate=True)
    if "CALI" in df.columns:
        ax1_c = _style_top_axis(ax1, "CALI (in)", "#1C2833", 28, (6, 24), [6, 12, 18, 24])
        cali = df["CALI"].to_numpy(dtype=float)
        ax1_c.plot(cali, depth, color="#1C2833", lw=0.65, ls="--", alpha=0.85)
        if "BS" in df.columns and df["BS"].notna().any():
            bs = df["BS"].to_numpy(dtype=float)
            ax1_c.plot(bs, depth, color="#7F8C8D", lw=0.6, ls=":", alpha=0.9)
            ax1_c.fill_betweenx(
                depth, bs, cali, where=(cali > bs + 1.5), color="#F5B7B1", alpha=0.45, interpolate=True
            )
    ax1.set_ylabel("测深 MD (m)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(d_max, d_min)

    # Track 2: Resistivity (log scale)
    ax2 = axes[1]
    res_ticks = [0.2, 2, 20, 200, 2000]
    res_labels = ["0.2", "2", "20", "200", "2000"]
    ax2.set_xscale("log")
    ax2.set_xlim(0.2, 2000)
    ax2.set_xticks(res_ticks)
    ax2.set_xticklabels(res_labels)
    ax2.tick_params(axis="x", colors="#C0392B", labelsize=6.9)
    ax2.xaxis.set_label_position("top")
    ax2.xaxis.tick_top()
    ax2.set_xlabel("RDEP (ohm·m)", color="#C0392B", fontsize=8.5, fontweight="bold", labelpad=3)
    ax2.spines["top"].set_edgecolor("#C0392B")
    ax2.spines["top"].set_linewidth(1.1)
    if "RDEP" in df.columns:
        rdep = np.where(df["RDEP"] > 0, df["RDEP"], np.nan)
        ax2.plot(rdep, depth, color="#C0392B", lw=0.75)
    if "RMED" in df.columns and df["RMED"].notna().any():
        ax2_m = _style_top_axis(ax2, "RMED (ohm·m)", "#2471A3", 28, (0.2, 2000))
        ax2_m.set_xscale("log")
        ax2_m.set_xlim(0.2, 2000)
        ax2_m.set_xticks(res_ticks)
        ax2_m.set_xticklabels(res_labels)
        ax2_m.tick_params(axis="x", colors="#2471A3", labelsize=6.9)
        rmed = np.where(df["RMED"] > 0, df["RMED"], np.nan)
        ax2_m.plot(rmed, depth, color="#2471A3", lw=0.65, ls="--", alpha=0.85)
    ax2.grid(True, which="both", axis="x", alpha=0.22)

    # Track 3: RHOB & NPHI with authentic crossover shading
    ax3 = axes[2]
    ax3.set_xlim(1.95, 2.95)
    ax3.set_xticks([2.0, 2.25, 2.5, 2.75])
    ax3.tick_params(axis="x", colors="#CB4335", labelsize=7.1)
    ax3.xaxis.set_label_position("top")
    ax3.xaxis.tick_top()
    ax3.set_xlabel("RHOB (g/cm³)", color="#CB4335", fontsize=8.5, fontweight="bold", labelpad=3)
    ax3.spines["top"].set_edgecolor("#CB4335")
    ax3.spines["top"].set_linewidth(1.1)

    if "RHOB" in df.columns:
        rhob = df["RHOB"].to_numpy(dtype=float)
        ax3.plot(rhob, depth, color="#CB4335", lw=0.75)
    else:
        rhob = np.full_like(depth, np.nan)

    if "NPHI" in df.columns and df["NPHI"].notna().any():
        ax3_n = _style_top_axis(ax3, "NPHI (v/v)", "#2471A3", 28, (0.45, -0.15), [0.4, 0.25, 0.1, -0.05])
        ax3_n.tick_params(axis="x", colors="#2471A3", labelsize=7.1)
        nphi = df["NPHI"].to_numpy(dtype=float)
        ax3_n.plot(nphi, depth, color="#2471A3", lw=0.7, ls="--", alpha=0.9)
        # Map NPHI onto RHOB axis coordinates for true sandstone/gas crossover shading
        nphi_scaled = 2.95 - (nphi - (-0.15)) / 0.60 * 1.00
        both_ok = np.isfinite(rhob) & np.isfinite(nphi_scaled)
        ax3.fill_betweenx(
            depth,
            rhob,
            nphi_scaled,
            where=(both_ok & (rhob < nphi_scaled)),
            color="#F7DC6F",
            alpha=0.55,
            interpolate=True,
        )
        ax3.fill_betweenx(
            depth,
            nphi_scaled,
            rhob,
            where=(both_ok & (rhob > nphi_scaled)),
            color="#D5DBDB",
            alpha=0.45,
            interpolate=True,
        )

    # Track 4: DTC & PEF
    ax4 = axes[3]
    ax4.set_xlim(140, 40)
    ax4.set_xticks([140, 110, 80, 50])
    ax4.tick_params(axis="x", colors="#7D3C98", labelsize=7.1)
    ax4.xaxis.set_label_position("top")
    ax4.xaxis.tick_top()
    ax4.set_xlabel("DTC (μs/ft)", color="#7D3C98", fontsize=8.5, fontweight="bold", labelpad=3)
    ax4.spines["top"].set_edgecolor("#7D3C98")
    ax4.spines["top"].set_linewidth(1.1)
    if "DTC" in df.columns:
        ax4.plot(df["DTC"].to_numpy(dtype=float), depth, color="#7D3C98", lw=0.75)
    if "PEF" in df.columns and df["PEF"].notna().any():
        ax4_p = _style_top_axis(ax4, "PEF (b/e)", "#D35400", 28, (0, 10), [0, 2.5, 5, 7.5, 10])
        ax4_p.tick_params(axis="x", colors="#D35400", labelsize=7.1)
        ax4_p.plot(df["PEF"].to_numpy(dtype=float), depth, color="#D35400", lw=0.65, ls="--", alpha=0.85)

    # Track 5: Lithofacies Ribbon
    ax5 = axes[4]
    ax5.set_xlim(0, 1)
    ax5.set_xticks([])
    ax5.xaxis.set_label_position("top")
    ax5.set_xlabel("岩相\nLithofacies", fontsize=8.5, fontweight="bold", labelpad=6)
    ax5.grid(False)
    n_grid = 1800
    grid_depths = np.linspace(d_min, d_max, n_grid)
    rgb_img = np.ones((n_grid, 1, 3), dtype=float)
    present_codes: set[int] = set()
    if "LITHOLOGY_CODE" in df.columns and df["LITHOLOGY_CODE"].notna().any():
        codes_raw = df["LITHOLOGY_CODE"].to_numpy(dtype=float)
        idx = np.searchsorted(depth, grid_depths, side="left")
        idx = np.clip(idx, 0, len(depth) - 1)
        sampled_codes = codes_raw[idx]
        for row_i, code_val in enumerate(sampled_codes):
            if np.isfinite(code_val):
                c_int = int(round(code_val))
                info = LITHOLOGY_INFO.get(c_int)
                if info:
                    rgb_img[row_i, 0, :] = mcolors.to_rgb(info["color"])
                    present_codes.add(c_int)
    ax5.imshow(rgb_img, aspect="auto", extent=[0, 1, d_max, d_min], interpolation="nearest")

    # Track 6: Stratigraphic Group Column + Horizontal Tops Across Tracks
    ax6 = axes[5]
    ax6.set_xlim(0, 1)
    ax6.set_xticks([])
    ax6.xaxis.set_label_position("top")
    ax6.set_xlabel("地层群\nNPD Group", fontsize=8.5, fontweight="bold", labelpad=6)
    ax6.grid(False)

    pastel_palette = ["#EBF5FB", "#FEF9E7", "#E8F8F5", "#F5EEF8", "#FDEDEC", "#EAEDED", "#FDF2E9"]
    if group_tops is not None and not group_tops.empty:
        wt = group_tops[group_tops["WELL"] == well_id].dropna(subset=["MD"]).sort_values("MD").copy()
        wt = wt.drop_duplicates(subset=["MD"], keep="last").reset_index(drop=True)
        # Keep intervals intersecting [d_min, d_max]
        intervals = []
        for i in range(len(wt)):
            top_md = float(wt.loc[i, "MD"])
            bot_md = float(wt.loc[i + 1, "MD"]) if i + 1 < len(wt) else max(d_max, top_md)
            gname = str(wt.loc[i, "GROUP_NAME"]).replace(" GP.", "").replace("GP.", "").strip()
            lo = max(top_md, d_min)
            hi = min(bot_md, d_max)
            if hi > lo:
                intervals.append((lo, hi, gname, top_md))

        for k, (lo, hi, gname, top_md) in enumerate(intervals):
            ax6.axhspan(lo, hi, facecolor=pastel_palette[k % len(pastel_palette)], edgecolor="#5D6D7E", lw=0.7)
            span_frac = (hi - lo) / max(d_max - d_min, 1.0)
            if span_frac >= 0.035:
                font_sz = 7.4 if span_frac >= 0.09 else 6.4
                ax6.text(
                    0.5,
                    (lo + hi) / 2.0,
                    gname,
                    ha="center",
                    va="center",
                    fontsize=font_sz,
                    fontweight="bold",
                    color="#1B2631",
                    rotation=0 if span_frac >= 0.08 else 0,
                )
            if d_min <= top_md <= d_max:
                for ax_t in axes[:5]:
                    ax_t.axhline(top_md, color="#2C3E50", lw=0.8, ls="--", alpha=0.65)
                ax6.axhline(top_md, color="#2C3E50", lw=0.9, ls="-", alpha=0.85)

    # Bottom shared legend for lithofacies present in this well/interval
    legend_codes = [c for c in LITHOLOGY_ORDER if c in present_codes]
    patches = [
        mpatches.Patch(
            facecolor=LITHOLOGY_INFO[c]["color"],
            edgecolor="#34495E",
            linewidth=0.5,
            label=f"{LITHOLOGY_INFO[c]['cn']} ({LITHOLOGY_INFO[c]['short_en']})",
        )
        for c in legend_codes
    ]
    if patches:
        fig.legend(
            handles=patches,
            loc="lower center",
            bbox_to_anchor=(0.52, 0.015),
            ncol=min(len(patches), 5),
            fontsize=8.8,
            title="人工标定岩相图例（阴影：GR<75 黄=低伽马段；密度-中子 黄=低密度交会/含气特征，灰=泥岩分离）",
            title_fontsize=9.0,
        )

    for a in axes[1:]:
        a.tick_params(axis="y", left=False)

    _save_if_requested(fig, save_path)
    return fig


def plot_petrophysical_crossplots(
    all_df: pd.DataFrame,
    save_path: Path | str | None = None,
    max_points: int = 18000,
    random_state: int = 42,
) -> plt.Figure:
    """Create a 1x3 petrophysical crossplot panel (NPHI-RHOB, GR-DTC, PEF-RHOB)."""
    configure_matplotlib_style()

    major_codes = [65000, 30000, 65030, 70000, 80000, 70032, 74000, 88000]
    sub = all_df[all_df["LITHOLOGY_CODE"].isin(major_codes)].copy()
    sub = sub[
        sub["RHOB"].between(1.6, 3.1)
        & sub["NPHI"].between(-0.08, 0.65)
        & sub["GR"].between(0.0, 220.0)
        & sub["DTC"].between(35.0, 175.0)
    ].copy()

    # Stratified subsample preserving rarer carbonates/evaporites for visual clarity
    rng = np.random.default_rng(random_state)
    chunks = []
    cap_per_class = {
        65000: 4200,
        30000: 3600,
        65030: 2600,
        70000: 2400,
        80000: 1800,
        70032: 1400,
        74000: 1000,
        88000: 1000,
    }
    for code in major_codes:
        g = sub[sub["LITHOLOGY_CODE"] == code]
        cap = min(cap_per_class.get(code, 1500), len(g))
        if cap > 0:
            idx = rng.choice(g.index.to_numpy(), size=cap, replace=False)
            chunks.append(g.loc[idx])
    plot_df = pd.concat(chunks, ignore_index=True)
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(n=max_points, random_state=random_state)

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 6.2))
    fig.subplots_adjust(wspace=0.25, bottom=0.21, top=0.84)
    fig.suptitle(
        "FORCE 2020 主要岩相经典岩石物理交会图特征（分层抽样，已剔除物理异常点）",
        fontsize=15,
        fontweight="bold",
        y=0.95,
    )

    # Plot rarer classes on top so they remain visible over Shale
    draw_order = [65000, 65030, 30000, 80000, 70000, 70032, 74000, 88000]

    # ---- Panel 1: NPHI vs RHOB (inverted Y) ----
    ax = axes[0]
    for code in draw_order:
        g = plot_df[plot_df["LITHOLOGY_CODE"] == code]
        if g.empty:
            continue
        ax.scatter(
            g["NPHI"],
            g["RHOB"],
            s=8,
            alpha=0.45,
            color=LITHOLOGY_INFO[code]["color"],
            edgecolors="none",
            rasterized=True,
        )
    # Theoretical clean matrix porosity lines (fluid density = 1.0 g/cm3)
    phi = np.linspace(0.0, 0.40, 5)  # 0%, 10%, 20%, 30%, 40%
    for m_name, mp in MATRIX_PARAMS.items():
        rho_ma = float(mp["rho_ma"])
        phi_n_ma = float(mp["phi_n_ma"])
        rho_b = rho_ma * (1.0 - phi) + 1.0 * phi
        nphi_line = phi_n_ma * (1.0 - phi) + 1.0 * phi
        ax.plot(nphi_line, rho_b, color=str(mp["color"]), ls=str(mp["ls"]), lw=1.7, label=m_name, zorder=5)
        ax.scatter(nphi_line[:4], rho_b[:4], color=str(mp["color"]), s=18, zorder=6)
    ax.set_xlim(-0.05, 0.60)
    ax.set_ylim(3.00, 1.80)
    ax.set_xlabel("中子孔隙度 NPHI (v/v)", fontsize=10)
    ax.set_ylabel("体积密度 RHOB (g/cm³)", fontsize=10)
    ax.set_title("(a) 中子–密度交会图（含骨架孔隙度参考线）", fontsize=11.5, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=8.0)

    # ---- Panel 2: GR vs DTC ----
    ax = axes[1]
    for code in draw_order:
        g = plot_df[plot_df["LITHOLOGY_CODE"] == code]
        if g.empty:
            continue
        ax.scatter(
            g["GR"],
            g["DTC"],
            s=8,
            alpha=0.45,
            color=LITHOLOGY_INFO[code]["color"],
            edgecolors="none",
            rasterized=True,
        )
    ax.set_xlim(0, 180)
    ax.set_ylim(40, 160)
    ax.set_xlabel("自然伽马 GR (API)", fontsize=10)
    ax.set_ylabel("声波时差 DTC (μs/ft)", fontsize=10)
    ax.set_title("(b) 自然伽马–声波时差交会图", fontsize=11.5, fontweight="bold", pad=8)

    # ---- Panel 3: PEF vs RHOB (inverted Y) ----
    ax = axes[2]
    pef_df = plot_df[plot_df["PEF"].between(0.8, 8.5)].copy()
    for code in draw_order:
        g = pef_df[pef_df["LITHOLOGY_CODE"] == code]
        if g.empty:
            continue
        ax.scatter(
            g["PEF"],
            g["RHOB"],
            s=8,
            alpha=0.45,
            color=LITHOLOGY_INFO[code]["color"],
            edgecolors="none",
            rasterized=True,
        )
    pef_refs = [
        ("石英 1.81", 1.81, "#B7950B"),
        ("白云石 3.14", 3.14, "#7D3C98"),
        ("石盐 4.65", 4.65, "#CB4335"),
        ("方解石 5.08", 5.08, "#1F618D"),
    ]
    for ref_label, ref_x, ref_c in pef_refs:
        ax.axvline(ref_x, color=ref_c, ls=":", lw=1.35, alpha=0.9)
        ax.text(
            ref_x + 0.08,
            1.86,
            ref_label,
            color=ref_c,
            fontsize=7.7,
            fontweight="bold",
            rotation=90,
            va="top",
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.2},
        )
    ax.set_xlim(1.0, 7.5)
    ax.set_ylim(3.00, 1.80)
    ax.set_xlabel("光电吸收指数 PEF (b/e)", fontsize=10)
    ax.set_ylabel("体积密度 RHOB (g/cm³)", fontsize=10)
    ax.set_title("(c) 光电吸收–体积密度交会图（含矿物参考线）", fontsize=11.5, fontweight="bold", pad=8)

    # Shared lithology legend below panels
    handles = [
        mpatches.Patch(
            facecolor=LITHOLOGY_INFO[c]["color"],
            edgecolor="#34495E",
            linewidth=0.5,
            label=f"{LITHOLOGY_INFO[c]['cn']} ({LITHOLOGY_INFO[c]['short_en']})",
        )
        for c in major_codes
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.02),
        ncol=4,
        fontsize=9.2,
    )

    _save_if_requested(fig, save_path)
    return fig


def plot_petrophysics_log(
    well_df: pd.DataFrame,
    well_id: str,
    group_tops: pd.DataFrame | None = None,
    depth_range: tuple[float, float] = SHOWCASE_DEPTH_RANGE,
    vsh_cutoff: float = DEFAULT_VSH_CUTOFF,
    phi_cutoff: float = DEFAULT_PHI_CUTOFF,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot a 5-track petrophysical evaluation log highlighting the carbonate cutoff pitfall."""
    configure_matplotlib_style()
    df = well_df.sort_values("DEPTH_MD").copy()
    df = df[(df["DEPTH_MD"] >= depth_range[0]) & (df["DEPTH_MD"] <= depth_range[1])].copy()
    df = df.dropna(subset=["DEPTH_MD"]).reset_index(drop=True)

    d_min = float(df["DEPTH_MD"].min())
    d_max = float(df["DEPTH_MD"].max())
    depth = df["DEPTH_MD"].to_numpy(dtype=float)

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(15.5, 11.4),
        sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.15, 1.35, 0.90, 0.90], "wspace": 0.18},
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.11)
    fig.suptitle(
        f"单井岩石物理评价与传统截止值陷阱：{well_id} ({d_min:.0f}–{d_max:.0f} m)",
        fontsize=15,
        fontweight="bold",
        y=0.955,
    )

    # Track 1: GR
    ax1 = axes[0]
    ax1.set_xlim(0, 150)
    ax1.set_xticks([0, 50, 100, 150])
    ax1.xaxis.set_label_position("top")
    ax1.xaxis.tick_top()
    ax1.set_xlabel("GR (API)", color="#1E8449", fontsize=9, fontweight="bold", labelpad=5)
    ax1.tick_params(axis="x", colors="#1E8449", labelsize=7.5)
    gr = df["GR"].to_numpy(dtype=float)
    ax1.plot(gr, depth, color="#1E8449", lw=0.75)
    ax1.fill_betweenx(depth, gr, 75.0, where=(gr <= 75.0), color="#F9E79F", alpha=0.55, interpolate=True)
    ax1.fill_betweenx(depth, 75.0, gr, where=(gr > 75.0), color="#BDC3C7", alpha=0.45, interpolate=True)
    ax1.set_ylabel("测深 MD (m)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(d_max, d_min)

    # Track 2: Shale Volume Vsh
    ax2 = axes[1]
    ax2.set_xlim(0.0, 1.0)
    ax2.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.xaxis.set_label_position("top")
    ax2.xaxis.tick_top()
    ax2.set_xlabel("泥质含量 Vsh (v/v)", color="#6E4B1F", fontsize=9, fontweight="bold", labelpad=5)
    ax2.tick_params(axis="x", colors="#6E4B1F", labelsize=7.5)
    vsh_lin = df["VSH_LIN"].to_numpy(dtype=float)
    vsh = df["VSH"].to_numpy(dtype=float)
    ax2.plot(vsh_lin, depth, color="#7F8C8D", lw=0.65, ls="--", label="Vsh_Linear", alpha=0.8)
    ax2.plot(vsh, depth, color="#784212", lw=0.85, label="Vsh_Larionov")
    ax2.axvline(vsh_cutoff, color="#C0392B", lw=1.1, ls=":", label=f"截止值 {vsh_cutoff:.2f}")
    ax2.fill_betweenx(depth, 0.0, vsh, where=(vsh <= vsh_cutoff), color="#F9E79F", alpha=0.55, interpolate=True)
    ax2.fill_betweenx(depth, vsh_cutoff, vsh, where=(vsh > vsh_cutoff), color="#BFC9CA", alpha=0.45, interpolate=True)
    ax2.legend(loc="lower right", fontsize=7.0)

    # Track 3: Porosity
    ax3 = axes[2]
    ax3.set_xlim(0.0, 0.45)
    ax3.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax3.xaxis.set_label_position("top")
    ax3.xaxis.tick_top()
    ax3.set_xlabel("孔隙度 φ (v/v)", color="#1F618D", fontsize=9, fontweight="bold", labelpad=5)
    ax3.tick_params(axis="x", colors="#1F618D", labelsize=7.5)
    phi_d = df["PHI_D"].to_numpy(dtype=float)
    phi_s = df["PHI_S"].to_numpy(dtype=float)
    phi_e = df["PHI_E"].to_numpy(dtype=float)
    cand_col = (
        "CANDIDATE_RES_CUTOFF"
        if "CANDIDATE_RES_CUTOFF" in df.columns
        else "NET_RES_CLASTIC_CUTOFF"
    )
    net_flag = df[cand_col].fillna(False).to_numpy(dtype=bool)
    ax3.plot(phi_d, depth, color="#CB4335", lw=0.55, alpha=0.75, label="φD (密度)")
    ax3.plot(phi_s, depth, color="#7D3C98", lw=0.55, ls=":", alpha=0.8, label="φS (声波)")
    ax3.plot(phi_e, depth, color="#1F618D", lw=0.95, label="φe (有效)")
    ax3.axvline(phi_cutoff, color="#C0392B", lw=1.1, ls=":", label=f"截止值 {phi_cutoff:.2f}")
    ax3.fill_betweenx(depth, 0.0, phi_e, where=net_flag, color="#85C1E9", alpha=0.55, interpolate=False)
    ax3.legend(loc="lower right", fontsize=7.0)

    # Track 4: Expert Lithofacies vs Cutoff Net Flag side-by-side
    ax4 = axes[3]
    ax4.set_xlim(0, 2)
    ax4.set_xticks([0.5, 1.5])
    ax4.set_xticklabels(["人工岩相", "候选储层截止值"], fontsize=7.2, fontweight="bold")
    ax4.xaxis.set_label_position("top")
    ax4.xaxis.tick_top()
    ax4.set_xlabel("岩相 vs 传统截止值", fontsize=8.8, fontweight="bold", labelpad=5)
    ax4.grid(False)

    n_grid = 1800
    grid_depths = np.linspace(d_min, d_max, n_grid)
    idx = np.clip(np.searchsorted(depth, grid_depths, side="left"), 0, len(depth) - 1)
    rgb_img = np.ones((n_grid, 2, 3), dtype=float)
    present_codes: set[int] = set()
    codes_raw = df["LITHOLOGY_CODE"].to_numpy(dtype=float)
    sampled_codes = codes_raw[idx]
    sampled_net = net_flag[idx]
    for r in range(n_grid):
        cv = sampled_codes[r]
        if np.isfinite(cv):
            ci = int(round(cv))
            if ci in LITHOLOGY_INFO:
                rgb_img[r, 0, :] = mcolors.to_rgb(LITHOLOGY_INFO[ci]["color"])
                present_codes.add(ci)
        rgb_img[r, 1, :] = mcolors.to_rgb("#27AE60") if sampled_net[r] else mcolors.to_rgb("#F2F3F4")
    ax4.imshow(rgb_img, aspect="auto", extent=[0, 2, d_max, d_min], interpolation="nearest")
    ax4.axvline(1.0, color="#2C3E50", lw=0.8)

    # Highlight SHETLAND false-positive carbonate trap if present
    if group_tops is not None:
        wt = group_tops[group_tops["WELL"] == well_id].sort_values("MD").reset_index(drop=True)
        sh_rows = wt[wt["GROUP_NAME"] == "SHETLAND GP."]
        if not sh_rows.empty:
            s_top = float(sh_rows.iloc[0]["MD"])
            below = wt[wt["MD"] > s_top]
            s_bot = float(below.iloc[0]["MD"]) if not below.empty else d_max
            if s_bot > d_min and s_top < d_max:
                y_mid = (max(s_top, d_min) + min(s_bot, d_max)) / 2.0
                ax4.annotate(
                    "白垩/灰岩段\n易触发假阳性!",
                    xy=(1.5, y_mid),
                    xytext=(1.0, y_mid - 70),
                    ha="center",
                    fontsize=6.8,
                    fontweight="bold",
                    color="#922B21",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.88, "edgecolor": "#C0392B", "lw": 0.7},
                    arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 0.9},
                )

    # Track 5: NPD Group
    ax5 = axes[4]
    ax5.set_xlim(0, 1)
    ax5.set_xticks([])
    ax5.xaxis.set_label_position("top")
    ax5.set_xlabel("地层群\nNPD Group", fontsize=8.8, fontweight="bold", labelpad=5)
    ax5.grid(False)
    pastel = ["#EBF5FB", "#FEF9E7", "#E8F8F5", "#F5EEF8", "#FDEDEC", "#EAEDED"]
    if group_tops is not None:
        wt = (
            group_tops[group_tops["WELL"] == well_id]
            .dropna(subset=["MD"])
            .sort_values("MD")
            .drop_duplicates(subset=["MD"], keep="last")
            .reset_index(drop=True)
        )
        k = 0
        for i in range(len(wt)):
            t_md = float(wt.loc[i, "MD"])
            b_md = float(wt.loc[i + 1, "MD"]) if i + 1 < len(wt) else max(d_max, t_md)
            lo, hi = max(t_md, d_min), min(b_md, d_max)
            if hi > lo:
                gname = str(wt.loc[i, "GROUP_NAME"]).replace(" GP.", "").strip()
                ax5.axhspan(lo, hi, facecolor=pastel[k % len(pastel)], edgecolor="#5D6D7E", lw=0.7)
                if (hi - lo) / max(d_max - d_min, 1.0) >= 0.032:
                    ax5.text(0.5, (lo + hi) / 2.0, gname, ha="center", va="center", fontsize=7.0, fontweight="bold", color="#1B2631")
                if d_min <= t_md <= d_max:
                    for ax_t in axes[:4]:
                        ax_t.axhline(t_md, color="#2C3E50", lw=0.75, ls="--", alpha=0.6)
                k += 1

    for a in axes[1:]:
        a.tick_params(axis="y", left=False)

    # Bottom shared legend
    legend_codes = [c for c in LITHOLOGY_ORDER if c in present_codes]
    patches = [
        mpatches.Patch(
            facecolor=LITHOLOGY_INFO[c]["color"],
            edgecolor="#34495E",
            linewidth=0.5,
            label=f"{LITHOLOGY_INFO[c]['cn']}",
        )
        for c in legend_codes
    ]
    patches.append(
        mpatches.Patch(
            facecolor="#27AE60",
            edgecolor="#1E8449",
            linewidth=0.5,
            label=f"候选储层物性筛选 (Vsh≤{vsh_cutoff:.2f} & φe≥{phi_cutoff:.2f})",
        )
    )
    fig.legend(
        handles=patches,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.018),
        ncol=min(len(patches), 5),
        fontsize=8.6,
    )

    _save_if_requested(fig, save_path)
    return fig


def plot_multi_well_correlation(
    well_dfs: dict[str, pd.DataFrame],
    well_order: list[str],
    group_tops: pd.DataFrame,
    well_summary: pd.DataFrame,
    datum_group: str = "SHETLAND GP.",
    rel_depth_window: tuple[float, float] = (-420.0, 880.0),
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a flattened multi-well stratigraphic correlation panel with transect inset map."""
    configure_matplotlib_style()

    fig = plt.figure(figsize=(17.8, 10.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[5.3, 1.45], wspace=0.14)
    ax = fig.add_subplot(gs[0, 0])
    ax_map = fig.add_subplot(gs[0, 1])
    fig.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.13)
    fig.suptitle(
        f"Block 15/9 多井连井地层与砂体对比剖面（拉平基准：{datum_group} Top）",
        fontsize=15.5,
        fontweight="bold",
        y=0.955,
    )

    # Extract datum MD and group tops per well
    datum_md: dict[str, float] = {}
    tops_by_well: dict[str, dict[str, float]] = {}
    for wid in well_order:
        wt = group_tops[group_tops["WELL"] == wid].sort_values("MD")
        dmap = {str(r["GROUP_NAME"]): float(r["MD"]) for _, r in wt.iterrows()}
        tops_by_well[wid] = dmap
        datum_md[wid] = dmap[datum_group]

    # Geometry of evenly spaced well slots
    spacing = 1.48
    gr_left_off, gr_right_off = -0.36, 0.08
    lith_left_off, lith_right_off = 0.10, 0.30
    x_centers = [i * spacing for i in range(len(well_order))]

    # Inter-well UTM distances
    coords = well_summary.set_index("well_id")[["x_loc", "y_loc"]]
    dists_km = []
    for i in range(len(well_order) - 1):
        w1, w2 = well_order[i], well_order[i + 1]
        dx = (float(coords.loc[w2, "x_loc"]) - float(coords.loc[w1, "x_loc"])) / 1000.0
        dy = (float(coords.loc[w2, "y_loc"]) - float(coords.loc[w1, "y_loc"])) / 1000.0
        dists_km.append(float(np.hypot(dx, dy)))

    corr_groups = [
        ("ROGALAND GP.", "#FDEBD0", "#CA6F1E"),
        ("SHETLAND GP.", "#D6EAF8", "#2471A3"),
        ("CROMER KNOLL GP.", "#D1F2EB", "#148F77"),
        ("VIKING GP.", "#E5E8E8", "#566573"),
        ("VESTLAND GP.", "#FADBD8", "#A93226"),
    ]
    present_codes: set[int] = set()
    rel_min, rel_max = rel_depth_window

    # Helper: bottom of a stratigraphic group relative to datum
    def _group_interval_rel(wid: str, gname: str) -> tuple[float, float] | None:
        dmap = tops_by_well[wid]
        if gname not in dmap:
            return None
        top_abs = dmap[gname]
        # Next deeper top among known tops in that well
        deeper = [v for k, v in dmap.items() if v > top_abs]
        bot_abs = min(deeper) if deeper else float(well_dfs[wid]["DEPTH_MD"].max())
        return top_abs - datum_md[wid], bot_abs - datum_md[wid]

    # 1) Draw translucent correlation polygons between adjacent wells
    for i in range(len(well_order) - 1):
        w1, w2 = well_order[i], well_order[i + 1]
        x1 = x_centers[i] + lith_right_off
        x2 = x_centers[i + 1] + lith_left_off - (lith_left_off - gr_left_off)
        for gname, fill_c, line_c in corr_groups:
            iv1 = _group_interval_rel(w1, gname)
            iv2 = _group_interval_rel(w2, gname)
            if iv1 is not None and iv2 is not None:
                t1, b1 = iv1
                t2, b2 = iv2
                poly_y = [t1, t2, b2, b1]
                poly_x = [x1, x2, x2, x1]
                ax.fill(poly_x, poly_y, facecolor=fill_c, alpha=0.45, edgecolor="none", zorder=1)
                ax.plot([x1, x2], [t1, t2], color=line_c, lw=1.1, ls="--", alpha=0.85, zorder=2)
                if gname == "VESTLAND GP.":
                    ax.plot([x1, x2], [b1, b2], color=line_c, lw=0.8, ls=":", alpha=0.7, zorder=2)
            elif gname == "VESTLAND GP.":
                # Pinch-out / erosion wedge toward 15/9-15
                if iv1 is not None and iv2 is None:
                    t1, b1 = iv1
                    x_mid = (x1 + x2) / 2.0
                    y_pinch = tops_by_well[w2].get("HEGRE GP.", tops_by_well[w2]["VIKING GP."] + 60.0) - datum_md[w2]
                    ax.fill([x1, x_mid, x1], [t1, y_pinch, b1], facecolor=fill_c, alpha=0.40, edgecolor=line_c, lw=0.9, ls="--", zorder=1)
                elif iv1 is None and iv2 is not None:
                    t2, b2 = iv2
                    x_mid = (x1 + x2) / 2.0
                    y_pinch = tops_by_well[w1].get("HEGRE GP.", tops_by_well[w1]["VIKING GP."] + 60.0) - datum_md[w1]
                    ax.fill([x2, x_mid, x2], [t2, y_pinch, b2], facecolor=fill_c, alpha=0.40, edgecolor=line_c, lw=0.9, ls="--", zorder=1)

    # 2) Plot each well's GR curve and Lithofacies strip
    gr_width = gr_right_off - gr_left_off
    for i, wid in enumerate(well_order):
        xc = x_centers[i]
        wdf = well_dfs[wid].sort_values("DEPTH_MD").copy()
        wdf["REL_DEPTH"] = wdf["DEPTH_MD"] - datum_md[wid]
        sub = wdf[(wdf["REL_DEPTH"] >= rel_min) & (wdf["REL_DEPTH"] <= rel_max)].copy()
        rel_d = sub["REL_DEPTH"].to_numpy(dtype=float)

        # Panel frame backgrounds
        ax.axvspan(xc + gr_left_off, xc + gr_right_off, color="white", alpha=0.95, zorder=2)
        ax.plot([xc + gr_left_off, xc + gr_left_off], [rel_min, rel_max], color="#5D6D7E", lw=0.7, zorder=4)
        ax.plot([xc + gr_right_off, xc + gr_right_off], [rel_min, rel_max], color="#5D6D7E", lw=0.7, zorder=4)

        # GR mapped into [gr_left_off, gr_right_off] for 0..150 API
        gr = np.clip(sub["GR"].to_numpy(dtype=float), 0.0, 150.0)
        gr_x = xc + gr_left_off + (gr / 150.0) * gr_width
        cutoff_x = xc + gr_left_off + (75.0 / 150.0) * gr_width
        ax.plot(gr_x, rel_d, color="#196F3D", lw=0.68, zorder=5)
        ax.fill_betweenx(rel_d, gr_x, cutoff_x, where=(gr <= 75.0), color="#F9E79F", alpha=0.65, interpolate=True, zorder=3)
        ax.fill_betweenx(rel_d, cutoff_x, gr_x, where=(gr > 75.0), color="#BDC3C7", alpha=0.55, interpolate=True, zorder=3)

        # Lithofacies ribbon
        n_grid = 1200
        g_lo = max(rel_min, float(rel_d.min()))
        g_hi = min(rel_max, float(rel_d.max()))
        g_depths = np.linspace(g_lo, g_hi, n_grid)
        idx = np.clip(np.searchsorted(rel_d, g_depths, side="left"), 0, len(rel_d) - 1)
        codes_arr = sub["LITHOLOGY_CODE"].to_numpy(dtype=float)[idx]
        rgb_img = np.ones((n_grid, 1, 3), dtype=float)
        for r, cv in enumerate(codes_arr):
            if np.isfinite(cv):
                ci = int(round(cv))
                if ci in LITHOLOGY_INFO:
                    rgb_img[r, 0, :] = mcolors.to_rgb(LITHOLOGY_INFO[ci]["color"])
                    present_codes.add(ci)
        ax.imshow(
            rgb_img,
            aspect="auto",
            extent=[xc + lith_left_off, xc + lith_right_off, g_hi, g_lo],
            interpolation="nearest",
            zorder=4,
        )
        ax.plot([xc + lith_left_off, xc + lith_left_off], [rel_min, rel_max], color="#34495E", lw=0.6, zorder=5)
        ax.plot([xc + lith_right_off, xc + lith_right_off], [rel_min, rel_max], color="#34495E", lw=0.6, zorder=5)

        # Mark group tops directly on well column
        for gname, _, line_c in corr_groups:
            if gname in tops_by_well[wid]:
                yt = tops_by_well[wid][gname] - datum_md[wid]
                if rel_min <= yt <= rel_max:
                    ax.plot([xc + gr_left_off, xc + lith_right_off], [yt, yt], color=line_c, lw=1.25, zorder=6)

        # Special annotation on 15/9-15 where VESTLAND is missing and HEGRE sits below VIKING
        if "VESTLAND GP." not in tops_by_well[wid] and "HEGRE GP." in tops_by_well[wid]:
            yh = tops_by_well[wid]["HEGRE GP."] - datum_md[wid]
            ax.plot([xc + gr_left_off, xc + lith_right_off], [yh, yh], color="#7D3C98", lw=1.5, ls="-", zorder=6)
            ax.text(
                xc - 0.03,
                yh + 70,
                "VESTLAND 缺失\n(HEGRE 不整合)",
                ha="center",
                va="top",
                fontsize=7.1,
                fontweight="bold",
                color="#7D3C98",
                bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "alpha": 0.90, "edgecolor": "#7D3C98", "lw": 0.7},
                zorder=8,
            )

        # Well header label above top of section
        ax.text(
            xc - 0.03,
            rel_min - 50,
            f"{wid}\nDatum: {datum_md[wid]:.0f} m",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#1B2631",
        )
        ax.text(xc + (gr_left_off + gr_right_off) / 2, rel_min - 14, "GR(0–150)", ha="center", va="bottom", fontsize=6.6, color="#196F3D")
        ax.text(xc + (lith_left_off + lith_right_off) / 2, rel_min - 14, "岩相", ha="center", va="bottom", fontsize=6.6, color="#2C3E50")

    # 3) Inter-well distance arrows
    for i, d_km in enumerate(dists_km):
        xa = x_centers[i] + lith_right_off + 0.04
        xb = x_centers[i + 1] + gr_left_off - 0.04
        y_arr = rel_min - 35
        ax.annotate("", xy=(xb, y_arr), xytext=(xa, y_arr), arrowprops={"arrowstyle": "<->", "color": "#34495E", "lw": 0.9}, annotation_clip=False)
        ax.text((xa + xb) / 2, y_arr - 10, f"{d_km:.1f} km", ha="center", va="bottom", fontsize=8.0, color="#34495E", fontweight="bold")

    # 4) Stratigraphic group labels cleanly placed in the wide gap between well 0 & 1
    lbl_x = (x_centers[0] + lith_right_off + x_centers[1] + gr_left_off) / 2.0
    for gname, _, line_c in corr_groups:
        iv0 = _group_interval_rel(well_order[0], gname)
        iv1 = _group_interval_rel(well_order[1], gname)
        if iv0 and iv1:
            yc = ((iv0[0] + iv0[1]) / 2 + (iv1[0] + iv1[1]) / 2) / 2
            short = gname.replace(" GP.", "")
            ax.text(
                lbl_x,
                yc,
                short,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=line_c,
                bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "alpha": 0.85, "edgecolor": line_c, "lw": 0.5},
                zorder=7,
            )

    # Datum reference line
    ax.axhline(0.0, color="#1F618D", lw=1.6, ls="-", alpha=0.85, zorder=3)
    ax.text(x_centers[0] + gr_left_off - 0.10, -8, "拉平基准\n0 m", ha="right", va="bottom", fontsize=7.6, color="#1F618D", fontweight="bold")

    # Key geological insight callouts (placed in wide gap between 15/9-15 and 15/9-13)
    gap_23_x = (x_centers[2] + lith_right_off + x_centers[3] + gr_left_off) / 2.0
    rog_15_mid = tops_by_well["15/9-15"]["ROGALAND GP."] - datum_md["15/9-15"] + 95
    ax.annotate(
        "Heimdal 海底扇\n侧向尖灭\n(15/9-15 净砂=0 m)",
        xy=(x_centers[2] + lith_right_off + 0.01, rog_15_mid),
        xytext=(gap_23_x, rel_min + 75),
        ha="center",
        va="center",
        fontsize=6.9,
        fontweight="bold",
        color="#935116",
        bbox={"boxstyle": "round,pad=0.20", "facecolor": "#FEF5E7", "alpha": 0.94, "edgecolor": "#CA6F1E", "lw": 0.75},
        arrowprops={"arrowstyle": "->", "color": "#CA6F1E", "lw": 1.0},
        zorder=8,
    )

    ax.set_xlim(x_centers[0] + gr_left_off - 0.25, x_centers[-1] + lith_right_off + 0.25)
    ax.set_ylim(rel_max, rel_min)
    ax.set_xticks([])
    ax.set_ylabel(f"相对 {datum_group} Top 深度 (m)", fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.25, ls="--")

    # ---- Right Panel: Zoomed Block 15/9 Transect Location Map ----
    all_xy = well_summary.dropna(subset=["x_loc", "y_loc"])
    tx = [float(coords.loc[w, "x_loc"]) / 1000.0 for w in well_order]
    ty = [float(coords.loc[w, "y_loc"]) / 1000.0 for w in well_order]
    pad_x, pad_y = 6.0, 6.0
    ax_map.scatter(all_xy["x_loc"] / 1000.0, all_xy["y_loc"] / 1000.0, c="#D5D8DC", s=22, zorder=1, label="其他井")
    ax_map.plot(tx, ty, color="#C0392B", lw=2.0, ls="-", zorder=3, label="连井剖面 (W→NE)")
    ax_map.scatter(tx, ty, color="#E74C3C", edgecolors="black", s=78, linewidths=0.8, zorder=4)
    label_offsets = {
        "15/9-14": (-3, -13),
        "15/9-23": (-18, -13),
        "15/9-15": (10, -2),
        "15/9-13": (10, -2),
        "15/9-17": (10, -2),
    }
    for wid, xk, yk in zip(well_order, tx, ty):
        ox, oy = label_offsets.get(wid, (6, 4))
        ha = "center" if ox < 0 else "left"
        ax_map.annotate(
            wid,
            xy=(xk, yk),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
            color="#1B2631",
            ha=ha,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
    ax_map.set_xlim(min(tx) - pad_x, max(tx) + pad_x + 4.0)
    ax_map.set_ylim(min(ty) - pad_y, max(ty) + pad_y)
    ax_map.set_xlabel("X 坐标 (km)")
    ax_map.set_ylabel("Y 坐标 (km)")
    ax_map.set_title("Block 15/9 连井剖面井位图\n(总长约 31.1 km)", fontsize=10.5, fontweight="bold", pad=10)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.legend(loc="upper left", fontsize=7.6)

    # Bottom shared lithofacies legend
    legend_codes = [c for c in LITHOLOGY_ORDER if c in present_codes]
    patches = [
        mpatches.Patch(
            facecolor=LITHOLOGY_INFO[c]["color"],
            edgecolor="#34495E",
            linewidth=0.5,
            label=f"{LITHOLOGY_INFO[c]['cn']} ({LITHOLOGY_INFO[c]['short_en']})",
        )
        for c in legend_codes
    ]
    fig.legend(
        handles=patches,
        loc="lower center",
        bbox_to_anchor=(0.45, 0.018),
        ncol=min(len(patches), 5),
        fontsize=8.8,
        title="人工标定岩相色带图例（GR 阴影：黄 < 75 API，灰 > 75 API）",
        title_fontsize=9.0,
    )

    _save_if_requested(fig, save_path)
    return fig


def plot_block_15_9_heterogeneity(
    summary_df: pd.DataFrame,
    well_dfs: dict[str, pd.DataFrame],
    well_order: list[str],
    group_tops: pd.DataFrame,
    well_summary: pd.DataFrame,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 2x2 quantitative heterogeneity dashboard for Block 15/9."""
    configure_matplotlib_style()

    fig = plt.figure(figsize=(15.8, 11.2))
    outer = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.26, left=0.065, right=0.975, top=0.90, bottom=0.07)
    fig.suptitle(
        "Block 15/9 主力地层岩石物理特征与储层非均质性定量评价",
        fontsize=15.5,
        fontweight="bold",
        y=0.955,
    )

    target_groups = ["ROGALAND GP.", "SHETLAND GP.", "CROMER KNOLL GP.", "VIKING GP.", "VESTLAND GP."]
    short_groups = ["ROGALAND", "SHETLAND", "CROMER K.", "VIKING", "VESTLAND"]
    combined = pd.concat(well_dfs.values(), ignore_index=True)

    # ---- (a) Stacked Vsh & PHI_E Boxplots by Group ----
    gs_a = outer[0, 0].subgridspec(2, 1, hspace=0.20)
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0], sharex=ax_a1)
    vsh_data = [combined.loc[combined["GROUP"] == g, "VSH"].dropna().to_numpy() for g in target_groups]
    phi_data = [combined.loc[combined["GROUP"] == g, "PHI_E"].dropna().to_numpy() for g in target_groups]
    box_colors = ["#FDEBD0", "#D6EAF8", "#D1F2EB", "#D5DBDB", "#FADBD8"]

    bp1 = ax_a1.boxplot(vsh_data, patch_artist=True, showfliers=False, medianprops={"color": "#1B2631", "lw": 1.3})
    for patch, c in zip(bp1["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_edgecolor("#34495E")
    ax_a1.axhline(0.40, color="#C0392B", lw=0.9, ls="--", alpha=0.8)
    ax_a1.set_ylabel("Vsh (v/v)", fontsize=9)
    ax_a1.set_ylim(-0.02, 1.05)
    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a1.set_title("(a) 5 口井各群级地层 Vsh 与有效孔隙度 φe 分布", fontsize=11.3, fontweight="bold", pad=8)

    bp2 = ax_a2.boxplot(phi_data, patch_artist=True, showfliers=False, medianprops={"color": "#1B2631", "lw": 1.3})
    for patch, c in zip(bp2["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_edgecolor("#34495E")
    ax_a2.axhline(0.10, color="#1F618D", lw=0.9, ls="--", alpha=0.8)
    ax_a2.set_ylabel("φe (v/v)", fontsize=9)
    ax_a2.set_ylim(-0.01, 0.42)
    ax_a2.set_xticks(range(1, len(short_groups) + 1))
    ax_a2.set_xticklabels(short_groups, fontsize=8.6, fontweight="bold")

    # ---- (b) Sandstone Cumulative MD Length & Labeled-Interval Share ----
    ax_b = fig.add_subplot(outer[0, 1])
    x = np.arange(len(well_order))
    w = 0.36
    sand_col = "sandstone_md_m" if "sandstone_md_m" in summary_df.columns else "net_sand_m"
    pct_col = "sandstone_pct_of_labeled" if "sandstone_pct_of_labeled" in summary_df.columns else "ntg_sand_pct"
    rog = summary_df[summary_df["GROUP"] == "ROGALAND GP."].set_index("WELL").reindex(well_order)
    ves = summary_df[summary_df["GROUP"] == "VESTLAND GP."].set_index("WELL").reindex(well_order)
    b1 = ax_b.bar(x - w / 2, rog[sand_col], width=w, color="#E67E22", edgecolor="#7E5109", lw=0.7, label="ROGALAND (古新世海底扇)")
    b2 = ax_b.bar(x + w / 2, ves[sand_col], width=w, color="#C0392B", edgecolor="#641E16", lw=0.7, label="VESTLAND (中侏罗统主力)")
    for i, bar in enumerate(b1):
        val = float(rog[sand_col].iloc[i])
        ntg = rog[pct_col].iloc[i]
        txt = f"{val:.0f}m\n({ntg:.0f}%)" if np.isfinite(ntg) else "0m"
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 3.5, txt, ha="center", va="bottom", fontsize=7.2, color="#7E5109", fontweight="bold")
    for i, bar in enumerate(b2):
        val = float(ves[sand_col].iloc[i])
        present = bool(ves["present"].iloc[i])
        ntg = ves[pct_col].iloc[i]
        txt = f"{val:.0f}m\n({ntg:.0f}%)" if present and np.isfinite(ntg) else "缺失"
        ax_b.text(bar.get_x() + bar.get_width() / 2, val + 3.5, txt, ha="center", va="bottom", fontsize=7.2, color="#641E16", fontweight="bold")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(well_order, fontsize=9, fontweight="bold")
    ax_b.set_ylim(0, max(float(ves[sand_col].max()), float(rog[sand_col].max())) * 1.24)
    ax_b.set_ylabel("纯砂岩累计井段长度 MD (m)", fontsize=9.5)
    ax_b.set_title("(b) 主力储层纯砂岩累计井段长度（MD）与标注口径占比", fontsize=11.0, fontweight="bold", pad=8)
    ax_b.legend(loc="upper right", fontsize=8.3)

    # ---- (c) Lateral Sandstone Quality Variation ----
    gs_c = outer[1, 0].subgridspec(2, 1, hspace=0.26)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0], sharex=ax_c1)
    ax_c1.plot(x, rog["sand_mean_phi_e"], marker="o", lw=1.8, ms=6.5, color="#E67E22", label="ROGALAND 砂岩")
    ax_c1.plot(x, ves["sand_mean_phi_e"], marker="s", lw=1.8, ms=6.5, color="#C0392B", label="VESTLAND 砂岩")
    ax_c1.set_ylabel("砂岩平均 φe", fontsize=9)
    ax_c1.set_ylim(0.05, 0.44)
    ax_c1.tick_params(axis="x", labelbottom=False)
    ax_c1.set_title("(c) 主力储层砂岩段平均有效孔隙度与泥质含量横向变化", fontsize=11.3, fontweight="bold", pad=8)
    ax_c1.legend(loc="lower center", ncol=2, fontsize=7.8)

    ax_c2.plot(x, rog["sand_mean_vsh"], marker="o", lw=1.8, ms=6.5, color="#E67E22", label="ROGALAND 砂岩")
    ax_c2.plot(x, ves["sand_mean_vsh"], marker="s", lw=1.8, ms=6.5, color="#C0392B", label="VESTLAND 砂岩")
    ax_c2.set_ylabel("砂岩平均 Vsh", fontsize=9)
    ax_c2.set_ylim(0.0, 0.45)
    ax_c2.set_xticks(x)
    ax_c2.set_xticklabels(well_order, fontsize=9, fontweight="bold")

    # ---- (d) Present-Day Structural Depth Profile (MD) ----
    ax_d = fig.add_subplot(outer[1, 1])
    coords = well_summary.set_index("well_id")[["x_loc", "y_loc"]]
    cum_dist = [0.0]
    for i in range(len(well_order) - 1):
        w1, w2 = well_order[i], well_order[i + 1]
        dx = (float(coords.loc[w2, "x_loc"]) - float(coords.loc[w1, "x_loc"])) / 1000.0
        dy = (float(coords.loc[w2, "y_loc"]) - float(coords.loc[w1, "y_loc"])) / 1000.0
        cum_dist.append(cum_dist[-1] + float(np.hypot(dx, dy)))

    grp_styles = [
        ("ROGALAND GP.", "#CA6F1E", "o", "-"),
        ("SHETLAND GP.", "#2471A3", "s", "-"),
        ("CROMER KNOLL GP.", "#148F77", "^", "--"),
        ("VIKING GP.", "#566573", "D", "-"),
        ("VESTLAND GP.", "#A93226", "v", "-"),
    ]
    for gname, gc, gm, gls in grp_styles:
        xs, ys = [], []
        for dist_val, wid in zip(cum_dist, well_order):
            sub_t = group_tops[(group_tops["WELL"] == wid) & (group_tops["GROUP_NAME"] == gname)]
            if not sub_t.empty:
                xs.append(dist_val)
                ys.append(float(sub_t["MD"].min()))
        ax_d.plot(xs, ys, color=gc, marker=gm, ls=gls, lw=1.7, ms=6, label=gname.replace(" GP.", ""))

    # Annotate 464 m uplift of VIKING GP. from 15/9-14 to 15/9-17
    v_start = float(group_tops[(group_tops["WELL"] == well_order[0]) & (group_tops["GROUP_NAME"] == "VIKING GP.")]["MD"].min())
    v_end = float(group_tops[(group_tops["WELL"] == well_order[-1]) & (group_tops["GROUP_NAME"] == "VIKING GP.")]["MD"].min())
    uplift = v_start - v_end
    ax_d.annotate(
        f"构造抬升 ≈ {uplift:.0f} m\n(15/9-14 → 15/9-17)",
        xy=(cum_dist[-1], v_end),
        xytext=(cum_dist[2], 3280),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color="#1B2631",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF9E7", "alpha": 0.92, "edgecolor": "#B7950B", "lw": 0.7},
        arrowprops={"arrowstyle": "->", "color": "#566573", "lw": 1.0},
    )
    ax_d.set_ylim(3360, 2100)
    ax_d.set_xlim(-1.2, cum_dist[-1] + 1.5)
    ax_d.set_xticks(cum_dist)
    ax_d.set_xticklabels([f"{w}\n({d:.1f} km)" for w, d in zip(well_order, cum_dist)], fontsize=7.8)
    ax_d.set_ylabel("现今埋深 MD (m)", fontsize=9.5)
    ax_d.set_title("(d) Block 15/9 目的层顶界现今构造埋深剖面", fontsize=11.3, fontweight="bold", pad=8)
    ax_d.legend(loc="upper right", fontsize=7.8, ncol=2)

    _save_if_requested(fig, save_path)
    return fig


def plot_model_benchmark_and_leakage(
    leakage_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 1x2 figure illustrating random-split data leakage and 4-model blind-well CV."""
    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.4))
    fig.subplots_adjust(wspace=0.24, top=0.82, bottom=0.17)
    fig.suptitle(
        "岩相智能识别防数据泄露验证与 118 口井 5 折盲井交叉验证对比",
        fontsize=15,
        fontweight="bold",
        y=0.95,
    )

    # ---- Panel (a): Leakage Audit ----
    ax = axes[0]
    metrics = ["accuracy", "weighted_f1", "macro_f1", "sandstone_f1"]
    m_labels = ["Accuracy\n(准确率)", "Weighted-F1\n(加权F1)", "Macro-F1\n(宏平均F1)", "Sandstone-F1\n(砂岩F1)"]
    x = np.arange(len(metrics))
    w = 0.35
    naive = leakage_df.iloc[0]
    blind = leakage_df.iloc[1]
    b1 = ax.bar(x - w / 2, [naive[m] * 100 for m in metrics], width=w, color="#E74C3C", edgecolor="#78281F", lw=0.7, label="随机 5 折 (同井泄露)")
    b2 = ax.bar(x + w / 2, [blind[m] * 100 for m in metrics], width=w, color="#2980B9", edgecolor="#1B4F72", lw=0.7, label="按井分组 5 折 (严格盲井)")
    for i in range(len(metrics)):
        v1, v2 = naive[metrics[i]] * 100, blind[metrics[i]] * 100
        ax.text(x[i] - w / 2, v1 + 1.3, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#922B21")
        ax.text(x[i] + w / 2, v2 + 1.3, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1B4F72")
    acc_gap = (naive["accuracy"] - blind["accuracy"]) * 100
    mac_gap = (naive["macro_f1"] - blind["macro_f1"]) * 100
    ax.annotate(
        f"虚高幻觉!\nAccuracy +{acc_gap:.1f} 个百分点\nMacro-F1 +{mac_gap:.1f} 个百分点",
        xy=(x[2] - w / 2, naive["macro_f1"] * 100 + 8),
        xytext=(x[2] + 0.35, 92),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color="#922B21",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FDEDEC", "edgecolor": "#C0392B", "lw": 0.9},
        arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 1.0},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("得分 (%)", fontsize=10)
    ax.set_title("(a) 数据泄露警示：随机划分 vs 按井盲测", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=8.4)

    # ---- Panel (b): 4-Model Blind-Well CV Benchmark ----
    ax = axes[1]
    xm = np.arange(len(benchmark_df))
    w3 = 0.25
    wf1 = benchmark_df["weighted_f1"].to_numpy() * 100
    sf1 = benchmark_df["sandstone_f1"].to_numpy() * 100
    mf1 = benchmark_df["macro_f1"].to_numpy() * 100
    pen = benchmark_df["mean_penalty"].to_numpy()

    ax.bar(xm - w3, wf1, width=w3, color="#2E86C1", edgecolor="#1B4F72", lw=0.6, label="Weighted-F1")
    ax.bar(xm, sf1, width=w3, color="#F4D03F", edgecolor="#9A7D0A", lw=0.6, label="Sandstone-F1 (砂岩)")
    ax.bar(xm + w3, mf1, width=w3, color="#27AE60", edgecolor="#186A3B", lw=0.6, label="Macro-F1 (12类均权)")
    for i in range(len(benchmark_df)):
        ax.text(xm[i] - w3, wf1[i] + 1.1, f"{wf1[i]:.1f}", ha="center", va="bottom", fontsize=7.0, color="#1B4F72", fontweight="bold")
        ax.text(xm[i], sf1[i] + 1.1, f"{sf1[i]:.1f}", ha="center", va="bottom", fontsize=7.0, color="#7D6608", fontweight="bold")
        ax.text(xm[i] + w3, mf1[i] + 1.1, f"{mf1[i]:.1f}", ha="center", va="bottom", fontsize=7.0, color="#186A3B", fontweight="bold")
        ax.text(
            xm[i],
            max(wf1[i], sf1[i], mf1[i]) + 9.0,
            f"惩罚代价\n{pen[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#641E16",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "#FEF5E7", "edgecolor": "#CA6F1E", "lw": 0.6},
        )
    ax.set_xticks(xm)
    ax.set_xticklabels(benchmark_df["model"].tolist(), fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("得分 (%)", fontsize=10)
    ax.set_title("(b) 118 口井 5 折盲井模型性能（附 FORCE 平均惩罚代价 ↓）", fontsize=11.5, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.2)

    _save_if_requested(fig, save_path)
    return fig


def plot_confusion_and_penalty_matrix(
    conf_matrix: np.ndarray,
    error_pairs_df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot row-normalized 12-class blind confusion matrix and Top 10 penalty error pairs."""
    from src.modeling import SCORING_CODE_ORDER

    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 7.2), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.34})
    fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.16)
    fig.suptitle(
        "XGBoost (+地质上下文) 全量 118 口井盲测混淆矩阵与惩罚代价分解",
        fontsize=15,
        fontweight="bold",
        y=0.955,
    )

    # ---- Panel (a): Row-Normalized Confusion Matrix ----
    ax = axes[0]
    row_sums = np.maximum(conf_matrix.sum(axis=1, keepdims=True), 1)
    cm_pct = conf_matrix / row_sums * 100.0
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("行归一化召回率 (%)", fontsize=9)

    cn_names = [LITHOLOGY_INFO[c]["cn"] for c in SCORING_CODE_ORDER]
    ax.set_xticks(range(12))
    ax.set_yticks(range(12))
    ax.set_xticklabels(cn_names, rotation=40, ha="right", fontsize=8.2)
    ax.set_yticklabels(cn_names, fontsize=8.2)
    ax.set_xlabel("预测岩相 (Predicted)", fontsize=10, fontweight="bold")
    ax.set_ylabel("人工标定真实岩相 (True)", fontsize=10, fontweight="bold")
    ax.set_title("(a) 12 类岩相盲测归一化混淆矩阵 (%)", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(False)
    for i in range(12):
        for j in range(12):
            v = cm_pct[i, j]
            if v >= 1.0:
                ax.text(
                    j,
                    i,
                    f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=6.8,
                    fontweight="bold" if i == j else "normal",
                    color="white" if v > 52 else "#1B2631",
                )

    # ---- Panel (b): Top 10 Penalty Cost Contributors ----
    ax = axes[1]
    top10 = error_pairs_df.head(10).iloc[::-1].reset_index(drop=True)
    pair_labels = [f"{r['true_cn']} → {r['pred_cn']}" for _, r in top10.iterrows()]
    shares = top10["cost_share_pct"].to_numpy()
    colors = [LITHOLOGY_INFO[int(r["true_code"])]["color"] for _, r in top10.iterrows()]
    bars = ax.barh(range(len(top10)), shares, color=colors, edgecolor="#34495E", linewidth=0.6)
    max_s = float(shares.max()) if len(shares) else 10.0
    ax.set_xlim(0, max_s * 1.48)
    ax.set_yticks(range(len(top10)))
    ax.set_yticklabels(pair_labels, fontsize=9.0, fontweight="bold")
    for bar, (_, r) in zip(bars, top10.iterrows()):
        ax.text(
            bar.get_width() + max_s * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{r['cost_share_pct']:.1f}% ({int(r['count']):,} 点, 权={r['unit_penalty']:.2g})",
            va="center",
            fontsize=7.8,
            color="#2C3E50",
        )
    ax.set_xlabel("占总地质惩罚代价比例 (%)", fontsize=10)
    ax.set_title("(b) Top 10 误判类型对总惩罚代价的贡献", fontsize=11.5, fontweight="bold", pad=10)

    _save_if_requested(fig, save_path)
    return fig


def plot_shap_feature_importance(
    shap_global_df: pd.DataFrame,
    shap_sand_df: pd.DataFrame,
    shap_lime_df: pd.DataFrame,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot stacked global TreeSHAP feature importance and Sandstone vs Limestone drivers."""
    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 7.0), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.36})
    fig.subplots_adjust(left=0.145, right=0.97, top=0.83, bottom=0.14)
    fig.suptitle(
        "盲井 XGBoost 单验证折分层抽样 TreeSHAP 特征贡献分析（非全区自然分布全局）",
        fontsize=14.2,
        fontweight="bold",
        y=0.95,
    )

    # ---- Panel (a): Global Stacked Mean |SHAP| Top 15 ----
    ax = axes[0]
    top15 = shap_global_df.head(15).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(top15))
    bucket_cols = [
        ("砂岩 (Sandstone)", "#F4D03F"),
        ("砂泥互层 (Sand/Shale)", "#C5B358"),
        ("泥页岩 (Shale)", "#7F8C8D"),
        ("碳酸盐岩 (Carbonates)", "#2980B9"),
        ("其他 (Other)", "#E67E22"),
    ]
    left = np.zeros(len(top15))
    for bcol, bcolor in bucket_cols:
        vals = top15[bcol].to_numpy(dtype=float)
        ax.barh(y, vals, left=left, color=bcolor, edgecolor="white", linewidth=0.3, label=bcol)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels(top15["label"].tolist(), fontsize=8.4)
    ax.set_xlabel("平均 |SHAP| 贡献度（按岩相类累加）", fontsize=9.8)
    ax.set_title("(a) 验证折分层抽样特征重要度 Top 15（非全区自然分布全局）", fontsize=10.8, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=7.6)

    # ---- Panel (b): Sandstone vs Limestone Driver Comparison ----
    ax = axes[1]
    union_feats = list(dict.fromkeys(list(shap_sand_df["feature"].head(7)) + list(shap_lime_df["feature"].head(7))))[:11]
    s_map = shap_sand_df.set_index("feature")["mean_abs_shap"].to_dict()
    l_map = shap_lime_df.set_index("feature")["mean_abs_shap"].to_dict()
    lbl_map = shap_sand_df.set_index("feature")["label"].to_dict()
    union_feats = sorted(union_feats, key=lambda f: s_map.get(f, 0.0) + l_map.get(f, 0.0))

    ys = np.arange(len(union_feats))
    h = 0.37
    ax.barh(ys + h / 2, [s_map.get(f, 0.0) for f in union_feats], height=h, color="#F4D03F", edgecolor="#9A7D0A", lw=0.6, label="砂岩判别 (Sandstone)")
    ax.barh(ys - h / 2, [l_map.get(f, 0.0) for f in union_feats], height=h, color="#2980B9", edgecolor="#1B4F72", lw=0.6, label="灰岩判别 (Limestone)")
    ax.set_yticks(ys)
    ax.set_yticklabels([lbl_map.get(f, f) for f in union_feats], fontsize=8.2)
    ax.set_xlabel("单类平均 |SHAP| 贡献度", fontsize=9.8)
    ax.set_title("(b) 储层与碳酸盐岩驱动因子对比（砂岩 vs 灰岩）", fontsize=11.4, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.2)

    _save_if_requested(fig, save_path)
    return fig


def plot_blind_well_error_audit(
    blind_w14_df: pd.DataFrame,
    group_tops: pd.DataFrame,
    well_id: str = SHOWCASE_WELL,
    depth_range: tuple[float, float] = SHOWCASE_DEPTH_RANGE,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Create a 7-track blind-well diagnostic log comparing true vs XGBoost lithofacies."""
    configure_matplotlib_style()
    df = blind_w14_df.sort_values("DEPTH_MD").copy()
    df = df[(df["DEPTH_MD"] >= depth_range[0]) & (df["DEPTH_MD"] <= depth_range[1])].copy()
    df = df.dropna(subset=["DEPTH_MD"]).reset_index(drop=True)

    d_min, d_max = float(df["DEPTH_MD"].min()), float(df["DEPTH_MD"].max())
    depth = df["DEPTH_MD"].to_numpy(dtype=float)

    fig, axes = plt.subplots(
        1,
        7,
        figsize=(17.0, 11.8),
        sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.25, 1.15, 0.56, 0.56, 0.44, 0.85], "wspace": 0.16},
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.11)
    fig.suptitle(
        f"盲井诊断审计：{well_id} 专家岩相 vs 盲测 XGBoost 预测（训练阶段完全未见该井）",
        fontsize=15,
        fontweight="bold",
        y=0.96,
    )

    # Track 1: GR
    ax1 = axes[0]
    ax1.set_xlim(0, 150)
    ax1.set_xticks([0, 50, 100, 150])
    ax1.xaxis.set_label_position("top")
    ax1.xaxis.tick_top()
    ax1.set_xlabel("GR (API)", color="#1E8449", fontsize=8.5, fontweight="bold", labelpad=4)
    ax1.tick_params(axis="x", colors="#1E8449", labelsize=7.2)
    gr = df["GR"].to_numpy(dtype=float)
    ax1.plot(gr, depth, color="#1E8449", lw=0.72)
    ax1.fill_betweenx(depth, gr, 75.0, where=(gr <= 75.0), color="#F9E79F", alpha=0.55, interpolate=True)
    ax1.fill_betweenx(depth, 75.0, gr, where=(gr > 75.0), color="#BDC3C7", alpha=0.45, interpolate=True)
    ax1.set_ylabel("测深 MD (m)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(d_max, d_min)

    # Track 2: RHOB & NPHI
    ax2 = axes[1]
    ax2.set_xlim(1.95, 2.95)
    ax2.set_xticks([2.0, 2.25, 2.5, 2.75])
    ax2.xaxis.set_label_position("top")
    ax2.xaxis.tick_top()
    ax2.set_xlabel("RHOB (g/cm³)", color="#CB4335", fontsize=8.5, fontweight="bold", labelpad=4)
    ax2.tick_params(axis="x", colors="#CB4335", labelsize=7.0)
    rhob = df["RHOB"].to_numpy(dtype=float)
    ax2.plot(rhob, depth, color="#CB4335", lw=0.72)
    ax2_n = _style_top_axis(ax2, "NPHI (v/v)", "#2471A3", 28, (0.45, -0.15), [0.4, 0.25, 0.1, -0.05])
    ax2_n.tick_params(axis="x", colors="#2471A3", labelsize=7.0)
    nphi = df["NPHI"].to_numpy(dtype=float)
    ax2_n.plot(nphi, depth, color="#2471A3", lw=0.65, ls="--", alpha=0.9)
    nphi_scaled = 2.95 - (nphi + 0.15) / 0.60
    ok = np.isfinite(rhob) & np.isfinite(nphi_scaled)
    ax2.fill_betweenx(depth, rhob, nphi_scaled, where=(ok & (rhob < nphi_scaled)), color="#F7DC6F", alpha=0.55, interpolate=True)
    ax2.fill_betweenx(depth, nphi_scaled, rhob, where=(ok & (rhob > nphi_scaled)), color="#D5DBDB", alpha=0.45, interpolate=True)

    # Track 3: DTC & cleaned PEF
    ax3 = axes[2]
    ax3.set_xlim(140, 40)
    ax3.set_xticks([140, 110, 80, 50])
    ax3.xaxis.set_label_position("top")
    ax3.xaxis.tick_top()
    ax3.set_xlabel("DTC (μs/ft)", color="#7D3C98", fontsize=8.5, fontweight="bold", labelpad=4)
    ax3.tick_params(axis="x", colors="#7D3C98", labelsize=7.0)
    ax3.plot(df["DTC"].to_numpy(dtype=float), depth, color="#7D3C98", lw=0.72)
    if df["PEF"].notna().any():
        ax3_p = _style_top_axis(ax3, "PEF 清洗后 (b/e)", "#D35400", 28, (0, 10), [0, 2.5, 5, 7.5, 10])
        ax3_p.tick_params(axis="x", colors="#D35400", labelsize=7.0)
        ax3_p.plot(df["PEF"].to_numpy(dtype=float), depth, color="#D35400", lw=0.62, ls="--", alpha=0.85)

    # Raster helper for ribbon tracks
    n_grid = 1800
    g_depths = np.linspace(d_min, d_max, n_grid)
    idx = np.clip(np.searchsorted(depth, g_depths, side="left"), 0, len(depth) - 1)
    present_codes: set[int] = set()

    def _draw_lith_track(ax_t: plt.Axes, col_name: str, title: str) -> None:
        ax_t.set_xlim(0, 1)
        ax_t.set_xticks([])
        ax_t.xaxis.set_label_position("top")
        ax_t.set_xlabel(title, fontsize=8.3, fontweight="bold", labelpad=6)
        ax_t.grid(False)
        arr = df[col_name].to_numpy(dtype=float)[idx]
        rgb = np.ones((n_grid, 1, 3), dtype=float)
        for r, cv in enumerate(arr):
            if np.isfinite(cv):
                ci = int(round(cv))
                if ci in LITHOLOGY_INFO:
                    rgb[r, 0, :] = mcolors.to_rgb(LITHOLOGY_INFO[ci]["color"])
                    present_codes.add(ci)
        ax_t.imshow(rgb, aspect="auto", extent=[0, 1, d_max, d_min], interpolation="nearest")

    _draw_lith_track(axes[3], "LITHOLOGY_CODE", "专家岩相\nTrue")
    _draw_lith_track(axes[4], "PRED_CODE_GEO", "盲井预测\nXGB-Geo")

    # Track 6: Error / Penalty Severity Strip
    ax6 = axes[5]
    ax6.set_xlim(0, 1)
    ax6.set_xticks([])
    ax6.xaxis.set_label_position("top")
    ax6.set_xlabel("正误审计\nError", fontsize=8.1, fontweight="bold", labelpad=6)
    ax6.grid(False)
    costs = df["PENALTY_COST"].to_numpy(dtype=float)[idx]
    err_rgb = np.ones((n_grid, 1, 3), dtype=float)
    for r, cval in enumerate(costs):
        if cval == 0:
            err_rgb[r, 0, :] = mcolors.to_rgb("#ABEBC6")
        elif cval <= 2.5:
            err_rgb[r, 0, :] = mcolors.to_rgb("#F5B041")
        else:
            err_rgb[r, 0, :] = mcolors.to_rgb("#E74C3C")
    ax6.imshow(err_rgb, aspect="auto", extent=[0, 1, d_max, d_min], interpolation="nearest")

    # Track 7: NPD Group + Geological Callouts
    ax7 = axes[6]
    ax7.set_xlim(0, 1)
    ax7.set_xticks([])
    ax7.xaxis.set_label_position("top")
    ax7.set_xlabel("地层群\nNPD Group", fontsize=8.3, fontweight="bold", labelpad=6)
    ax7.grid(False)
    pastel = ["#EBF5FB", "#FEF9E7", "#E8F8F5", "#F5EEF8", "#FDEDEC", "#EAEDED"]
    wt = (
        group_tops[group_tops["WELL"] == well_id]
        .dropna(subset=["MD"])
        .sort_values("MD")
        .drop_duplicates(subset=["MD"], keep="last")
        .reset_index(drop=True)
    )
    k = 0
    for i in range(len(wt)):
        t_md = float(wt.loc[i, "MD"])
        b_md = float(wt.loc[i + 1, "MD"]) if i + 1 < len(wt) else max(d_max, t_md)
        lo, hi = max(t_md, d_min), min(b_md, d_max)
        if hi > lo:
            gname = str(wt.loc[i, "GROUP_NAME"]).replace(" GP.", "").strip()
            ax7.axhspan(lo, hi, facecolor=pastel[k % len(pastel)], edgecolor="#5D6D7E", lw=0.7)
            if (hi - lo) / max(d_max - d_min, 1.0) >= 0.032:
                ax7.text(0.5, (lo + hi) / 2.0, gname, ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1B2631")
            if d_min <= t_md <= d_max:
                for ax_t in axes[:6]:
                    ax_t.axhline(t_md, color="#2C3E50", lw=0.75, ls="--", alpha=0.55)
            k += 1

    # Add callouts on Track 6 for interpretability
    ax6.annotate(
        "碳酸盐岩\n基本攻克",
        xy=(0.5, 2930),
        xytext=(0.5, 2820),
        ha="center",
        fontsize=6.5,
        fontweight="bold",
        color="#186A3B",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "alpha": 0.90, "edgecolor": "#1E8449", "lw": 0.6},
        arrowprops={"arrowstyle": "->", "color": "#1E8449", "lw": 0.8},
    )
    ax6.annotate(
        "薄互层过渡\n主要误判带",
        xy=(0.5, 3380),
        xytext=(0.5, 3490),
        ha="center",
        fontsize=6.5,
        fontweight="bold",
        color="#935116",
        bbox={"boxstyle": "round,pad=0.16", "facecolor": "white", "alpha": 0.90, "edgecolor": "#CA6F1E", "lw": 0.6},
        arrowprops={"arrowstyle": "->", "color": "#CA6F1E", "lw": 0.8},
    )

    for a in axes[1:]:
        a.tick_params(axis="y", left=False)

    legend_codes = [c for c in LITHOLOGY_ORDER if c in present_codes]
    patches = [
        mpatches.Patch(facecolor=LITHOLOGY_INFO[c]["color"], edgecolor="#34495E", lw=0.5, label=LITHOLOGY_INFO[c]["cn"])
        for c in legend_codes
    ] + [
        mpatches.Patch(facecolor="#ABEBC6", edgecolor="#1E8449", lw=0.5, label="预测正确 (cost=0)"),
        mpatches.Patch(facecolor="#F5B041", edgecolor="#935116", lw=0.5, label="轻微误判 (0<cost≤2.5)"),
        mpatches.Patch(facecolor="#E74C3C", edgecolor="#78281F", lw=0.5, label="严重误判 (cost>2.5)"),
    ]
    fig.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.52, 0.015), ncol=6, fontsize=8.4)

    _save_if_requested(fig, save_path)
    return fig


