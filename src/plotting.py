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
    LITHOLOGY_INFO,
    LITHOLOGY_ORDER,
    MATRIX_PARAMS,
    PHYSICAL_QC_BOUNDS,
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
    highlight_well: str = "15/9-14",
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
