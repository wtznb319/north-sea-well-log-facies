"""Generate all 9 publication-grade V2.2 ablation & SHETLAND research figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    LITHOLOGY_INFO,
    LITHOLOGY_ORDER,
    SANDSTONE_CODE,
    V2_2_FIGURES_DIR,
    configure_matplotlib_style,
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_01_ablation_overall(summary_df: pd.DataFrame, out_path: Path) -> None:
    configure_matplotlib_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.2), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.24})
    fig.subplots_adjust(top=0.82, bottom=0.23)
    fig.suptitle(
        "V2.2 五组特征消融受控实验性能对比（统一 200 棵树与五折井划分）",
        fontsize=14.8,
        fontweight="bold",
        y=0.95,
    )

    groups = summary_df["group"].tolist()
    x_labels = [
        "A\n原始\n(10维)",
        "B\n+物性/归一\n(15维)",
        "C\n+纵向邻域\n(22维)",
        "D\n无GROUP\n(27维)",
        "E\n含GROUP\n(28维)",
    ]
    x = np.arange(len(groups))

    # Left: primary & auxiliary F1 / Accuracy metrics
    ax = axes[0]
    series_cfg = [
        ("accuracy", "Accuracy (主)", "#2E86C1", "o", "-"),
        ("sandstone_f1", "Sandstone-F1 (主)", "#D4AC0D", "s", "-"),
        ("clastic_3class_macro_f1", "三类碎屑岩均值F1 (辅)", "#16A085", "^", "--"),
        ("non_evaporite_10class_macro_f1", "去蒸发岩10类F1 (辅)", "#8E44AD", "D", "--"),
        ("macro_f1", "12类 Macro-F1 (主)", "#C0392B", "P", "-"),
    ]
    for col, lbl, color, mk, ls in series_cfg:
        ys = summary_df[col].to_numpy(dtype=float) * 100.0
        ax.plot(x, ys, color=color, marker=mk, ls=ls, lw=2.0, ms=7, label=lbl)
        txt_color = "#9A7D0A" if col == "sandstone_f1" else color
        for xi, yi in zip(x, ys):
            if col == "accuracy":
                off, va = (-2.2, "top") if xi == 4 else (2.0, "bottom")
            elif col == "sandstone_f1":
                off, va = (2.0, "bottom") if xi == 4 else (-2.2, "top")
            elif col == "non_evaporite_10class_macro_f1":
                off, va = -2.0, "top"
            else:
                off, va = 1.9, "bottom"
            ax.text(xi, yi + off, f"{yi:.1f}", ha="center", va=va, fontsize=7.2, color=txt_color, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=8.8, fontweight="bold")
    ax.set_ylim(28, 86)
    ax.set_ylabel("得分 (%)", fontsize=10)
    ax.set_title("(a) 主指标与辅助分解指标变化趋势", fontsize=11.4, fontweight="bold", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), fontsize=7.8, ncol=3, frameon=True)

    # Right: FORCE mean penalty cost (lower is better)
    ax2 = axes[1]
    pens = summary_df["mean_penalty"].to_numpy(dtype=float)
    bar_colors = ["#7F8C8D", "#5DADE2", "#48C9B0", "#F39C12", "#C0392B"]
    bars = ax2.bar(x, pens, width=0.58, color=bar_colors, edgecolor="#2C3E50", lw=0.7)
    for b, v in zip(bars, pens):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1B2631")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0.50, max(pens) * 1.15)
    ax2.set_ylabel("FORCE 平均惩罚代价（↓ 越低越好）", fontsize=10)
    ax2.set_title("(b) 官方非对称惩罚代价对比", fontsize=11.4, fontweight="bold", pad=10)

    _save(fig, out_path)


def plot_02_12lithology_f1_heatmap(per_lith_df: pd.DataFrame, out_path: Path) -> None:
    configure_matplotlib_style()
    fig, ax = plt.subplots(figsize=(11.2, 7.6))
    fig.subplots_adjust(left=0.23, right=0.92, top=0.86, bottom=0.12)

    groups = ["A", "B", "C", "D", "E"]
    mat = per_lith_df[[f"{g}_f1" for g in groups]].to_numpy(dtype=float) * 100.0
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("F1 得分 (%)", fontsize=9.5)

    ylabels = [
        f"{r['lithology_cn']} ({int(r['lithology_code'])})\nn={int(r['support']):,}, {int(r['n_wells_present'])}井"
        for _, r in per_lith_df.iterrows()
    ]
    xlabels = ["A: 原始\n(10维)", "B: +物性/归一\n(15维)", "C: +纵向邻域\n(22维)", "D: 无GROUP\n(27维)", "E: 含GROUP\n(28维)"]
    ax.set_yticks(range(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8.2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(xlabels, fontsize=9.2, fontweight="bold")
    ax.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.2, fontweight="bold", color="white" if v > 55 else "#1B2631")

    ax.set_title("五组特征消融 × 12 类岩性盲测 F1 热力图（全量 118 口井 OOF）", fontsize=13.5, fontweight="bold", pad=12)
    _save(fig, out_path)


def plot_03_group_lithology_composition(oof_ab: pd.DataFrame, out_path: Path) -> None:
    configure_matplotlib_style()
    top_groups = oof_ab["GROUP"].astype(str).value_counts().head(12).index.tolist()
    sub = oof_ab[oof_ab["GROUP"].astype(str).isin(top_groups)]
    ct = pd.crosstab(sub["GROUP"].astype(str), sub["TRUE_CODE"].astype(int)).reindex(index=top_groups, columns=LITHOLOGY_ORDER, fill_value=0)
    row_totals = ct.sum(axis=1)
    pct = ct.div(row_totals.replace(0, 1), axis=0) * 100.0

    fig, ax = plt.subplots(figsize=(14.0, 7.6))
    fig.subplots_adjust(left=0.18, right=0.93, top=0.86, bottom=0.18)
    im = ax.imshow(pct.to_numpy(dtype=float), cmap="OrRd", vmin=0, vmax=85, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.025)
    cbar.set_label("地层群内岩性占比 (%)", fontsize=9.5)

    ax.set_yticks(range(len(top_groups)))
    ax.set_yticklabels([f"{g.replace(' GP.', '')}\n(n={int(row_totals[g]):,})" for g in top_groups], fontsize=8.3, fontweight="bold")
    ax.set_xticks(range(len(LITHOLOGY_ORDER)))
    ax.set_xticklabels([f"{LITHOLOGY_INFO[c]['cn']}\n({c})" for c in LITHOLOGY_ORDER], rotation=35, ha="right", fontsize=8.2)
    ax.grid(False)

    vals = pct.to_numpy(dtype=float)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if v >= 0.5:
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=6.9, fontweight="bold" if v >= 5 else "normal", color="white" if v > 48 else "#1B2631")

    ax.set_title("前 12 大 NPD 地层群 × 真实岩性组成热力图（行归一化占比）", fontsize=13.5, fontweight="bold", pad=12)
    _save(fig, out_path)


def plot_04_shetland_recall_fpr(shet_conf_df: pd.DataFrame, out_path: Path) -> None:
    configure_matplotlib_style()
    sub = shet_conf_df[shet_conf_df["scope"] == "shetland_interior_all"].set_index("model").loc[["A", "B", "C", "D", "E"]]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.8), gridspec_kw={"wspace": 0.25})
    fig.subplots_adjust(top=0.81, bottom=0.17)
    fig.suptitle(
        "SHETLAND GP. 内部纯砂岩识别 Recall 与假阳性率（FPR）权衡（n=308,316，真砂岩 3,615）",
        fontsize=13.4,
        fontweight="bold",
        y=0.95,
    )

    # Panel (a): FPR vs Recall trajectory
    ax = axes[0]
    fprs = sub["fpr"].to_numpy(dtype=float) * 100.0
    recs = sub["recall"].to_numpy(dtype=float) * 100.0
    colors = {"A": "#7F8C8D", "B": "#2E86C1", "C": "#16A085", "D": "#F39C12", "E": "#C0392B"}
    ax.plot(fprs, recs, color="#566573", ls="--", lw=1.2, alpha=0.7, zorder=2)
    offsets = {
        "A": (-76, 8),
        "B": (14, -22),
        "C": (-36, 22),
        "D": (16, -2),
        "E": (14, -22),
    }
    for g, fx, ry in zip(["A", "B", "C", "D", "E"], fprs, recs):
        ax.scatter([fx], [ry], s=180, color=colors[g], edgecolors="black", linewidths=0.8, zorder=4)
        ox, oy = offsets[g]
        ax.annotate(
            f"{g} ({fx:.2f}%, {ry:.1f}%)",
            xy=(fx, ry),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
            color=colors[g],
            arrowprops={"arrowstyle": "-", "color": colors[g], "lw": 0.75, "alpha": 0.75},
        )
    ax.annotate("", xy=(fprs[4], recs[4]), xytext=(fprs[3], recs[3]), arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 2.0}, zorder=3)
    ax.set_xlabel("SHETLAND 内部假阳性率 FPR (%)", fontsize=10)
    ax.set_ylabel("SHETLAND 内部砂岩召回率 Recall (%)", fontsize=10)
    ax.set_title("(a) FPR–Recall 消融轨迹（箭头标示 D→E）", fontsize=11.2, fontweight="bold", pad=10)
    ax.set_xlim(0.2, 4.95)
    ax.set_ylim(2, 36)

    # Panel (b): TP / FP bar comparison
    ax2 = axes[1]
    x = np.arange(5)
    w = 0.36
    tps = sub["tp"].to_numpy(dtype=float)
    fps = sub["fp"].to_numpy(dtype=float)
    b1 = ax2.bar(x - w / 2, tps, width=w, color="#27AE60", edgecolor="#186A3B", lw=0.7, label="真砂岩正确识别 TP")
    b2 = ax2.bar(x + w / 2, fps, width=w, color="#E74C3C", edgecolor="#78281F", lw=0.7, label="非砂岩误判砂岩 FP")
    for b in b1:
        v = int(b.get_height())
        ax2.text(b.get_x() + b.get_width() / 2, v + 220, f"{v:,}", ha="center", va="bottom", fontsize=7.6, color="#186A3B", fontweight="bold")
    for b in b2:
        v = int(b.get_height())
        ax2.text(b.get_x() + b.get_width() / 2, v + 220, f"{v:,}", ha="center", va="bottom", fontsize=7.6, color="#78281F", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["A\nRaw", "B\n+物性", "C\n+邻域", "D\n无GROUP", "E\n含GROUP"], fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("采样点数", fontsize=10)
    ax2.set_ylim(0, max(fps) * 1.30)
    ax2.set_title("(b) SHETLAND 内部 TP 与 FP 数量变化", fontsize=11.2, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", ncol=2, fontsize=8.3, frameon=True)

    _save(fig, out_path)


def plot_05_shetland_34_sand_wells(w34_df: pd.DataFrame, out_path: Path) -> None:
    configure_matplotlib_style()
    df = w34_df.sort_values("n_true_sand", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 10.6), sharey=True, gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.14})
    fig.subplots_adjust(left=0.11, right=0.97, top=0.89, bottom=0.07)
    fig.suptitle("34 口含真实砂岩的 SHETLAND 井：模型 A / D / E 逐井对比", fontsize=14.6, fontweight="bold", y=0.955)

    # Panel (a): True sandstone Recall (%)
    ax = axes[0]
    for yi, (_, r) in enumerate(df.iterrows()):
        a_rec, d_rec, e_rec = r["A_recall"] * 100, r["D_recall"] * 100, r["E_recall"] * 100
        ax.plot([min(a_rec, d_rec, e_rec), max(a_rec, d_rec, e_rec)], [yi, yi], color="#BDC3C7", lw=1.2, zorder=1)
    ax.scatter(df["A_recall"] * 100, y, color="#7F8C8D", s=44, marker="o", label="A: Raw", zorder=3)
    ax.scatter(df["D_recall"] * 100, y, color="#F39C12", s=48, marker="^", label="D: 无GROUP", zorder=4)
    ax.scatter(df["E_recall"] * 100, y, color="#C0392B", s=48, marker="s", label="E: 含GROUP", zorder=5)
    ax.set_yticks(y)
    ylabels = [f"{r['WELL']} (n={int(r['n_true_sand'])})" for _, r in df.iterrows()]
    ax.set_yticklabels(ylabels, fontsize=7.6)
    for lbl in ax.get_yticklabels():
        if any(tag in lbl.get_text() for tag in ("25/10-10", "34/12-1")):
            lbl.set_color("#B03A2E")
            lbl.set_fontweight("bold")
    ax.set_xlabel("SHETLAND 内部砂岩召回率 Recall (%)", fontsize=10)
    ax.set_xlim(-3, 103)
    ax.set_title("(a) 逐井真砂岩召回率（按真砂岩点数排序）", fontsize=11.2, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8.8)

    # Panel (b): TP delta (D-A vs E-D)
    ax2 = axes[1]
    h = 0.36
    ax2.barh(y + h / 2, df["D_minus_A_tp"], height=h, color="#F39C12", edgecolor="#7E5109", lw=0.4, label="D − A (无地层增强净变化)")
    ax2.barh(y - h / 2, df["E_minus_D_tp"], height=h, color="#C0392B", edgecolor="#641E16", lw=0.4, label="E − D (仅加入GROUP净变化)")
    ax2.axvline(0, color="#1B2631", lw=0.9)
    ax2.set_xlabel("正确识别真砂岩点数变化 ΔTP", fontsize=10)
    ax2.set_title("(b) 变化拆解：D−A vs E−D", fontsize=11.2, fontweight="bold", pad=8)
    ax2.legend(loc="lower left", fontsize=8.4)

    _save(fig, out_path)


def plot_well_ablation_diagnostic(
    well_df: pd.DataFrame,
    well_id: str,
    title_note: str,
    out_path: Path,
    focus_group: str = "SHETLAND GP.",
    pad_m: float = 40.0,
) -> None:
    """Plot 10-track diagnostic log showing curves, True, A, D, E, and transition/error strip."""
    configure_matplotlib_style()
    df = well_df.sort_values("DEPTH_MD").copy()
    seg = df[df["GROUP"] == focus_group]
    if not seg.empty:
        lo = float(seg["DEPTH_MD"].min()) - pad_m
        hi = float(seg["DEPTH_MD"].max()) + pad_m
        df = df[df["DEPTH_MD"].between(lo, hi)].copy()
    df = df.dropna(subset=["DEPTH_MD"]).reset_index(drop=True)

    d_min, d_max = float(df["DEPTH_MD"].min()), float(df["DEPTH_MD"].max())
    depth = df["DEPTH_MD"].to_numpy(dtype=float)

    fig, axes = plt.subplots(
        1,
        10,
        figsize=(18.4, 10.6),
        sharey=True,
        gridspec_kw={"width_ratios": [0.95, 1.15, 0.85, 1.05, 0.56, 0.56, 0.56, 0.56, 0.44, 0.42], "wspace": 0.14},
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.81, bottom=0.115)
    fig.suptitle(f"{well_id} {focus_group} 典型井段五组消融综合诊断图 — {title_note}", fontsize=14.2, fontweight="bold", y=0.955)

    def _top(ax_t, label, color, xlim, ticks=None, log=False):
        if log:
            ax_t.set_xscale("log")
        ax_t.set_xlim(*xlim)
        if ticks is not None:
            ax_t.set_xticks(ticks)
        ax_t.xaxis.set_label_position("top")
        ax_t.xaxis.tick_top()
        ax_t.set_xlabel(label, color=color, fontsize=7.6, fontweight="bold", labelpad=4)
        ax_t.tick_params(axis="x", colors=color, labelsize=6.5)

    # Track 1: GR
    ax = axes[0]
    _top(ax, "GR\n(API)", "#1E8449", (0, 150), [0, 75, 150])
    gr = df["GR"].to_numpy(dtype=float)
    ax.plot(gr, depth, color="#1E8449", lw=0.72)
    ax.fill_betweenx(depth, gr, 75.0, where=(gr <= 75.0), color="#F9E79F", alpha=0.5, interpolate=True)
    ax.set_ylabel("测深 MD (m)", fontsize=10, fontweight="bold")
    ax.set_ylim(d_max, d_min)

    # Track 2: RHOB & NPHI
    ax = axes[1]
    _top(ax, "RHOB (g/cm³)", "#CB4335", (1.95, 2.95), [2.0, 2.5, 2.9])
    rhob = df["RHOB"].to_numpy(dtype=float)
    ax.plot(rhob, depth, color="#CB4335", lw=0.7)
    ax_n = ax.twiny()
    ax_n.spines["top"].set_position(("outward", 24))
    ax_n.spines["top"].set_edgecolor("#2471A3")
    ax_n.set_xlim(0.45, -0.15)
    ax_n.set_xticks([0.4, 0.2, 0.0])
    ax_n.tick_params(axis="x", colors="#2471A3", labelsize=6.4, pad=1)
    ax_n.set_xlabel("NPHI (v/v)", color="#2471A3", fontsize=7.2, fontweight="bold", labelpad=2)
    ax_n.grid(False)
    nphi = df["NPHI"].to_numpy(dtype=float)
    ax_n.plot(nphi, depth, color="#2471A3", lw=0.65, ls="--")

    # Track 3: PEF
    ax = axes[2]
    _top(ax, "PEF\n(b/e)", "#D35400", (0, 10), [0, 5, 10])
    ax.plot(df["PEF"].to_numpy(dtype=float), depth, color="#D35400", lw=0.7)
    ax.axvline(1.81, color="#B7950B", ls=":", lw=0.8)
    ax.axvline(5.08, color="#1F618D", ls=":", lw=0.8)

    # Track 4: RT (RDEP + RMED)
    ax = axes[3]
    _top(ax, "RT\n(ohm·m)", "#C0392B", (0.2, 2000), [0.2, 2, 20, 200], log=True)
    ax.set_xticklabels(["0.2", "2", "20", "200"])
    rdep = np.where(df["RDEP"] > 0, df["RDEP"], np.nan)
    rmed = np.where(df["RMED"] > 0, df["RMED"], np.nan)
    ax.plot(rdep, depth, color="#C0392B", lw=0.72, label="RDEP")
    ax.plot(rmed, depth, color="#2471A3", lw=0.58, ls="--", label="RMED")

    # Raster helper
    n_grid = 1400
    g_depths = np.linspace(d_min, d_max, n_grid)
    idx = np.clip(np.searchsorted(depth, g_depths, side="left"), 0, len(depth) - 1)
    present_codes: set[int] = set()

    def _lith_strip(ax_t, col: str, title: str) -> None:
        ax_t.set_xlim(0, 1)
        ax_t.set_xticks([])
        ax_t.xaxis.set_label_position("top")
        ax_t.set_xlabel(title, fontsize=7.6, fontweight="bold", labelpad=6)
        ax_t.grid(False)
        arr = df[col].to_numpy(dtype=float)[idx]
        rgb = np.ones((n_grid, 1, 3), dtype=float)
        for r, cv in enumerate(arr):
            if np.isfinite(cv):
                ci = int(round(cv))
                if ci in LITHOLOGY_INFO:
                    rgb[r, 0, :] = mcolors.to_rgb(LITHOLOGY_INFO[ci]["color"])
                    present_codes.add(ci)
        ax_t.imshow(rgb, aspect="auto", extent=[0, 1, d_max, d_min], interpolation="nearest")

    _lith_strip(axes[4], "TRUE_CODE", "真实\nTrue")
    _lith_strip(axes[5], "PRED_A", "A\nRaw")
    _lith_strip(axes[6], "PRED_D", "D\n无GRP")
    _lith_strip(axes[7], "PRED_E", "E\n含GRP")

    # Track 9: Sandstone error / transition audit
    ax_e = axes[8]
    ax_e.set_xlim(0, 1)
    ax_e.set_xticks([])
    ax_e.xaxis.set_label_position("top")
    ax_e.set_xlabel("砂岩误判\n定位", fontsize=7.2, fontweight="bold", labelpad=6)
    ax_e.grid(False)
    t_arr = df["TRUE_CODE"].to_numpy(dtype=int)[idx]
    a_arr = df["PRED_A"].to_numpy(dtype=int)[idx]
    d_arr = df["PRED_D"].to_numpy(dtype=int)[idx]
    e_arr = df["PRED_E"].to_numpy(dtype=int)[idx]
    rgb_e = np.ones((n_grid, 1, 3), dtype=float)
    for r in range(n_grid):
        is_ts = (t_arr[r] == SANDSTONE_CODE)
        a_s = (a_arr[r] == SANDSTONE_CODE)
        d_s = (d_arr[r] == SANDSTONE_CODE)
        e_s = (e_arr[r] == SANDSTONE_CODE)
        if is_ts and (not e_s) and d_s:
            rgb_e[r, 0, :] = mcolors.to_rgb("#E74C3C")  # True sand missed by E, rescued by D (no GROUP)
        elif is_ts and (not e_s) and a_s:
            rgb_e[r, 0, :] = mcolors.to_rgb("#F39C12")  # True sand hit by A, missed by both D & E
        elif (not is_ts) and (e_s or a_s):
            rgb_e[r, 0, :] = mcolors.to_rgb("#8E44AD")  # Sandstone false positive by A or E
        elif t_arr[r] == e_arr[r]:
            rgb_e[r, 0, :] = mcolors.to_rgb("#ABEBC6")  # E correct
        else:
            rgb_e[r, 0, :] = mcolors.to_rgb("#D5D8DC")  # Non-sand mismatch
    ax_e.imshow(rgb_e, aspect="auto", extent=[0, 1, d_max, d_min], interpolation="nearest")

    # Track 10: SHETLAND span indicator
    ax_g = axes[9]
    ax_g.set_xlim(0, 1)
    ax_g.set_xticks([])
    ax_g.xaxis.set_label_position("top")
    ax_g.set_xlabel("地层", fontsize=7.2, fontweight="bold", labelpad=6)
    ax_g.grid(False)
    g_arr = df["GROUP"].astype(str).to_numpy()[idx]
    rgb_g = np.ones((n_grid, 1, 3), dtype=float)
    for r in range(n_grid):
        rgb_g[r, 0, :] = mcolors.to_rgb("#AED6F1") if g_arr[r] == focus_group else mcolors.to_rgb("#EAEDED")
    ax_g.imshow(rgb_g, aspect="auto", extent=[0, 1, d_max, d_min], interpolation="nearest")
    if not seg.empty:
        s_lo, s_hi = float(seg["DEPTH_MD"].min()), float(seg["DEPTH_MD"].max())
        for ax_t in axes[:9]:
            ax_t.axhline(s_lo, color="#1F618D", lw=1.0, ls="--")
            ax_t.axhline(s_hi, color="#1F618D", lw=1.0, ls="--")
        ax_g.text(0.5, (s_lo + s_hi) / 2.0, "SHETLAND", rotation=90, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#154360")

    for ax_t in axes[1:]:
        ax_t.tick_params(axis="y", left=False)

    legend_codes = [c for c in LITHOLOGY_ORDER if c in present_codes]
    patches = [mpatches.Patch(facecolor=LITHOLOGY_INFO[c]["color"], edgecolor="#34495E", lw=0.4, label=LITHOLOGY_INFO[c]["cn"]) for c in legend_codes]
    patches += [
        mpatches.Patch(facecolor="#E74C3C", label="真砂岩: D正确/E漏判"),
        mpatches.Patch(facecolor="#F39C12", label="真砂岩: A正确/D与E均漏"),
        mpatches.Patch(facecolor="#8E44AD", label="非砂岩: 假阳性(A或E)"),
        mpatches.Patch(facecolor="#ABEBC6", label="E预测正确"),
    ]
    fig.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.51, 0.012), ncol=6, fontsize=7.9)
    _save(fig, out_path)


def plot_09_per_group_delta_d_to_e(per_group_df: pd.DataFrame, out_path: Path) -> None:
    configure_matplotlib_style()
    df = per_group_df.head(12).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df))
    short_names = [f"{r['GROUP'].replace(' GP.', '')} (n={int(r['n_samples']):,})" for _, r in df.iterrows()]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 6.8), sharey=True, gridspec_kw={"wspace": 0.16})
    fig.subplots_adjust(left=0.145, right=0.97, top=0.82, bottom=0.14)
    fig.suptitle("各主要地层群仅加入 GROUP_CODE（D → E）前后的盲测性能变化", fontsize=14.2, fontweight="bold", y=0.95)

    specs = [
        ("delta_acc_E_minus_D_pp", "ΔAccuracy (个百分点)", "#27AE60", "#C0392B", True, "(a) 准确率变化（右=变好）"),
        ("delta_sand_f1_E_minus_D_pp", "ΔSandstone-F1 (个百分点)", "#27AE60", "#C0392B", True, "(b) 纯砂岩 F1 变化（右=变好）"),
        ("delta_pen_E_minus_D", "ΔFORCE 平均惩罚代价", "#C0392B", "#27AE60", False, "(c) 惩罚代价变化（左=变好）"),
    ]
    for ax, (col, xlabel, pos_c, neg_c, pos_good, title) in zip(axes, specs):
        vals = df[col].to_numpy(dtype=float)
        colors = [pos_c if v >= 0 else neg_c for v in vals]
        bars = ax.barh(y, vals, color=colors, edgecolor="#2C3E50", lw=0.5)
        ax.axvline(0, color="#1B2631", lw=0.9)
        vmax = max(float(np.max(np.abs(vals))), 1e-3)
        ax.set_xlim(-vmax * 1.38, vmax * 1.38)
        for b, v in zip(bars, vals):
            fmt = f"{v:+.2f}" if "pp" in col else f"{v:+.3f}"
            offset = vmax * 0.04 if v >= 0 else -vmax * 0.04
            ax.text(v + offset, b.get_y() + b.get_height() / 2, fmt, va="center", ha="left" if v >= 0 else "right", fontsize=7.2, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9.6)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(short_names, fontsize=8.3, fontweight="bold")
    _save(fig, out_path)


def plot_10_shetland_matched_fp_diagnostic(
    comp_df: pd.DataFrame,
    summary: dict[str, object],
    out_path: Path,
) -> None:
    """Plot V2.2.1 SHETLAND matched-FP Recall comparison (pooled + per-fold FPR=1%)."""
    configure_matplotlib_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(15.4, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.22}
    )
    fig.subplots_adjust(top=0.81, bottom=0.20, left=0.06, right=0.97)
    fig.suptitle(
        "SHETLAND GP. 等误报对齐与分折排序诊断（D 无GROUP vs E 含GROUP）",
        fontsize=14.2,
        fontweight="bold",
        y=0.945,
    )

    # Panel (a): Pooled matched-FP Recall (%) at FP=2,570 and FP=10,931
    ax = axes[0]
    pooled = comp_df[(comp_df["范围"] == "全部折合并") & (comp_df["误报上限"].notna())].copy()
    pooled["limit_int"] = pooled["误报上限"].astype(int)

    budgets = [2570, 10931]
    centers = np.array([0.0, 1.15])
    w = 0.20
    series_specs = [
        ("D", "砂岩分数", "D: 砂岩概率", "#5DADE2", "#1F618D", -1.5 * w),
        ("D", "砂岩与最强竞争类分差", "D: 分差 (10,931=argmax)", "#F39C12", "#7E5109", -0.5 * w),
        ("E", "砂岩分数", "E: 砂岩概率", "#E59866", "#935116", 0.5 * w),
        ("E", "砂岩与最强竞争类分差", "E: 分差 (2,570=argmax)", "#C0392B", "#641E16", 1.5 * w),
    ]
    for model, rule, label, fc, ec, offset in series_specs:
        vals = []
        tps = []
        for b in budgets:
            row = pooled[(pooled["模型"] == model) & (pooled["规则"] == rule) & (pooled["limit_int"] == b)].iloc[0]
            vals.append(float(row["召回率"]) * 100.0)
            tps.append(int(row["正确识别砂岩"]))
        bars = ax.bar(centers + offset, vals, width=w * 0.92, color=fc, edgecolor=ec, lw=0.7, label=label)
        for bar, v, tp in zip(bars, vals, tps):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.55,
                f"{v:.1f}%\n({tp})",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color=ec,
            )

    ax.set_xticks(centers)
    ax.set_xticklabels(
        ["FP = 2,570\n(FPR = 0.84%, 对齐 E 默认)", "FP = 10,931\n(FPR = 3.59%, 对齐 D 默认)"],
        fontsize=8.9,
        fontweight="bold",
    )
    ax.set_ylabel("SHETLAND 内部砂岩召回率 Recall (%)", fontsize=10)
    ax.set_ylim(0, 36.5)
    ax.set_title("(a) 全部折合并等误报召回率对比（真砂岩 3,615）", fontsize=11.1, fontweight="bold", pad=10)
    ax.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True)

    # Panel (b): Per-fold FPR=1.0% matched-FP Recall (%) using margin rule
    ax2 = axes[1]
    fold_stats = {int(d["fold"]): d for d in summary["fold_stats"]}  # type: ignore[index]
    fold_ids = sorted(fold_stats.keys())
    fx = np.arange(len(fold_ids))
    wf = 0.36
    d_recs, d_tps, e_recs, e_tps = [], [], [], []
    for k in fold_ids:
        sub_f = comp_df[(comp_df["范围"] == f"折{k}") & (comp_df["规则"] == "砂岩与最强竞争类分差")]
        rd = sub_f[sub_f["模型"] == "D"].iloc[0]
        re = sub_f[sub_f["模型"] == "E"].iloc[0]
        d_recs.append(float(rd["召回率"]) * 100.0)
        d_tps.append(int(rd["正确识别砂岩"]))
        e_recs.append(float(re["召回率"]) * 100.0)
        e_tps.append(int(re["正确识别砂岩"]))

    ax2.axvspan(-0.48, 0.48, color="#FADBD8", alpha=0.45, zorder=0, label="折0 (含25/10-10与34/2-4)")
    bd = ax2.bar(fx - wf / 2, d_recs, width=wf, color="#F39C12", edgecolor="#7E5109", lw=0.7, label="D: 分差 (无GROUP)", zorder=3)
    be = ax2.bar(fx + wf / 2, e_recs, width=wf, color="#C0392B", edgecolor="#641E16", lw=0.7, label="E: 分差 (含GROUP)", zorder=3)
    for bars, tps, ec in ((bd, d_tps, "#7E5109"), (be, e_tps, "#641E16")):
        for bar, tp in zip(bars, tps):
            v = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.6,
                f"{v:.1f}%\n({tp})",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=ec,
            )

    f_labels = [
        f"折{k}\n(砂岩={int(fold_stats[k]['n_true_sand'])})"
        for k in fold_ids
    ]
    ax2.set_xticks(fx)
    ax2.set_xticklabels(f_labels, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, 39.5)
    ax2.set_ylabel("折内砂岩召回率 Recall (%)", fontsize=10)
    ax2.set_title("(b) 分折 FPR ≈ 1.0% 对齐对比（折1–4 均 E > D）", fontsize=11.1, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", fontsize=7.9, frameon=True)

    gap = summary["pooled_gap_decomposition_at_fp10931"]  # type: ignore[index]
    pen = summary["force_penalty_comparison"]  # type: ignore[index]
    share_pct = float(gap["operating_point_shift_share"]) * 100.0
    fig.text(
        0.5,
        0.032,
        (
            f"注：观察性事后诊断（利用验证折真实标签对齐误报上限，非可部署阈值）。"
            f"对齐 FP=10,931 后，D→E 差距由 {int(gap['raw_gap_E_minus_D'])} 缩至 "
            f"{int(gap['residual_ranking_gap_E_minus_D'])}（工作点偏移占 {share_pct:.1f}%）；"
            f"E 惩罚代价 ({float(pen['E_shifted_to_FP10931_mean_penalty']):.4f}) 仍优于 D ({float(pen['D_argmax_mean_penalty']):.4f})。"
        ),
        ha="center",
        va="center",
        fontsize=8.3,
        color="#2C3E50",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#F8F9F9", "edgecolor": "#BDC3C7", "lw": 0.7},
    )

    _save(fig, out_path)


def generate_all_v2_2_figures(
    summary_df: pd.DataFrame,
    per_lith_df: pd.DataFrame,
    oof_ab: pd.DataFrame,
    shet_conf_df: pd.DataFrame,
    w34_df: pd.DataFrame,
    per_group_df: pd.DataFrame,
    joined_wells: dict[str, pd.DataFrame],
    out_dir: Path = V2_2_FIGURES_DIR,
) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [
        out / "01_ablation_overall_performance.png",
        out / "02_ablation_12lithology_f1_heatmap.png",
        out / "03_group_lithology_composition_heatmap.png",
        out / "04_shetland_recall_vs_fpr_tradeoff.png",
        out / "05_shetland_34_sand_wells_comparison.png",
        out / "06_well_25_10_10_shetland_diagnostic.png",
        out / "07_well_34_12_1_shetland_diagnostic.png",
        out / "08_well_15_9_14_shetland_positive_case.png",
        out / "09_per_group_delta_d_to_e.png",
    ]
    plot_01_ablation_overall(summary_df, paths[0])
    plot_02_12lithology_f1_heatmap(per_lith_df, paths[1])
    plot_03_group_lithology_composition(oof_ab, paths[2])
    plot_04_shetland_recall_fpr(shet_conf_df, paths[3])
    plot_05_shetland_34_sand_wells(w34_df, paths[4])
    plot_well_ablation_diagnostic(joined_wells["25/10-10"], "25/10-10", "典型砂岩漏判案例", paths[5])
    plot_well_ablation_diagnostic(joined_wells["34/12-1"], "34/12-1", "极端砂岩全漏判案例", paths[6])
    plot_well_ablation_diagnostic(joined_wells["15/9-14"], "15/9-14", "减少假阳性正面案例", paths[7])
    plot_09_per_group_delta_d_to_e(per_group_df, paths[8])
    return paths
