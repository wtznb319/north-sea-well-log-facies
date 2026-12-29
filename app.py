"""Interactive Streamlit workbench for FORCE 2020 well-log evaluation and blind-well AI audit.

Launch locally:
    .venv\\Scripts\\streamlit.exe run app.py
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, PROCESSED_DIR
from src.data_loader import load_lithostratigraphy, load_single_well
from src.petrophysics import evaluate_well_petrophysics
from src.plotting import (
    plot_blind_well_error_audit,
    plot_petrophysics_log,
    plot_single_well_composite,
)

st.set_page_config(
    page_title="北海测井岩相智能识别与储层评价工作台",
    page_icon="🛢️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def _load_group_tops() -> pd.DataFrame:
    return load_lithostratigraphy("group")


@st.cache_data(show_spinner=False)
def _load_well_summary() -> pd.DataFrame | None:
    p = PROCESSED_DIR / "well_summary.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def _load_block15_summary() -> pd.DataFrame | None:
    p = PROCESSED_DIR / "block_15_9_reservoir_summary.csv"
    return pd.read_csv(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def _load_phase3_results() -> dict | None:
    p = PROCESSED_DIR / "phase3_results.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


@st.cache_data(show_spinner=False)
def _load_well_data(well_id: str) -> pd.DataFrame:
    return load_single_well(well_id, group_tops_df=_load_group_tops())


def main() -> None:
    st.title("🛢️ 挪威北海测井岩相智能识别与储层评价工作台")
    st.caption(
        "基于 FORCE 2020 公开真实油田数据集（118 口井 · 1,431,383 采样点） | "
        "测井质控 · 经典岩石物理 · 连井对比 · 防数据泄露盲井 XGBoost & TreeSHAP"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 单井测井与岩石物理",
            "🗺️ Block 15/9 五井连井对比",
            "🤖 防泄露盲井 AI 与 SHAP",
            "🔍 15/9-14 盲井诊断审计",
        ]
    )

    # ---------------- Tab 1: Interactive Single-Well Explorer ----------------
    with tab1:
        st.subheader("单井综合测井柱状图 & 截止值敏感性实时分析")
        ws = _load_well_summary()
        raw_las_dir = PROJECT_ROOT / "data" / "raw" / "las"
        if ws is None or not raw_las_dir.exists():
            st.warning(
                "尚未检测到本地缓存或 `.las` 原始数据。请先下载 FORCE 2020 数据集（见 `README.md`）并运行 "
                "`notebooks/01_data_qc_and_eda.ipynb` 构建缓存。"
            )
            st.image(str(FIGURES_DIR / "02b_well_15_9_14_reservoir_zoom.png"), width="stretch")
        else:
            priority = ["15/9-14", "15/9-23", "15/9-15", "15/9-13", "15/9-17", "16/7-6", "34/10-35", "16/4-1"]
            available = ws["well_id"].tolist()
            options = [w for w in priority if w in available] + [w for w in available if w not in priority]

            col_ctrl1, col_ctrl2, col_ctrl3, col_ctrl4 = st.columns([1.3, 1.2, 1.1, 1.1])
            with col_ctrl1:
                well_id = st.selectbox("选择井名", options=options, index=0)
            with col_ctrl2:
                plot_mode = st.radio(
                    "图件模式",
                    ["6 道综合测井柱状图", "5 道岩石物理与截止值对比"],
                    horizontal=True,
                )
            with col_ctrl3:
                vsh_cut = st.slider("Vsh 截止值 (≤)", 0.15, 0.65, 0.40, 0.05)
            with col_ctrl4:
                phi_cut = st.slider("φe 截止值 (≥)", 0.04, 0.25, 0.10, 0.01)

            raw_w = _load_well_data(well_id)
            eval_w = evaluate_well_petrophysics(raw_w, vsh_cutoff=vsh_cut, phi_cutoff=phi_cut)
            d_min_all = int(eval_w["DEPTH_MD"].min())
            d_max_all = int(eval_w["DEPTH_MD"].max())
            default_lo = max(d_min_all, 2350) if d_max_all > 2600 else d_min_all
            depth_range = st.slider(
                "选择展示深度区间 MD (m)",
                min_value=d_min_all,
                max_value=d_max_all,
                value=(default_lo, d_max_all),
                step=10,
            )

            sub = eval_w[
                eval_w["DEPTH_MD"].between(depth_range[0], depth_range[1])
                & eval_w["LITHOLOGY_CODE"].notna()
            ]
            if not sub.empty:
                ts = sub["LITHOLOGY_CODE"] == 30000
                fl = sub["NET_RES_CLASTIC_CUTOFF"].fillna(False)
                tp = int((fl & ts).sum())
                prec = tp / max(int(fl.sum()), 1) * 100.0
                rec = tp / max(int(ts.sum()), 1) * 100.0
                shet_fp = int((fl & (sub["GROUP"] == "SHETLAND GP.")).sum())
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("截止值圈定点数", f"{int(fl.sum()):,} ({int(fl.sum())*0.152:.1f} m)")
                k2.metric("纯砂岩精确率 (Precision)", f"{prec:.1f}%")
                k3.metric("纯砂岩召回率 (Recall)", f"{rec:.1f}%")
                k4.metric("SHETLAND 灰岩假阳性", f"{shet_fp:,} 点")

            tops = _load_group_tops()
            if plot_mode == "6 道综合测井柱状图":
                fig = plot_single_well_composite(
                    well_df=eval_w,
                    well_id=well_id,
                    group_tops=tops,
                    depth_range=depth_range,
                    title_suffix=f"交互查看 ({depth_range[0]}–{depth_range[1]} m)",
                )
            else:
                fig = plot_petrophysics_log(
                    well_df=eval_w,
                    well_id=well_id,
                    group_tops=tops,
                    depth_range=depth_range,
                    vsh_cutoff=vsh_cut,
                    phi_cutoff=phi_cut,
                )
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    # ---------------- Tab 2: Block 15/9 Correlation ----------------
    with tab2:
        st.subheader("Block 15/9 五井连井地层与砂体对比（W → NE，31.1 km）")
        st.markdown(
            "- **古新世 `ROGALAND GP.`（Heimdal 海底扇）**：净砂厚由 `104.7 m`（`15/9-14`）骤减并尖灭至 **`0.0 m`（`15/9-15`）**，向北东再次厚层发育。\n"
            "- **上侏罗统 `VIKING GP.`（Draupne 暗色泥岩）**：全区连续覆盖，现今埋深向北东构造抬升约 **464 m**。\n"
            "- **中侏罗统 `VESTLAND GP.`**：`15/9-14` 净砂 `185.3 m`，但在 `15/9-15` 受不整合剥蚀缺失。"
        )
        p05 = FIGURES_DIR / "05_well_correlation_block_15_9.png"
        p06 = FIGURES_DIR / "06_block_15_9_heterogeneity.png"
        if p05.exists():
            st.image(str(p05), caption="以 SHETLAND GP. Top 拉平的五井连井对比剖面", width="stretch")
        if p06.exists():
            st.image(str(p06), caption="Block 15/9 主力地层岩石物理与储层非均质性定量评价", width="stretch")

        b15 = _load_block15_summary()
        if b15 is not None:
            st.markdown("#### 储层参数定量汇总表")
            selected_groups = st.multiselect(
                "筛选地层群",
                options=sorted(b15["GROUP"].unique().tolist()),
                default=["ROGALAND GP.", "SHETLAND GP.", "VIKING GP.", "VESTLAND GP."],
            )
            st.dataframe(b15[b15["GROUP"].isin(selected_groups)], width="stretch", hide_index=True)

    # ---------------- Tab 3: Blind-Well AI Benchmark & SHAP ----------------
    with tab3:
        st.subheader("防数据泄露验证、118 口井盲测模型对比与精确 TreeSHAP")
        p3 = _load_phase3_results()
        if p3 is None:
            st.info("未检测到 `data/processed/phase3_results.pkl` 缓存，以下直接展示已生成的开源高清成果图件。")
        else:
            leak = p3["leakage_df"]
            naive, blind = leak.iloc[0], leak.iloc[1]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("随机划分虚高 Accuracy", f"+{(naive['accuracy']-blind['accuracy'])*100:.1f}%")
            c2.metric("随机划分虚高 Macro-F1", f"+{(naive['macro_f1']-blind['macro_f1'])*100:.1f}%")
            best = p3["benchmark_df"].iloc[-1]
            c3.metric("XGB-Geo 盲测 Macro-F1", f"{best['macro_f1']*100:.1f}%")
            c4.metric("FORCE 平均惩罚代价 ↓", f"{best['mean_penalty']:.3f}")

            st.markdown("#### 全量 118 口井 5 折盲井模型对比表")
            bd = p3["benchmark_df"].copy()
            bd["model"] = bd["model"].str.replace("\n", " ", regex=False)
            for col in ("accuracy", "weighted_f1", "macro_f1", "sandstone_f1"):
                bd[col] = (bd[col] * 100).round(2)
            bd["mean_penalty"] = bd["mean_penalty"].round(4)
            st.dataframe(bd, width="stretch", hide_index=True)

        for img_name, cap in [
            ("07_model_benchmark_and_leakage.png", "数据泄露警示对照与 4 模型盲井基准"),
            ("08_confusion_and_penalty_matrix.png", "归一化混淆矩阵与 Top 10 惩罚代价误差对"),
            ("09_shap_feature_importance.png", "XGBoost 精确 TreeSHAP 岩石物理可解释性分析"),
        ]:
            fp = FIGURES_DIR / img_name
            if fp.exists():
                st.image(str(fp), caption=cap, width="stretch")

        if p3 is not None:
            st.markdown("#### Top 10 地质惩罚代价误差对")
            st.dataframe(p3["error_pairs_df"].head(10), width="stretch", hide_index=True)

    # ---------------- Tab 4: Blind Well 15/9-14 Audit ----------------
    with tab4:
        st.subheader("示范井 15/9-14 100% 盲井诊断与传统截止值法正面对比")
        p3 = _load_phase3_results()
        if p3 is None:
            st.info("未检测到 `data/processed/phase3_results.pkl`，直接展示高清盲井诊断成图。")
            p10 = FIGURES_DIR / "10_blind_well_15_9_14_error_audit.png"
            if p10.exists():
                st.image(str(p10), width="stretch")
        else:
            w14 = p3["blind_15_9_14_df"]
            sub14 = w14[(w14["DEPTH_MD"] >= 2350.0) & (w14["LITHOLOGY_CODE"].notna())].copy()
            ts = sub14["LITHOLOGY_CODE"] == 30000
            p2 = sub14["NET_RES_CLASTIC_CUTOFF"].fillna(False)
            p3m = sub14["PRED_CODE_GEO"] == 30000

            def _stats(mask: pd.Series) -> tuple[float, float, float, int]:
                tp = int((mask & ts).sum())
                prec = tp / max(int(mask.sum()), 1) * 100.0
                rec = tp / max(int(ts.sum()), 1) * 100.0
                f1 = 2 * prec * rec / max(prec + rec, 1e-9)
                sfp = int((mask & (sub14["GROUP"] == "SHETLAND GP.")).sum())
                return prec, rec, f1, sfp

            p2_prec, p2_rec, p2_f1, p2_sfp = _stats(p2)
            p3_prec, p3_rec, p3_f1, p3_sfp = _stats(p3m)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("砂岩精确率 (盲井 XGB)", f"{p3_prec:.1f}%", delta=f"+{p3_prec-p2_prec:.1f}% vs 截止值")
            k2.metric("砂岩召回率 (盲井 XGB)", f"{p3_rec:.1f}%", delta=f"{p3_rec-p2_rec:+.1f}% vs 截止值")
            k3.metric("砂岩 F1 (盲井 XGB)", f"{p3_f1:.1f}%", delta=f"+{p3_f1-p2_f1:.1f}% vs 截止值")
            k4.metric("SHETLAND 灰岩假阳性", f"{p3_sfp} 点", delta=f"{p3_sfp-p2_sfp} 点 vs 截止值")

            z_range = st.slider(
                "缩放盲井诊断深度区间 MD (m)",
                min_value=2350,
                max_value=3575,
                value=(2350, 3575),
                step=10,
            )
            fig10 = plot_blind_well_error_audit(
                blind_w14_df=w14,
                group_tops=_load_group_tops(),
                well_id="15/9-14",
                depth_range=(float(z_range[0]), float(z_range[1])),
            )
            st.pyplot(fig10, width="stretch")
            plt.close(fig10)


if __name__ == "__main__":
    main()
