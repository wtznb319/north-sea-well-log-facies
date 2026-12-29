"""Interactive Streamlit workbench for FORCE 2020 well-log evaluation and blind-well AI audit.

Launch locally:
    .venv\\Scripts\\streamlit.exe run app.py
"""

from __future__ import annotations

import math
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_PHI_CUTOFF,
    DEFAULT_VSH_CUTOFF,
    FIGURES_DIR,
    PHASE3_V1_CACHE_PATH,
    PHASE3_V2_CACHE_PATH,
    PROCESSED_DIR,
    SANDSTONE_CODE,
    SHOWCASE_DEPTH_RANGE,
    SHOWCASE_WELL,
)
from src.data_loader import load_lithostratigraphy, load_single_well
from src.evaluation import (
    compare_cutoff_proxy_vs_ml_sandstone,
    evaluate_binary_lithology_audit,
    evaluate_candidate_reservoir_screening,
)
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
def _load_phase3_results() -> tuple[dict | None, str]:
    """Load V2.0 controlled cache when available; otherwise fall back to preserved V1.0 cache."""
    if PHASE3_V2_CACHE_PATH.exists():
        with open(PHASE3_V2_CACHE_PATH, "rb") as f:
            return pickle.load(f), "v2.0"
    if PHASE3_V1_CACHE_PATH.exists():
        with open(PHASE3_V1_CACHE_PATH, "rb") as f:
            return pickle.load(f), "v1.0"
    return None, "none"


def _fmt_pct(val: float, digits: int = 1) -> str:
    return "N/A" if val is None or not np.isfinite(val) else f"{val * 100.0:.{digits}f}%"


@st.cache_data(show_spinner=False)
def _load_well_data(well_id: str) -> pd.DataFrame:
    return load_single_well(well_id, group_tops_df=_load_group_tops())


def main() -> None:
    st.title("🛢️ 挪威北海测井岩相智能识别与储层评价工作台")
    ws_meta = _load_well_summary()
    if ws_meta is not None and {"well_id", "labeled_rows"}.issubset(ws_meta.columns):
        cap_stats = f"当前缓存：{len(ws_meta)} 口井 · {int(ws_meta['labeled_rows'].sum()):,} 条有效岩相标注采样点"
    else:
        cap_stats = "基于 FORCE 2020 公开真实油田测井数据集（离线解释工作台）"
    st.caption(
        f"{cap_stats} | 测井质控 · 经典岩石物理 · 连井对比 · 防数据泄露盲井 XGBoost & TreeSHAP"
    )
    st.info(
        "科研口径说明（V2.0）：本项目特征工程基于单井完整曲线统计与中心滑窗，属于**完整测井资料条件下的离线解释**，"
        "不等同于随钻实时预测（LWD/MWD）；缺乏井斜与地层倾角数据时，所有纵向长度均为**累计测深井段长度（MD）**，"
        "并非地层真厚度（TST）。"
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
                vsh_cut = st.slider("Vsh 截止值 (≤)", 0.15, 0.65, DEFAULT_VSH_CUTOFF, 0.05)
            with col_ctrl4:
                phi_cut = st.slider("φe 截止值 (≥)", 0.04, 0.25, DEFAULT_PHI_CUTOFF, 0.01)

            raw_w = _load_well_data(well_id)
            eval_w = evaluate_well_petrophysics(raw_w, vsh_cutoff=vsh_cut, phi_cutoff=phi_cut)
            d_min_all = int(math.floor(float(eval_w["DEPTH_MD"].min())))
            d_max_all = int(math.ceil(float(eval_w["DEPTH_MD"].max())))
            default_lo = max(d_min_all, int(SHOWCASE_DEPTH_RANGE[0])) if d_max_all > 2600 else d_min_all
            depth_range = st.slider(
                "选择展示深度区间 MD (m)",
                min_value=d_min_all,
                max_value=d_max_all,
                value=(default_lo, d_max_all),
                step=10,
            )

            scr = evaluate_candidate_reservoir_screening(
                eval_w, flag_col="CANDIDATE_RES_CUTOFF", depth_range=depth_range
            )
            audit = evaluate_binary_lithology_audit(
                eval_w,
                pred_mask=eval_w["CANDIDATE_RES_CUTOFF"],
                target_code=SANDSTONE_CODE,
                target_group="SHETLAND GP.",
                depth_range=depth_range,
                task_type="cutoff_as_sandstone_proxy_audit",
            )
            if audit["n_eval"] > 0:
                st.markdown("**① 候选储层物性筛选（不等于纯砂岩岩性分类）**")
                s1, s2, s3 = st.columns(3)
                s1.metric("候选储层累计 MD 长度", f"{scr['candidate_reservoir_md_m']:.1f} m", help="非地层真厚度 TST")
                s2.metric("有效测井覆盖 MD 长度", f"{scr['valid_log_md_m']:.1f} m")
                s3.metric("占有效测井井段比例", _fmt_pct(scr["candidate_share_of_valid_log"], 1))

                st.markdown("**② 若误将上述物性截止值作为纯砂岩（30000）代理指标的局限性审计**")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("精确率 / FDR", f"{_fmt_pct(audit['precision'], 1)} / {_fmt_pct(audit['fdr'], 1)}")
                k2.metric("召回率 / FPR", f"{_fmt_pct(audit['recall'], 1)} / {_fmt_pct(audit['fpr'], 1)}")
                k3.metric("SHETLAND 非砂岩误判", f"{audit['group_non_target_fp']:,} 点")
                k4.metric(
                    "灰岩 / 白垩岩 / 纯碳酸盐误判",
                    f"{audit['group_limestone_fp']} / {audit['group_chalk_fp']} / {audit['group_carbonate_fp']}",
                )
                st.caption(
                    f"TP={audit['tp']:,}, FP={audit['fp']:,}, TN={audit['tn']:,}, FN={audit['fn']:,} | "
                    f"SHETLAND 误判占预测阳性 {_fmt_pct(audit['group_fp_share_of_pred_pos'], 2)}，"
                    f"占全部 FP {_fmt_pct(audit['group_fp_share_of_all_fp'], 2)}，"
                    f"SHETLAND 内部误判率 {_fmt_pct(audit['group_fpr'], 2)}（含泥灰岩 {audit['group_marl_fp']} 点）。"
                )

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
        st.caption(
            "注：以下展示的 V1.0 历史汇总表与图件按固定步长（0.152 m/有效标注点）估算；"
            "V2.0 代码已升级为考虑缺测间隔与重复深度的累计测深（MD）井段长度积分，待重跑更新缓存。"
            "缺乏可靠井斜与地层倾角数据时，不得将累计 MD 长度表述为地层真厚度（TST）。"
        )
        st.markdown(
            "- **古新世 `ROGALAND GP.`（Heimdal 海底扇）**：V1 估算砂岩累计井段长度由 `104.7 m`（`15/9-14`）骤减至 `0.0 m`（`15/9-15`），向北东再次发育。\n"
            "- **上侏罗统 `VIKING GP.`（Draupne 暗色泥岩）**：全区连续覆盖，现今测深埋深向北东构造抬升约 **464 m**。\n"
            "- **中侏罗统 `VESTLAND GP.`**：`15/9-14` V1 估算砂岩累计长度 `185.3 m`，在 `15/9-15` 受不整合剥蚀缺失。"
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
        st.subheader("防数据泄露验证、全量盲测模型对比与精确 TreeSHAP")
        p3, p3_ver = _load_phase3_results()
        if p3 is None:
            st.info("未检测到 Phase 3 模型缓存，以下直接展示已生成的 V1.0 历史成果图件。")
        else:
            if p3_ver == "v1.0":
                st.warning(
                    "当前加载的是 **V1.0 历史基线缓存**（`phase3_results.pkl`）：其中 XGBoost (Raw) 为 `n_estimators=160`，"
                    "XGBoost (+Geo Context) 为 `n_estimators=200`，且存在滑窗跨越未标注缺测区间与全局地层编码风险。"
                    "特征工程提升结论（如 Macro-F1 +10.2 个百分点）**待 V2.0 受控重跑验证**。"
                )
            else:
                st.success("当前加载的是 **V2.0 受控重跑缓存**（`phase3_results_v2.pkl`）。")
            leak = p3["leakage_df"]
            naive, blind = leak.iloc[0], leak.iloc[1]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("随机划分虚高 Accuracy", f"+{(naive['accuracy']-blind['accuracy'])*100:.1f} 个百分点")
            c2.metric("随机划分虚高 Macro-F1", f"+{(naive['macro_f1']-blind['macro_f1'])*100:.1f} 个百分点")
            best = p3["benchmark_df"].iloc[-1]
            c3.metric("XGB-Geo 盲测 Macro-F1", f"{best['macro_f1']*100:.1f}%")
            c4.metric("FORCE 平均惩罚代价 ↓", f"{best['mean_penalty']:.3f}")

            st.markdown(f"#### 全量 {p3.get('total_wells', 'N/A')} 口井 5 折盲井模型对比表（版本：{p3_ver}）")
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

    # ---------------- Tab 4: Blind Well Showcase Audit ----------------
    with tab4:
        st.subheader(f"示范井 {SHOWCASE_WELL} 盲井诊断与传统截止值代理审计对比")
        p3, p3_ver = _load_phase3_results()
        if p3 is None:
            st.info("未检测到 Phase 3 模型缓存，直接展示高清 V1.0 历史盲井诊断成图。")
            p10 = FIGURES_DIR / "10_blind_well_15_9_14_error_audit.png"
            if p10.exists():
                st.image(str(p10), width="stretch")
        else:
            if p3_ver == "v1.0":
                st.warning(
                    "以下预测结果来自 **V1.0 历史基线缓存**（待 V2.0 受控实验重跑更新）；"
                    "但假阳性分解表已按 **V2.0 统一审计函数**（`src/evaluation.py`）严格核实真实非砂岩标签。"
                )
            w14 = p3["blind_15_9_14_df"]
            w_min = int(SHOWCASE_DEPTH_RANGE[0])
            w_max = int(math.ceil(max(float(SHOWCASE_DEPTH_RANGE[1]), float(w14["DEPTH_MD"].max()))))
            z_range = st.slider(
                "缩放盲井诊断深度区间 MD (m)",
                min_value=w_min,
                max_value=w_max,
                value=(w_min, int(SHOWCASE_DEPTH_RANGE[1])),
                step=10,
            )
            cmp_df = compare_cutoff_proxy_vs_ml_sandstone(
                df=w14,
                cutoff_col="CANDIDATE_RES_CUTOFF",
                pred_col="PRED_CODE_GEO",
                target_group="SHETLAND GP.",
                depth_range=(float(z_range[0]), float(z_range[1])),
            )
            r_cut, r_ml = cmp_df.iloc[0], cmp_df.iloc[1]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "纯砂岩精确率 (盲井 XGB)",
                _fmt_pct(r_ml["precision"], 1),
                delta=f"{(r_ml['precision']-r_cut['precision'])*100:+.1f} 个百分点 vs 截止值代理",
            )
            k2.metric(
                "纯砂岩召回率 (盲井 XGB)",
                _fmt_pct(r_ml["recall"], 1),
                delta=f"{(r_ml['recall']-r_cut['recall'])*100:+.1f} 个百分点 vs 截止值代理",
            )
            k3.metric(
                "纯砂岩 F1 (盲井 XGB)",
                _fmt_pct(r_ml["f1"], 1),
                delta=f"{(r_ml['f1']-r_cut['f1'])*100:+.1f} 个百分点 vs 截止值代理",
            )
            k4.metric(
                "SHETLAND 真实非砂岩误判",
                f"{int(r_ml['group_non_target_fp'])} 点",
                delta=f"{int(r_ml['group_non_target_fp']-r_cut['group_non_target_fp'])} 点 vs 截止值代理",
            )

            st.markdown("#### 统一口径混淆统计与 SHETLAND GP. 假阳性细拆（区分纯碳酸盐岩与泥灰岩）")
            show_cols = [
                "method", "task_type", "n_eval", "n_true_target", "n_true_non_target",
                "tp", "fp", "tn", "fn", "fpr", "fdr",
                "group_non_target_fp", "group_limestone_fp", "group_chalk_fp",
                "group_dolomite_fp", "group_marl_fp", "group_carbonate_fp",
                "group_fp_share_of_pred_pos", "group_fp_share_of_all_fp", "group_fpr",
            ]
            disp = cmp_df[show_cols].copy()
            for pcol in ("fpr", "fdr", "group_fp_share_of_pred_pos", "group_fp_share_of_all_fp", "group_fpr"):
                disp[pcol] = disp[pcol].apply(lambda v: _fmt_pct(v, 2))
            st.dataframe(disp, width="stretch", hide_index=True)

            fig10 = plot_blind_well_error_audit(
                blind_w14_df=w14,
                group_tops=_load_group_tops(),
                well_id=SHOWCASE_WELL,
                depth_range=(float(z_range[0]), float(z_range[1])),
            )
            st.pyplot(fig10, width="stretch")
            plt.close(fig10)


if __name__ == "__main__":
    main()
