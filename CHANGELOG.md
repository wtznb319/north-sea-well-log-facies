# 修改日志（CHANGELOG）

本项目所有重要版本变更记录于此。格式遵循语义化版本与科研可复现原则。

---

## [v2.2.1-shetland-ranking-audit] - 2026-12-29（`SHETLAND GP.` 等误报对齐与排序能力补充复核）

> **边界说明**：不重训任何模型、不改动 V1.0 与 V2.1.1 产物、不推送 GitHub。本轮将经核验的 `shetland_review.py` 等误报回放诊断及扩展审计（分数分布、重点井恢复、34 口含砂井排序、`FORCE` 惩罚变化与分折统计）正式整合进仓库；明确标注对齐误报上限使用了验证折真实标签 `y`，属观察性事后诊断（非可部署阈值）。

### 新增（Added）
- `src/shetland_ranking_audit.py`：回放已落盘的 `xgb_D_fold{0..4}` 与 `xgb_geo_fold{0..4}`（`device="cpu"` 与 CUDA 核验差异 `0.000e+00`，`argmax` 与 `oof_ablation_v2_2.parquet` 逐点一致），生成 `data/processed/v2_2/shetland_matched_fp_comparison_v2_2.csv`（40×11，与独立复核 `shetland_comparison.csv` 全部指标误差 `<= 3e-8`）及 `shetland_ranking_audit_summary_v2_2.json`；核心发现：对齐 `FP=10,931` 后 `E`（分差）TP 由 `304` 恢复至 `853`（工作点偏移解释原 `−665` 差距中的 `82.6%`），`E@10931` 惩罚代价 `0.5813` 仍优于 `D_argmax`（`0.6364`），且折 1–4 均 `E > D`，仅折 0（含 `25/10-10` 与 `34/2-4`）`D` 占优。
- `src/plotting_v2_2.py`：新增 `plot_10_shetland_matched_fp_diagnostic()` 并输出 `figures/v2_2/10_shetland_matched_fp_and_fold_ranking.png`（双联图：合并等误报对比 + 分折 `FPR ≈ 1%` 对比）。
- `tests/test_v2_2_ablation.py`：新增 2 项 V2.2.1 单元测试并更新图件数校验（`9 → 10`），全套回归测试 **`27 passed, 1 warning in 15.55s`**。
- `docs/v2_2_ablation_and_shetland_report.md`：在执行摘要、§6.3、§10.1–10.3 正式纳入 V2.2.1 等误报对齐、分折异质性、重点井恢复、34 口含砂井排序及方法学局限说明。

---

## [v2.2-ablation-shetland] - 2026-12-29（地质上下文特征消融与 `SHETLAND GP.` 局部砂岩漏判研究）

> **边界说明**：不新增机器学习算法、不调参、不重新训练 `A`/`E` 基准模型；严格复用 V2.1.1 监督特征表、五折井划分与已存 `A`/`E` OOF，仅新增训练 `B`/`C`/`D`。所有产物独立存放于 `data/processed/v2_2/` 与 `figures/v2_2/`，完整保留 V1.0 与 V2.1.1 历史成果。详见 [docs/v2_2_ablation_and_shetland_report.md](docs/v2_2_ablation_and_shetland_report.md)。

### 新增（Added）
- `src/config.py`：新增 V2.2 独立输出路径常量（`V2_2_RESULTS_DIR`、`V2_2_FIGURES_DIR`、`V2_2_MODELS_DIR`、`V2_2_OOF_PATH`）。
- `src/ablation_v2_2.py`：受控五组特征消融与专项审计脚本（复用 `A` Raw 10 维与 `E` Geo 28 维，仅新增训练 `B` 15 维、`C` 22 维、`D` 27 维；保证 `E \ D == {"GROUP_CODE"}`），持久化 `oof_ablation_v2_2.parquet`、15 个 `B`/`C`/`D` 模型包、逐类/逐井/逐地层群 CSV、四口径 `SHETLAND GP.` 砂岩二分类混淆矩阵、34 口含砂井对比及 4 口重点井深度异常 JSON；总运行耗时 `133.49 s`。
- `src/plotting_v2_2.py`：生成 9 张 V2.2 专题研究图件（`figures/v2_2/01..09.png`），包括消融主/辅指标对比、12 类岩性 F1 热力图、地层群×岩性组成热力图、`SHETLAND` Recall–FPR 权衡、34 口含砂井拆解、`25/10-10`/`34/12-1`/`15/9-14` 三口典型井 10 道综合诊断图及前 12 大地层群 `D → E` 变化图（已视觉核查并修正 `01`、`03`、`04` 标注细节）。
- `tests/test_v2_2_ablation.py`：新增 4 项自动化测试（特征组隔离、非 `SHETLAND` 行剔除、辅助分解 F1 手算核验、落盘 OOF/模型/9 图完整性），全套回归测试 **`25 passed, 1 warning in 15.05s`**。
- `docs/v2_2_ablation_and_shetland_report.md`：完整中文专项研究报告（严格区分观测事实、研究假设、控制变量证据、可能机理解释、未证实原因与方法局限）。

---

## [v2.1.1-cache-patch] - 2026-12-29（训练前最后一次缓存与完整性补丁）

> **边界说明**：未进行大规模重构、未增加新机器学习算法、未启动 118 口井全量训练。仅修复真实复现的缓存误用、数据指纹覆盖不足与产物完整性检测问题，并将正式 V2 输出隔离至独立目录 `data/processed/v2_1_1/`。详见 [docs/v2_1_1_patch_report.md](docs/v2_1_1_patch_report.md)。

### 修复（Fixed）
- **监督特征表缓存隔离与清单校验**（`src/modeling.py`）：
  - 禁止子集调用（`well_ids != None`）写入官方全量特征缓存路径 `SUPERVISED_FEATURES_V2_PATH`；
  - 保存伴随 `.manifest.json`，读取前严格校验 `feature_version`、`is_full_dataset`、具体井名集合（不仅校验井数）、原始 LAS 版本、地层分层版本、缺测阈值、滑窗长度、物性截止值、`qc_bounds` 及特征列；任一不一致即重建；
  - 命中缓存时明确打印实际井数与监督样本数量，训练前新增 `verify_force_dataset_before_training()` 核验原始 LAS 井数 vs 监督训练井数/样本数。
- **全量数据版本指纹覆盖**（`src/modeling.py`）：`compute_data_fingerprint()` 扩展至全部实际模型输入曲线/衍生特征、物性列、`SAMPLE_ID`、`WELL`、`DEPTH_MD`、`LITHOLOGY_CODE`、`GROUP`、预处理配置、上游 LAS/地层分层版本及 FORCE 评价惩罚矩阵（同时写入 `compute_pipeline_signature()`）。
- **实验产物完整性校验与 CSV 恢复**（`src/modeling.py`）：新增 `verify_experiment_artifacts()` 检查主汇总缓存、OOF Parquet、五折井清单、三张分组评价 CSV 与每折 XGBoost Raw/Geo 模型及元数据；仅评价 CSV 缺失时自动从现有 OOF 恢复免重训；模型文件缺失时明确警告且不得报告为完整交付。
- **独立输出目录与正式入口对齐**（`src/config.py`, `notebooks/02`, `notebooks/03`）：正式 V2.1.1 输出全部隔离至 `data/processed/v2_1_1/`（保留 V1 历史文件不动）；`notebooks/03` 默认设为 `all_df=None`、`use_cache=False`、`force_rebuild_features=True`、`save_models=True`、全量 OOF 启用；`resolve_project_artifacts()` 优先检索 `v2_1_1/` 并兼容扁平目录。

### 新增（Added）
- `tests/test_v2_1_1_cache_regression.py`：新增 6 项回归测试（保留原有 15 项测试），共 21 项。
- `docs/v2_1_1_patch_report.md`：V2.1.1 补丁报告及正式全量训练前检查清单。

---

## [v2.1-pretrain-patch] - 2026-12-29（正式训练前补丁整改）

> **边界说明**：本轮未启动 118 口井全量训练，也未开展大规模消融实验；重点消除完整井 vs 标注子集基线不一致、补齐全量 OOF 与模型包持久化、增加缓存签名校验并收紧 SHAP/PEF 表述。完整报告见 [docs/v2_1_patch_report.md](docs/v2_1_patch_report.md)。

### 新增（Added）
- `src/data_loader.py`：新增 `attach_sample_id()`，在 `load_single_well()` 排序前记录 `LAS_ROW_IDX` 并生成全局唯一可追溯 `SAMPLE_ID`（格式 `<WELL>::<LAS_ROW_IDX:06d>`）。
- `src/modeling.py`：新增 `build_single_well_full_features()`、`build_supervised_feature_table_from_las()`（逐口处理原始 `.las` 控制内存）、`validate_oof_predictions()`、`compute_per_well_metrics()`、`compute_per_lithology_metrics()`、`compute_per_group_metrics()`、`save_fold_xgb_bundle()`、`load_fold_xgb_bundle()`、`predict_with_fold_bundle()`、`compute_data_fingerprint()` 与 `compute_pipeline_signature()`。
- `src/config.py`：集中 V2.1 输出路径（`supervised_features_v2.parquet`、`oof_predictions_v2.parquet`、`per_well/per_lithology/per_group_metrics_v2.csv`、`models_v2/`、`block_15_9_reservoir_summary_v2.csv`），并新增 `resolve_project_artifacts()` 统一管理 V1/V2 版本选择与混用警示。
- `requirements.txt`：显式新增 `pyarrow>=15.0`。
- `tests/test_v2_1_integration.py`：新增 6 项端到端集成测试（含真实 `15/9-14` 一致性核验、去标签不变性、连续无标签有效测井行参与滑窗、OOF Parquet 校验、小规模多井端到端模型保存/重载/缓存失效及 V1/V2 版本路由），全套 `15` 项测试全部通过。
- `docs/v2_1_patch_report.md`：V2.1 正式训练前补丁报告。

### 修复（Fixed）
- **物性基线与滑窗输入范围不一致**：统一改为“完整原始 `.las` → 数据质控 → 全井无标签物性计算 → 全井非监督特征工程（无标签但有效测井行参与统计与滑窗）→ 保留唯一 `SAMPLE_ID` → 筛选有效标签 → 监督训练 → 按 `SAMPLE_ID` 关联全井物性评价”；`blind_15_9_14_df` 不再对有标签子集二次调用 `evaluate_well_petrophysics()`。
- **缓存失效缺失**：`run_full_phase3_pipeline()` 增加 SHA-256 管线签名检查（超参数、特征列、数据指纹、划分指纹、版本），防止误用旧缓存。
- **软件版本读取不统一**：`app.py` 改为通过 `resolve_project_artifacts()` 统一管理 `phase3_results` 与 `block_15_9_reservoir_summary` 版本（侧边栏支持 `auto / v2 / v1` 切换，禁止静默混用）。
- **科学表述收紧**：
  - SHAP 明确限定为“单验证折分层抽样局部解释（非全量 118 口井自然分布全局解释）”（同步更新 `src/modeling.py`、`src/plotting.py`、`app.py`、`notebooks/03`、`README.md`、`docs/research_report.md` 及本地 `docs/interview_defense_guide.md`）；
  - `PEF > 15 b/e` 异常成因统一改为“可能受到井眼环境或钻井液（如潜在重晶石加重泥浆体系）影响，具体成因尚需结合钻井液记录与完井资料进一步验证”。

---

## [v2.0-stage1] - 2026-12-29（科研严谨性整改第一阶段）

> **边界说明**：本阶段仅完成研究设计审计、代码统计与防泄露修复、文档口径修正、自动化测试与审计报告；**未**新增神经网络/三维地质建模等功能，**未**重新运行全量 118 井 ML 训练，也**未**编造任何新的准确率、Macro-F1 或地质结论。完整审计报告见 [docs/v2_audit_report.md](docs/v2_audit_report.md)。

### 新增（Added）
- `src/evaluation.py`：统一二分类岩性审计函数（`evaluate_binary_lithology_audit`）、候选储层物性筛选评价函数（`evaluate_candidate_reservoir_screening`）、截止值代理 vs 盲井 ML 对比函数（`compare_cutoff_proxy_vs_ml_sandstone`）与统一评价区间过滤函数（`filter_evaluation_interval`）。
- `src/config.py`：新增 `get_lithology_code_by_en()`（从 `LITHOLOGY_INFO` 动态解析官方岩相编码）、示范井与评价区间常量（`SHOWCASE_WELL="15/9-14"`, `SHOWCASE_DEPTH_RANGE=(2350.0, 3576.0)`）、Block 15/9 井组常量、缺测阈值常量、独立 V2 缓存路径与集中受控实验配置 `EXPERIMENT_CONFIG`。
- `src/petrophysics.py`：新增防重复、断缺测的累计测深井段长度积分函数 `compute_sample_md_lengths()`。
- `src/modeling.py`：新增 `validate_scoring_matrix_alignment()`、`StratigraphicGroupEncoder`（折内拟合，未知/缺失类别映射 `-1.0`）、`assign_depth_segments()`、`get_or_create_well_splits()`（五折井划分清单持久化至 `data/processed/cv_well_splits_v2.csv`）及禁用标签特征断言 `FORBIDDEN_FEATURE_COLS`。
- `tests/test_v2_rigor.py`：新增 9 项 V2.0 科研严谨性自动化测试（`pytest` 全部通过）。
- `docs/v2_audit_report.md`：中文 V2.0 科研严谨性整改与审计报告。

### 修复（Fixed）
- **超参数混杂**：统一 `XGBoost (Raw Point Logs)` 与 `XGBoost (+Geo Context)` 的全部超参数（共享 `EXPERIMENT_CONFIG["xgb_controlled_params"]`，均为 `n_estimators=200` 等）、验证折划分、随机种子、样本权重与缺失值策略。
- **滑窗跨缺测区间**：`build_feature_table` 改为按 `["WELL_STR", "DEPTH_SEG_ID"]` 分段滑动，防止窗口跨越井界或 `> 0.5 m` 缺测/未标注间隔。
- **全局类别编码泄露**：移除 `build_feature_table` 中全数据集拟合 `GROUP_CODE` 的逻辑，改为每折训练集内部通过 `StratigraphicGroupEncoder` 拟合。
- **岩石物理标签泄露**：`compute_porosities` 默认关闭使用真实泥岩标签估计 `phi_sh` 的行为（改为无标签 `VSH >= 0.85` 区间中位数，保留显式 `use_label_shale_baseline=True` 兼容选项）。
- **SHETLAND 假阳性误计与混称**：修正 `app.py` 与 `notebooks/03` 中直接将 `pred_mask & (GROUP == "SHETLAND GP.")` 当作“灰岩假阳性”的逻辑，改为严格核实 `LITHOLOGY_CODE != 30000` 并细拆灰岩/白垩岩/白云岩/泥灰岩/纯碳酸盐岩；严格区分 FPR、FDR、占预测阳性比例、占全部误判比例及组内 FPR。
- **厚度计算与术语混淆**：`summarize_group_reservoir` 取消预先剔除未标注行与固定 `0.152 m` 乘点数算法，分别计算观测井段 MD 长度、有效测井覆盖长度、有效标注覆盖长度、纯砂岩累计长度、砂岩+砂泥互层累计长度、候选储层累计长度、标签覆盖率及明确分母口径的砂岩占比，并明确区分 MD 与 TVD/TVDSS/TST。
- **深度区间与硬编码不一致**：修复 `app.py` Tab 4 滑块上限 `3575`（改用 `math.ceil` 覆盖至 `3576`）；移除 `src/modeling.py` 与 `app.py` 中硬编码的样本数 `1,431,383` 及误写的特征数 `27`（实际为 `28`）。
- **单位误用**：修正 `app.py`、`src/plotting.py`、`README.md` 与 `docs/research_report.md` 中将百分点差值误写为 `%` 的表述（统一改为 `个百分点`）。

### 变更与撤回标记（Changed / Deprecated）
- 缓存隔离：`src/modeling.py` V2.0 默认写入 `data/processed/phase3_results_v2.pkl`，保留 V1.0 `phase3_results.pkl` 不变。
- `NET_RES_CLASTIC_CUTOFF` 保留为 `CANDIDATE_RES_CUTOFF` 的向后兼容别名，避免破坏 V1 缓存读取。
- 将 V1.0 “特征工程使 XGBoost Macro-F1 提升 +10.2 个百分点”等结论在 `README.md`、`docs/research_report.md`、`app.py` 与 `notebooks/03` 中标记为**待 V2.0 受控重跑验证**。

### 依赖（Dependencies）
- `requirements.txt` 新增 `pytest>=8.0`。

---

## [v1.0] - 基线归档（Git tag `v1.0`，commit `7f2caa6`）

- 完整保留初版 FORCE 2020 数据质控、经典岩石物理评价、Block 15/9 五井连井对比、防泄露盲井建模、TreeSHAP 可解释性分析、11 张高清成图、Streamlit 交互式工作台及类期刊报告。
- V1.0 历史缓存（`data/processed/phase3_results.pkl`、`data/processed/block_15_9_reservoir_summary.csv`）及图件原样保留，未做覆盖。
