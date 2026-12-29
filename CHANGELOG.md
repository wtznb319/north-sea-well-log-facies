# 修改日志（CHANGELOG）

本项目所有重要版本变更记录于此。格式遵循语义化版本与科研可复现原则。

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
