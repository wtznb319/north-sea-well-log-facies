# V2.0 科研严谨性整改与审计报告（第一阶段）

**项目**：`north-sea-well-log-facies`  
**基线版本**：`v1.0`（Git Annotated Tag `v1.0`，指向 commit `7f2caa6`）  
**整改日期**：2026-12-29  
**本阶段定位**：代码与研究设计审计、统计口径整改、防泄露修复、自动化测试与版本归档。**未新增神经网络或三维地质建模功能；未重跑全量 118 口井机器学习训练；未编造任何新的准确率、Macro-F1 或地质结论。**

---

## 一、原项目发现的问题总览

| 编号 | 问题名称 | 严重程度 | 涉及文件 | 整改状态 |
| :--- | :--- | :---: | :--- | :---: |
| **A-01** | 特征对比实验超参数混杂（`XGBoost Raw` 160 棵树 vs `XGBoost +Geo` 200 棵树） | **高（Critical）** | `src/modeling.py`, `src/config.py`, `README.md`, `docs/research_report.md`, `notebooks/03` | 代码已修复；**实验待重跑** |
| **A-02** | 滑动窗口在已剔除未标注行的序列上运行，跨越井内缺测/未标注间隔（55/118 井受影响，最大缺口 **269.344 m**） | **高（Critical）** | `src/modeling.py` | 代码已修复（分段滑窗）；**实验待重跑** |
| **A-03** | 地层类别编码 `GROUP_CODE` 在交叉验证划分前基于全数据集拟合，且无未知类别兜底 | **高（Critical）** | `src/modeling.py` | 代码已修复（折内拟合，`UNKNOWN=-1.0`）；**实验待重跑** |
| **A-04** | 五折井划分未持久化清单，后续受控消融难以保证复用完全一致的折划分 | **中（High）** | `src/modeling.py`, `src/config.py` | 代码已修复（`cv_well_splits_v2.csv`） |
| **A-05** | `compute_porosities` 默认引用真实泥岩标签 `LITHOLOGY_CODE == 65000` 估算 `phi_sh` | **高（Critical）** | `src/petrophysics.py` | 代码已修复（默认无标签高 `VSH` 基线）；**统计待重跑** |
| **A-06** | `SHETLAND GP.` 假阳性未核实真实非砂岩标签，且将灰岩+白垩岩+泥灰岩混称为“灰岩假阳性”；未区分 FPR、FDR、占预测阳性比例、占全部误判比例 | **高（Critical）** | `app.py`, `notebooks/03`, `src/evaluation.py`, `README.md`, `docs/research_report.md` | 已全部统一至 `src/evaluation.py` 并核验 |
| **A-07** | 将候选储层物性筛选条件（`Vsh ≤ 0.40 & φe ≥ 0.10`）与纯砂岩岩性分类任务混为一谈 | **高（Critical）** | `src/petrophysics.py`, `src/evaluation.py`, `src/plotting.py`, `app.py`, `notebooks/02/03`, 文档 | 已明确分离三类任务口径 |
| **A-08** | 厚度计算预先过滤未标注行并按固定 `0.152 m × 点数` 折算；未统计观测井段/有效测井/标签覆盖率；将累计 MD 井段长度称为“净砂厚/总厚” | **高（Critical）** | `src/petrophysics.py`, `src/plotting.py`, `app.py`, `notebooks/02`, 文档 | 代码已升级为断缺测 MD 积分；**缓存待重跑** |
| **A-09** | 评价深度区间与预处理范围不一致导致 `5,117` vs `5,042`、`33.8%` vs `34.2%`、`21.6%` vs `21.94%` 冲突；`app.py` Tab 4 滑块上限截断为 `3575` | **中（Medium）** | `app.py`, `src/config.py`, `notebooks/02/03`, `README.md`, `docs/research_report.md` | 已集中常量并修复滑块上限 |
| **A-10** | 百分点差值误写为百分比（如 `+11.8%`、`+32.0%`、`+39.6%`） | **中（Medium）** | `app.py`, `src/plotting.py`, `README.md`, `docs/research_report.md` | 已全部修正为“个百分点” |
| **A-11** | 代码打印与文档中硬编码样本数 `1,431,383`，且将实际 **28 维** 增强特征误写为 `27 维` | **低–中（Low–Medium）** | `src/modeling.py`, `app.py`, `notebooks/03`, `README.md`, `docs/research_report.md` | 已改为动态计数并纠正为 28 维 |
| **A-12** | 未明确声明单井完整统计与中心对称滑窗的离线应用场景边界（易被误读为可用于随钻实时预测） | **中（Medium）** | `src/config.py`, `src/modeling.py`, `app.py`, `notebooks/03`, `README.md`, `docs/research_report.md` | 已显式声明 |
| **A-13** | `LogisticRegression` 仅使用 `150,000` 随机子样本、`RandomForest` 使用 `max_samples=0.25`，而 XGBoost 使用全量训练折 | **中（Medium）** | `src/modeling.py`, `src/config.py` | 已在 `EXPERIMENT_CONFIG` 中透明集中记录（特征消融对照 XGBoost 间严格一致） |
| **A-14** | 缺失自动化测试套件与官方惩罚矩阵编码顺序自动校验 | **中（Medium）** | `tests/test_v2_rigor.py`, `src/modeling.py`, `requirements.txt` | 已新增 9 项测试并全部通过 |

---

## 二、关键问题修改前后逻辑与实测证据

### 1. 机器学习实验条件混杂（A-01、A-04、A-11）
- **原代码（V1）**：`src/modeling.py` 中 `XGBoost (Raw Point Logs)` 设置 `n_estimators=160`，而 `XGBoost (+Geo Context)` 设置 `n_estimators=200`；`StratifiedGroupKFold(n_splits=5)` 未保存井划分清单；日志硬编码 `"27 geological + context features"`（实际 `10 RAW + 5 rock-physics/well-norm + 10 roll11 + 2 GR51 + 1 GROUP_CODE = 28`）和 `"1,431,383 rows"`。
- **问题原因**：模型容量差异（160 vs 200 棵树）与特征工程效果混杂，无法严格归因净提升幅度。
- **修改方法**：在 `src/config.py` 中建立 `EXPERIMENT_CONFIG`，让两套 XGBoost 强制共享完全相同的 `xgb_controlled_params`（`n_estimators=200, max_depth=6, learning_rate=0.10, subsample=0.8, colsample_bytree=0.8, max_bin=256`）、`random_state + fold_i`、`sample_weight=None` 及缺失值策略；新增 `get_or_create_well_splits()` 将五折井划分持久化到 `data/processed/cv_well_splits_v2.csv`；动态输出 `len(geo_cols)` 与 `len(y_all)`；V2 结果改存 `data/processed/phase3_results_v2.pkl`，保留 V1 `phase3_results.pkl` 原样不动。
- **对结论的影响**：V1 中“Macro-F1 提升 +10.2 个百分点、FORCE 惩罚代价下降 9.5%”的结论**必须暂撤回，标记为待 V2.0 受控重跑验证**。

### 2. 特征工程与信息泄露专项审查（9 项逐条核查）

| 审查项 | V1 现状 | 风险判定 | V2.0 整改 / 说明 |
| :--- | :--- | :---: | :--- |
| 1. 训练井与测试井是否严格无交集 | 正式基准使用 `StratifiedGroupKFold(n_splits=5, groups=WELL)`，无交集 | 合规 | 新增 `_validate_well_splits` 强断言与持久化清单，自动化测试 #1/#2 验证 |
| 2. 缺失值填补、标准化是否只在训练折拟合 | LR 的 `Pipeline(SimpleImputer, StandardScaler)` 与 RF 的 `SimpleImputer` 均在折内拟合；XGBoost 原生处理 NaN | 合规 | 保持折内拟合并在 `EXPERIMENT_CONFIG["missing_value_policy"]` 显式登记 |
| 3. 地层类别编码是否支持未知类别 | `build_feature_table` 在划分前对全量 `df["GROUP"]` 拟合整数映射，无未知类别兜底 | **泄露/缺陷** | 新增 `StratigraphicGroupEncoder`，仅在每折训练集拟合，未知/缺失值映射为 `-1.0` |
| 4. 单井归一化是否涉及真实标签 | `GR_NORM_WELL`、`RHOB_DEV_WELL`、`Vsh` 不涉及标签；但 `compute_porosities` 默认读取 `LITHOLOGY_CODE == 65000` 估算 `phi_sh` | **存在标签泄露** | 默认改为无标签 `VSH >= 0.85` 区间中位数（`use_label_shale_baseline=False`），测试 #4 验证改动/删除标签结果完全一致 |
| 5. 滑动窗口是否跨井 | `groupby("WELL_STR")` 后滚动，不跨井 | 合规 | 升级为 `groupby(["WELL_STR", "DEPTH_SEG_ID"])`，测试 #3 验证 |
| 6. 滑动窗口是否跨越明显数据缺失区间 | 直接在 `all_wells_labeled.pkl` 上滑窗，跨越多处大缺口 | **严重缺陷** | 实测 **118 口井中有 55 口井**存在 `> 0.5 m` 的标注深度缺口（共 **164 个缺口**，最大 **269.344 m**）；V2 已按 `gap_threshold_m=0.50 m` 切分连续段，窗口不再跨缺口 |
| 7. 原始标签筛选是否造成窗口跨越未标注区间 | **已证实**：Block 15/9 原始 `.las` 文件均无 `> 0.5 m` 缺测（中位步长 `0.1520 m`，重复深度 `0`），但剔除未标注行后 5 口井全部出现 `> 0.5 m` 缺口：`15/9-14`（1 处，最大 `1.520 m`）、`15/9-23`（3 处，最大 `10.336 m`）、`15/9-15`（4 处，最大 `10.944 m`）、`15/9-13`（1 处，最大 `0.760 m`）、`15/9-17`（1 处，最大 `5.168 m`） | **已证实** | V2 阶段 1 先做分段断窗保证不跨缺口；**未解决遗留项**：若需利用缺测点周围无标签测井曲线补全上下文，应在阶段 2 改为“先在完整原始 `.las` 深度网格上计算特征，再筛选带标签行训练” |
| 8. 单井完整统计和中心窗口对应用场景的限制 | 使用整井 `P5/P95`、中位数与 `center=True` 滑窗 | **场景限制** | 已在 `src/config.py`、`src/modeling.py`、`app.py`、`README.md`、`docs/research_report.md` 明确声明为**完整测井资料条件下的离线解释**，不可与随钻实时预测（LWD/MWD）混为一谈 |
| 9. 超参数及阈值选择是否使用验证井标签 | 代码未见自动网格搜索或基于验证井调节分类阈值；人工选择的 `Vsh<=0.40, PHI_E>=0.10` 为常规经验截止值，但超参数（160 vs 200 棵树等）系手工固定且未设独立测试井/外层嵌套 CV | **轻–中风险** | 本阶段已锁定统一超参数；后续若需调参，必须在内层分组 CV 内完成，不得直接参考 5 折盲测分数调参 |

### 3. `SHETLAND GP.` 假阳性统计与任务分离（A-06、A-07、A-09）
- **原代码（V1）**：`app.py` 与 `notebooks/03` 直接计算 `pred_mask & (GROUP == "SHETLAND GP.")` 并称为“灰岩假阳性”。
- **实测证据（Block 15/9 全部 5 口井 `SHETLAND GP.` 标注岩性组成）**：
  - `15/9-14`：`70000 灰岩 = 1,222`，`70032 白垩岩 = 625`，`80000 泥灰岩 = 298`（纯砂岩 0）；
  - `15/9-15`：`70032 白垩岩 = 969`，`70000 灰岩 = 637`，`80000 泥灰岩 = 263`，`65030 砂泥互层 = 47`，**`30000 纯砂岩 = 14`**（证明旧写法在其他井上会把真实砂岩误计为假阳性！）；
  - `15/9-23`：`70000 = 1,573`，`80000 = 637`，`70032 = 27`；
  - `15/9-13`：`70000 = 1,303`，`80000 = 217`，`65000 = 19`；
  - `15/9-17`：`70000 = 1,261`，`80000 = 171`，`65030 = 2`。
- **`5,117` vs `5,042` 历史数值差异根因（已实测定位）**：
  - `notebooks/02` 对**全井原始 22,875 行**计算基线（`GR P5 = 14.630`, `P95 = 87.219`, `phi_sh = 0.25`），`2350–3576 m` 标注段（`n = 8,046`）内命中 `5,117` 点（TP `1,732`，精确率 `33.8%`，`SHETLAND` 命中 `1,107`，其中灰岩 `861`）；
  - `src/modeling.py`（`phase3_results.pkl`）对**有标签 20,336 行**计算基线（`GR P5 = 14.971`, `P95 = 85.471`, `phi_sh = 0.25`），同一标注段（`n = 8,046`, 标注最大深度 `3572.916 m`）命中 `5,042` 点（TP `1,726`，精确率 `34.2%`，`SHETLAND` 命中 `1,106`）。
- **使用 V2.0 `src/evaluation.py` 对保留的 V1 `phase3_results.pkl` 重新审计结果（`15/9-14`, `2350–3576 m`）**：

| 方法（任务类型） | `n_eval` | 真实砂岩 / 非砂岩 | TP / FP / TN / FN | 精确率 | 召回率 | F1 | FPR (`FP/(FP+TN)`) | FDR (`FP/(TP+FP)`) | SHETLAND 非砂岩误判 | 灰岩 / 白垩岩 / 白云岩 / 泥灰岩 / 纯碳酸盐 | 占预测阳性比例 | 占全部 FP 比例 | SHETLAND 组内 FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 传统物性截止值（作纯砂岩代理审计） | 8,046 | 1,915 / 6,131 | 1,726 / 3,316 / 2,815 / 189 | 34.23% | 90.13% | 49.62% | 54.09% | 65.77% | 1,106 | 862 / 160 / 0 / 84 / 1,022 | 21.94% | 33.35% | 51.56% |
| 盲井 XGBoost（纯砂岩分类，V1 缓存） | 8,046 | 1,915 / 6,131 | 1,643 / 584 / 5,547 / 272 | 73.78% | 85.80% | 79.33% | 9.53% | 26.22% | 0 | 0 / 0 / 0 / 0 / 0 | 0.00% | 0.00% | 0.00% |

*(注：以上第二行预测值仍源自 V1.0 历史缓存，待 V2.0 受控重跑验证。)*

### 4. 地层厚度与砂地比统计（A-08）
- **原代码（V1）**：`summarize_group_reservoir` 先执行 `df[df["LITHOLOGY_CODE"].notna()]`，再按 `len(sub) * 0.152` 计算厚度。
- **实测覆盖率证据**：Block 15/9 五口井存在多个未达 100% 标注覆盖的目标群——`15/9-14 VESTLAND GP.` `2,283/2,301`（99.2%）、`15/9-23 SHETLAND GP.` `2,237/2,243`（99.7%）、`15/9-23 VESTLAND GP.` `827/908`（91.1%）、`15/9-15 ROGALAND GP.` `1,311/1,382`（94.9%）、`15/9-15 SHETLAND GP.` `1,930/1,980`（97.5%）、`15/9-15 CROMER KNOLL GP.` `209/211`（99.1%）、`15/9-17 VESTLAND GP.` `2,597/2,692`（96.5%）；全井级 `15/9-23` 标注覆盖率仅 **54.0%**。
- **修改方法**：新增 `compute_sample_md_lengths()`（基于梯形中点权的防重复、断缺测积分）；`summarize_group_reservoir()` 取消预先过滤未标注行，完整输出：地层实际观测井段长度 `observed_md_m`、有效测井覆盖长度 `valid_log_md_m`、有效岩性标注覆盖长度 `valid_label_md_m`、纯砂岩累计长度 `sandstone_md_m`、砂岩及砂泥互层累计长度 `sand_and_sandshale_md_m`、候选储层累计长度 `candidate_reservoir_md_m`、标签覆盖率 `label_coverage_pct`、以及明确区分分母的 `sandstone_pct_of_labeled` 与 `sandstone_pct_of_observed`。明确声明：在缺乏可靠井斜（directional survey）和地层产状/倾角（formation dip）数据时，**累计测深井段长度（MD）不等同于垂深（TVD）、海拔垂深（TVDSS）或地层真厚度（TST）**。

---

## 三、已执行自动化测试及真实结果

测试文件：`tests/test_v2_rigor.py`  
执行环境：Windows 11 / Python 3.12.16（`.venv\Scripts\pytest.exe -v tests/test_v2_rigor.py`）  
附加校验：`python -m py_compile` 全部 7 个核心 Python 文件无语法错误。

| 测试函数 | 验证内容 | 实测结果 |
| :--- | :--- | :---: |
| `test_train_val_wells_disjoint_and_manifest_roundtrip` | 训练井与验证井严格无交集，且五折井清单保存/重载完全一致 | **PASSED** |
| `test_each_valid_sample_has_single_oof_prediction` | 每个有效样本在折外预测中恰好出现 1 次 | **PASSED** |
| `test_rolling_windows_do_not_cross_wells_or_depth_gaps` | `roll11` 与 `roll51` 滑动窗口不跨井、不跨 `> 0.5 m` 深度缺口 | **PASSED** |
| `test_features_exclude_labels_and_petrophysics_is_label_free` | 特征集合不含任何标签/置信度列（10 原始 / 28 增强）；删除或篡改 `LITHOLOGY_CODE` 不影响默认岩石物理结果 | **PASSED** |
| `test_force_penalty_matrix_code_alignment` | 实际读取官方 Excel 惩罚矩阵，校验 `SCORING_CODE_ORDER` 行列顺序 100% 匹配、对角线为 0、非负有限 | **PASSED** |
| `test_shetland_fp_statistics_hand_calculated` | 人工构造含砂岩/灰岩/白垩岩/白云岩/泥灰岩/泥页岩（含 `SHETLAND` 内真砂岩）算例，精确核对 TP/FP/TN/FN、FPR、FDR 及全部细拆占比 | **PASSED** |
| `test_vsh_and_porosity_formulas_hand_calculated` | 人工算例核对 `IGR`、`VSH_LIN`、`VSH_LAR_TERT`、`VSH_LAR_OLD`、`PHI_D`、`PHI_S`、`PHI_ND`、`PHI_E` | **PASSED** |
| `test_non_uniform_step_duplicate_and_gap_thickness` | 非等间距 + 重复深度 + 大缺测间隔 + 局部缺曲线/缺标签下的 8 项长度/覆盖率/占比指标 | **PASSED** |
| `test_metrics_and_group_encoder_unseen_and_missing_classes` | 未知/缺失地层类别编码映射 `-1.0`、缺类别/NaN 真值指标鲁棒性、零阳性/缺目标群边界条件及非法编码异常抛出 | **PASSED** |

**汇总**：`9 passed in 1.52s`（真实执行输出，未跳过任何测试）。

---

## 四、仍未解决的问题（第二阶段待办）

1. **完整原始深度网格滑窗特征尚未接入训练流程**：阶段 1 已通过 `DEPTH_SEG_ID` 杜绝窗口跨越缺测间隔，但尚未改为直接从 118 口原始 `.las` 全深度网格计算滑窗后再筛选有标签行（以充分利用缺测点附近的无标签测井曲线）。
2. **缺乏井斜与地层产状数据**：无法将累计测深井段长度（MD）换算为 TVD、TVDSS 或地层真厚度（TST）。
3. **缺乏实测岩心孔渗、毛管压力与试油资料**：岩石物理模型仍基于经验石英骨架参数，无法开展“岩心刻度测井”。
4. **未接入独立外层盲井测试集与折内超参数寻优**：当前五折井划分仍用于横向比较模型；未来若调整树深、学习率或正则化，必须采用内层分组 CV。
5. **未重新生成 11 张图件与 V2 缓存文件**：`figures/*.png`、`data/processed/phase3_results.pkl` 与 `data/processed/block_15_9_reservoir_summary.csv` 仍为 V1.0 历史归档，待第二阶段受控重跑后再生成独立 V2 版本图件与汇总表。

---

## 五、需要重新运行的实验清单

1. **岩石物理与 Block 15/9 汇总重算**：重新运行 `notebooks/02_petrophysics_and_correlation.ipynb`，使用无标签 `phi_sh` 基线与防重复/断缺测 MD 积分生成 `data/processed/block_15_9_reservoir_summary_v2.csv`。
2. **数据泄露对照审计重跑**：基于 V2 分段滑窗与折内 `StratigraphicGroupEncoder` 重跑随机 5 折 vs 按井分组 5 折对照实验。
3. **全量 118 口井受控基准重跑**：使用统一超参数（`EXPERIMENT_CONFIG["xgb_controlled_params"]`：`n_estimators=200` 等）与持久化五折清单 `data/processed/cv_well_splits_v2.csv`，重新运行 `notebooks/03_ml_facies_and_error.ipynb` 生成 `data/processed/phase3_results_v2.pkl`。
4. **附加推荐消融实验（阶段 2）**：
   - 去除 `GROUP_CODE` 后的无地层先验模型对比（评估在缺少层位标定的新区探井上的迁移能力）；
   - 仅保留历史单向滑窗（causal rolling）的对比实验（若未来希望评估随钻/实时场景）。
5. **混淆矩阵、惩罚代价分解、TreeSHAP 与 `15/9-14` 盲井审计图件重绘**：基于 `phase3_results_v2.pkl` 重新导出对应 V2 图件并核验数值一致性。

---

## 六、必须暂时撤回 / 标记“待重新验证”的 V1.0 旧结论

1. **“引入地质与上下文特征使 XGBoost Macro-F1 提升 +10.2 个百分点（37.5% → 47.7%）、Sandstone-F1 提升 +3.1 个百分点、FORCE 平均惩罚代价下降 9.5%（0.683 → 0.618）”**  
   → 撤回原因：V1 中 Raw 为 `160` 棵树、Geo 为 `200` 棵树，且存在滑窗跨越未标注缺测区间与全局地层编码。**待 V2.0 受控重跑验证。**
2. **“随机划分相比严格按井盲测制造了 Accuracy +11.8 个百分点、Macro-F1 +32.0 个百分点的虚高幻觉”**  
   → 撤回原因：量级方向预期仍成立，但精确数值受 V1 缺测滑窗与全局编码影响。**待 V2.0 重跑更新精确差值。**
3. **“在 `15/9-14` 盲井上 XGBoost 将精确率提升 +39.6 个百分点、F1 提升 +29.7 个百分点，并将 `SHETLAND GP.` 假阳性清零至 0 点”**  
   → 撤回原因：预测值源自 V1 模型缓存，且对比基线采用了含标签 `phi_sh` 基线。**待 V2.0 受控重跑与无标签基线重算验证。**
4. **“传统截止值法识别纯砂岩精确率为 33.8%（或 34.2%），`SHETLAND` 灰岩假阳性占 21.6%（或 21.94%）”**  
   → 修正与部分撤回：该表述混淆了“候选储层物性筛选”与“纯砂岩岩性分类”，且误将白垩岩/泥灰岩统称为灰岩，也混用了占预测阳性比例与 FPR/FDR；精确口径见本文第二节第 3 小节审计表（基于 V1 缓存核实）。无标签 `phi_sh` 基线下的最新数值**待重跑更新**。
5. **“Block 15/9 各井 `ROGALAND` / `VESTLAND` 净砂厚（如 `104.7 m`、`185.3 m`、`20.1 m`）与砂地比（N/G）”**  
   → 修正与待更新：不得称为“地层真厚度”或混同真厚度意义下的 N/G；应表述为“基于 V1 固定步长与有效标注点估算的纯砂岩累计测深井段长度（MD）”，精确缺测感知积分值**待重跑更新**。
