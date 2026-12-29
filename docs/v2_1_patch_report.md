# V2.1 正式训练前补丁报告

**项目**：`north-sea-well-log-facies`  
**基线提交**：`v1.0`（`7f2caa6`）→ `v2.0-stage1`（`b5d1c5a`）→ 本轮 `v2.1-pretrain-patch`  
**整改日期**：2026-12-29  
**本轮边界**：**未**启动 118 口井全量训练，**未**开展大规模消融实验，**未**编造任何未运行的实验指标；目标是保证下一阶段正式训练一次完成，且后续分析、复核、SHAP 与作图无需反复重训。

---

## 一、本轮实际发现的问题

1. **完整井与标注子集的物性基线不一致**：即便 V2.0 已移除 `LITHOLOGY_CODE == 65000` 参与 `phi_sh` 计算，`src/modeling.py` 在构建 `blind_15_9_14_df` 时仍从仅含标注行的 `feat_df` 抽取 `w_sub` 后二次调用 `evaluate_well_petrophysics()`，导致 `15/9-14` `GR P5/P95` 与候选储层点数和完整井直接计算结果不一致（`5,042` vs `5,117`）。
2. **滑动窗口仍受提前删无标签行影响**：V2.0 的 `DEPTH_SEG_ID` 与 `0.50 m` 阈值虽阻止窗口跨越明显缺口，但在 `all_wells_labeled.pkl` 阶段已丢弃有测井曲线但无岩性标签的采样点（例如 `15/9-14` 有 `2,538` 个此类行），损失了真实的邻域测井信息。
3. **缺少全量折外预测（OOF）及分组统计持久化**：V2.0 只保存汇总指标与 `15/9-14` 详细结果，未保存 `oof_predictions_v2.parquet` 以及分井、分岩相、分地层群指标 CSV。
4. **缺少每折模型及预处理参数持久化**：未保存每折 XGBoost Raw/Geo 模型与对应的特征顺序、编码器、划分井清单、依赖版本信息，后续做全量五折 SHAP 或复核需重训。
5. **缓存缺少数据与配置签名校验**：V2.0 在 `use_cache=True` 且文件存在时直接加载旧缓存，超参数、特征集合、划分或数据变动后存在误用旧缓存风险。
6. **`app.py` V1/V2 版本读取不统一**：模型缓存优先读 V2，但 Block 15/9 汇总表仍硬编码读取 `block_15_9_reservoir_summary.csv`（V1 文件），存在静默混用 V1 与 V2 风险。
7. **SHAP 范围与 `PEF` 异常成因表述过强**：单个验证折分层抽样 SHAP（每类最多 280 点，合计 2,500 点）被部分文字表述为“全局解释”；`PEF > 15 b/e` 被绝对表述为“重晶石钻井液污染所致”，且本地 `docs/interview_defense_guide.md` 仍保留多处未标待验证的 V1 数值结论。

---

## 二、修改文件及对应代码逻辑

| 文件 | 主要修改 |
| :--- | :--- |
| [requirements.txt](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/requirements.txt) | 显式补充 `pyarrow>=15.0` 以支持 Parquet 持久化。 |
| [src/config.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/src/config.py) | 新增 V2.1 全部输出路径常量；更新 `EXPERIMENT_CONFIG["version"] = "v2.1"` 并增加 `feature_grid_policy` 与 `petrophysics_baseline_policy`；新增 `resolve_project_artifacts(processed_dir, preferred_version)` 统一路由 `auto / v2 / v1` 并检测 `v2_complete / v2_partial / v1_only / none` 与混用状态。 |
| [src/data_loader.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/src/data_loader.py) | 新增 `attach_sample_id()`；在 `load_single_well()` 与 `build_or_load_dataset_cache()` 中于深度排序前记录 `LAS_ROW_IDX` 并生成全局唯一可追溯 `SAMPLE_ID`（格式 `<WELL>::<LAS_ROW_IDX:06d>`）。 |
| [src/petrophysics.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/src/petrophysics.py) | 修订 `clean_log_outliers()` 文档中关于 `PEF > 15 b/e` 的表述为“可能受井眼环境或钻井液影响，具体成因待钻井液/完井资料核实”。 |
| [src/modeling.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/src/modeling.py) | ① 新增 `build_single_well_full_features()` 与逐井 `.las` 低内存构建器 `build_supervised_feature_table_from_las()`，严格执行“完整原始 `.las` → 质控 → 全井无标签物性 → 全井非监督特征与滑窗 → 唯一 `SAMPLE_ID` → 筛有效标签 → 监督训练 → 按 `SAMPLE_ID` 关联全井物性”，并区分 4 类数据状态（`HAS_VALID_LABEL`、`HAS_PARTIAL_CURVE_MISSING`、真实深度间隔 `DEPTH_SEG_ID`、`IS_DUPLICATE_DEPTH`）；② 新增 `validate_oof_predictions()`、`compute_per_well_metrics()`、`compute_per_lithology_metrics()`、`compute_per_group_metrics()`；③ 新增 `save_fold_xgb_bundle()`、`load_fold_xgb_bundle()`、`predict_with_fold_bundle()`；④ 新增 `compute_data_fingerprint()` 与 `compute_pipeline_signature()` 在 `run_full_phase3_pipeline()` 中实现 SHA-256 缓存校验；⑤ `blind_15_9_14_df` 改为按 `SAMPLE_ID` 一对一关联全井物性列（不再二次重算）；⑥ 增加 `shap_scope_meta` 显式限定单验证折分层抽样范围。 |
| [src/plotting.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/src/plotting.py) | 修正 `plot_shap_feature_importance()` 标题为“单验证折分层抽样 TreeSHAP 特征贡献分析（非全区自然分布全局）”。 |
| [app.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/app.py) | 侧边栏接入 `resolve_project_artifacts()`（支持 `auto / v2 / v1`），统一路由 Phase 3 缓存、Block 15/9 汇总表、OOF 与分井/分岩相/分地层群 CSV；显式警示静态图 `05–10` 为 V1 历史归档与 SHAP 单折分层抽样边界。 |
| [notebooks/03_ml_facies_and_error.ipynb](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/notebooks/03_ml_facies_and_error.ipynb) | 更新代码单元格改为 `all_df=None` 走逐井原始 `.las` V2.1 完整网格流水线；更新 SHAP 说明文字（保留 V1 历史输出未伪造新输出）。 |
| [README.md](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/README.md) & [docs/research_report.md](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/docs/research_report.md) | 同步收紧 `PEF > 15` 异常成因与单折分层 SHAP 范围表述。 |
| `docs/interview_defense_guide.md`（仅本地，未入 Git） | 全面将 V1 撤回结论标注为“V1.0 历史基线（待 V2.1 受控重跑验证）”，同步修正 28 维特征、个百分点、候选储层 vs 纯砂岩、MD vs TST、`PEF > 15` 谨慎表述及 SHAP 范围限制。 |
| [tests/test_v2_1_integration.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/tests/test_v2_1_integration.py) | 新增 6 项 V2.1 端到端集成测试（保留 `tests/test_v2_rigor.py` 全部 9 项）。 |
| [CHANGELOG.md](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/CHANGELOG.md) | 增补 `[v2.1-pretrain-patch]` 中文变更记录。 |

---

## 三、修改前后真实数据复核结果（示范井 `15/9-14`）

数据诊断（完整原始 `.las`）：
- `n_raw_rows = 22,875`
- `n_labeled_rows = 20,336`
- `n_unlabeled_with_valid_logs = 2,538`（无岩性标签但含有效测井曲线，现已全部参与物性基线与滑窗）
- `n_labeled_partial_curve_missing = 3,746`（部分测井曲线缺失）
- `n_true_depth_gaps = 0`（原始 `.las` 无 `> 0.50 m` 深度缺口）
- `n_duplicate_depths = 0`

评价区间 `2350.0–3576.0 m`（有标签评价样本 `n_eval = 8,046`）真实复核对比：

| 入口方式 | `GR P5` | `GR P95` | `phi_sh`（来源） | 候选储层点数 | 其中真砂岩（TP） | 非砂岩（FP） | SHETLAND 非砂岩误判（灰岩 / 白垩岩 / 泥灰岩） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 修改前典型旧逻辑（先按标签筛选再算物性） | `14.971190` | `85.470673` | `0.25`（`high_vsh_log_baseline`） | `5,042` | `1,726` | `3,316` | `1,106`（`862 / 160 / 84`） |
| V2.1 入口 A：完整井直接 `evaluate_well_petrophysics()` | **`14.630042`** | **`87.219177`** | `0.25`（`high_vsh_log_baseline`） | **`5,117`** | **`1,732`** | **`3,385`** | **`1,107`（`861 / 160 / 86`）** |
| V2.1 入口 B：`build_single_well_full_features()` → 筛标签 → 按 `SAMPLE_ID` 关联 | **`14.630042`** | **`87.219177`** | `0.25`（`high_vsh_log_baseline`） | **`5,117`** | **`1,732`** | **`3,385`** | **`1,107`（`861 / 160 / 86`）** |

**结论**：V2.1 入口 A 与入口 B 逐点完全一致（浮点容差 `1e-6` 内零差异），彻底消除“先筛标签再算基线”导致的系统性漂移。

---

## 四、测试执行命令及实际运行结果

执行命令：
```powershell
.\.venv\Scripts\python.exe -m py_compile src/config.py src/data_loader.py src/evaluation.py src/petrophysics.py src/modeling.py src/plotting.py app.py tests/test_v2_rigor.py tests/test_v2_1_integration.py
.\.venv\Scripts\pytest.exe -v tests\
```

实际结果：**`15 passed, 1 warning in 4.66s`**（该 warning 为 XGBoost CUDA 模型接收 CPU NumPy 矩阵预测时的提示，自动回退 DMatrix，预测结果 100% 一致；无任何失败或跳过项）：

- `tests/test_v2_rigor.py`（原 9 项全部保留通过）：
  - `test_train_val_wells_disjoint_and_manifest_roundtrip` — **PASSED**
  - `test_each_valid_sample_has_single_oof_prediction` — **PASSED**
  - `test_rolling_windows_do_not_cross_wells_or_depth_gaps` — **PASSED**
  - `test_features_exclude_labels_and_petrophysics_is_label_free` — **PASSED**
  - `test_force_penalty_matrix_code_alignment` — **PASSED**
  - `test_shetland_fp_statistics_hand_calculated` — **PASSED**
  - `test_vsh_and_porosity_formulas_hand_calculated` — **PASSED**
  - `test_non_uniform_step_duplicate_and_gap_thickness` — **PASSED**
  - `test_metrics_and_group_encoder_unseen_and_missing_classes` — **PASSED**
- `tests/test_v2_1_integration.py`（本轮新增 6 项全部通过）：
  - `test_15_9_14_full_well_petrophysics_consistency_across_entry_points` — **PASSED**
  - `test_removing_labels_keeps_petrophysics_and_neighborhood_features_identical` — **PASSED**
  - `test_two_consecutive_unlabeled_valid_log_samples_participate_in_rolling_window` — **PASSED**
  - `test_oof_parquet_save_reload_metric_consistency` — **PASSED**
  - `test_small_multiwell_e2e_oof_models_and_cache_signature` — **PASSED**（6 井 × 40 行含无标签有效测井行；验证 6 个模型包重载预测 100% 一致、`SAMPLE_ID` 物性关联一致、缓存命中与改参失效）
  - `test_v1_v2_artifact_version_auto_selection` — **PASSED**

---

## 五、新增缓存及输出文件说明（正式运行后生成，当前尚未生成全量 V2.1 文件）

| 路径 | 用途 |
| :--- | :--- |
| `data/processed/supervised_features_v2.parquet` | 逐井从完整原始 `.las` 计算物性与全井无标签特征后，筛选出的监督特征总表（含全局唯一 `SAMPLE_ID` 与全井物性列） |
| `data/processed/cv_well_splits_v2.csv` | 持久化五折井划分清单（`well_id, fold, n_samples, dominant_lith_code`） |
| `data/processed/oof_predictions_v2.parquet` | 全量 4 模型折外预测（含 `SAMPLE_ID, WELL, DEPTH_MD, GROUP, FOLD, TRUE_CODE, PRED_LR, PRED_RF, PRED_XGB_RAW, PRED_XGB_GEO, PENALTY_RAW, PENALTY_GEO`） |
| `data/processed/per_well_metrics_v2.csv` | 按井拆解的盲测指标（XGB Raw vs Geo） |
| `data/processed/per_lithology_metrics_v2.csv` | 12 类岩相逐类 Precision/Recall/F1/平均惩罚代价 |
| `data/processed/per_group_metrics_v2.csv` | 按 NPD 地层群拆解的盲测指标与纯砂岩 F1 |
| `data/processed/models_v2/` | 每折 `xgb_raw_fold{k}.json`、`xgb_geo_fold{k}.json` 及配套 `*_meta.json`（含特征顺序、类别映射、折内 `StratigraphicGroupEncoder`、训练/验证井清单、随机种子、实验配置及依赖版本） |
| `data/processed/phase3_results_v2.pkl` | 带 SHA-256 `pipeline_signature` 的主汇总缓存（不覆盖 V1 `phase3_results.pkl`） |
| `data/processed/block_15_9_reservoir_summary_v2.csv` | Block 15/9 缺测感知 MD 积分与标签覆盖率汇总（不覆盖 V1 CSV） |

---

## 六、是否已经具备正式全量重跑条件？

**是——已具备一次性正式全量重跑条件。**

理由：
1. 完整原始 `.las` → 无标签物性 → 全井邻域滑窗 → `SAMPLE_ID` 关联监督训练与评价链路已在真实 `15/9-14` 井上验证零差异；
2. 统一受控超参数、持久化五折井清单、折内编码器、全量 OOF 5 项强校验、每折 XGBoost 模型包落盘与重载一致、SHA-256 缓存失效检查均已通过自动化测试；
3. V1.0 历史归档与 V2.1 产物严格隔离，`app.py` 具备自动/显式版本选择与混用警示。

**建议下阶段运行注意**：
- 若运行 118 口井全量 `run_full_phase3_pipeline(all_df=None, ...)` 时希望更干净地避免 XGBoost CUDA 预测时的 device warning，可后续按需给 `clf.predict` 传入一致设备或保持现状（不影响预测一致性）。
- 全量重跑完成后应同步运行 `notebooks/02` 生成 `block_15_9_reservoir_summary_v2.csv`，随后再统一重绘 V2 图件并更新对外报告结论。

---

## 七、尚未开展的研究实验（留待下一阶段执行）

1. 118 口井全量 `notebooks/03` V2.1 受控正式重跑（生成 `phase3_results_v2.pkl`、`oof_predictions_v2.parquet`、`models_v2/` 及三份分组 CSV）；
2. Block 15/9 `notebooks/02` 缺测感知 MD 积分与无标签 `phi_sh` 基线重跑（生成 `block_15_9_reservoir_summary_v2.csv`）；
3. 基于 `models_v2/` 的 **五折自然分布 TreeSHAP** 分析（替代当前单验证折分层抽样 SHAP）；
4. 去除 `GROUP_CODE` 的无地层先验消融实验；
5. 单向因果滑窗（causal rolling）vs 中心对称滑窗对比（若未来评估实时随钻适用性）；
6. 依托 V2.1 正式新结果重新导出全部图件并修订 `README.md` / `docs/research_report.md` / 本地 `docs/interview_defense_guide.md` 中标注“待验证”的 V1 数值。
