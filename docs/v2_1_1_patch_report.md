# V2.1.1 训练前缓存与完整性补丁报告

**项目**：`north-sea-well-log-facies`  
**版本演进**：`v1.0`（`7f2caa6`）→ `v2.0-stage1`（`b5d1c5a`）→ `v2.1-pretrain-patch`（`11d4d5a`）→ 本轮 `v2.1.1-cache-patch`  
**整改日期**：2026-12-29  
**本轮边界**：未进行大规模重构、未增加新机器学习算法、**未启动 118 口井全量训练**、未推送至 GitHub。

---

## 一、本轮修复的三个已复现问题

1. **监督特征表缓存错误复用**：V2.1 中 `build_supervised_feature_table_from_las()` 在 `well_ids=None` 且缓存文件存在时直接读取 parquet，未验证缓存对应的井名集合、全量/子集属性或特征工程版本，导致 2 口井子集缓存（38,053 行）可被 118 口井全量请求错误复用。
2. **数据版本指纹覆盖不足**：V2.1 的 `compute_data_fingerprint()` 仅哈希 `SAMPLE_ID`、`LITHOLOGY_CODE` 和 `GR`；当 `RHOB` 全改为 `2.0` 或 `GROUP`/其他输入特征/惩罚矩阵发生变化时，指纹保持不变，无法使旧缓存失效。
3. **实验产物完整性校验不足**：V2.1 命中主缓存时仅检查 `oof_path` 是否存在，未检查五折井清单、三张分组评价 CSV 与每折 XGBoost Raw/Geo 模型及元数据；缺失模型或评价 CSV 时仍可能直接返回缓存结果。

---

## 二、修改文件及对应逻辑

| 文件 | 修改内容 |
| :--- | :--- |
| [src/config.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/src/config.py) | 新增独立 V2.1.1 输出目录 `V2_RESULTS_DIR = data/processed/v2_1_1/`，将全部官方 V2 路径迁入该目录（保留 V1 `phase3_results.pkl` 与 `block_15_9_reservoir_summary.csv` 原样不动）；更新 `EXPERIMENT_CONFIG["version"] = "v2.1.1"` 并集中定义 `rolling_short_window=11`、`rolling_long_window=51`；更新 `resolve_project_artifacts()` 优先检测 `v2_1_1/` 并兼容扁平目录。 |
| [src/modeling.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/src/modeling.py) | ① `build_single_well_full_features()`、`build_feature_table()` 与 `build_supervised_feature_table_from_las()` 参数化 `rolling_short_window` / `rolling_long_window` / `vsh_cutoff` / `phi_cutoff`；② 禁止 `well_ids != None` 写入官方全量缓存路径 `SUPERVISED_FEATURES_V2_PATH`；③ 新增 `compute_las_files_version()`、`compute_group_tops_version()`、`compute_penalty_matrix_fingerprint()` 与伴随 `.manifest.json`（严格校验 `feature_version`、`is_full_dataset`、具体井名列表、上游 LAS/分层版本、缺测阈值、滑窗长度、物性截止值、`qc_bounds` 及特征列，命中缓存时打印实际井数与样本数）；④ 新增 `verify_force_dataset_before_training()` 在正式训练前核验原始 LAS 井数、监督训练井数和样本数；⑤ `compute_data_fingerprint()` 扩展至全部实际模型输入列与物性列（含 NaN 掩码）、`SAMPLE_ID`、`WELL`、`DEPTH_MD`、`LITHOLOGY_CODE`、`GROUP`、预处理配置、上游数据版本及 FORCE 惩罚矩阵，并写入 `compute_pipeline_signature()`；⑥ 新增 `verify_experiment_artifacts()` 检查 7 类产物（主缓存、OOF、五折井清单、三张评价 CSV、各折 XGBoost Raw/Geo 模型与元数据）：仅评价 CSV 缺失时从 OOF 自动恢复免重训，模型缺失时明确警告且不得报完整。 |
| [notebooks/02_petrophysics_and_correlation.ipynb](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/notebooks/02_petrophysics_and_correlation.ipynb) | 汇总输出路径改为 `BLOCK_15_9_V2_SUMMARY_PATH`（`data/processed/v2_1_1/block_15_9_reservoir_summary_v2.csv`）。 |
| [notebooks/03_ml_facies_and_error.ipynb](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/notebooks/03_ml_facies_and_error.ipynb) | 首次正式全量运行入口显式配置：`all_df=None`、`use_cache=False`、`force_rebuild_features=True`、`save_models=True`、全量 OOF 保存启用，并全部指向独立目录 `data/processed/v2_1_1/`。 |
| [tests/test_v2_1_1_cache_regression.py](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/tests/test_v2_1_1_cache_regression.py) | 新增 6 项回归测试（保留原有 15 项测试）。 |
| [CHANGELOG.md](file:///f:/gemini%20work/地勘/north-sea-well-log-facies/CHANGELOG.md) | 增补 `[v2.1.1-cache-patch]` 修改记录。 |

---

## 三、自动化测试执行结果

执行命令：
```powershell
.\.venv\Scripts\python.exe -m py_compile src/config.py src/data_loader.py src/evaluation.py src/petrophysics.py src/modeling.py src/plotting.py app.py tests/test_v2_rigor.py tests/test_v2_1_integration.py tests/test_v2_1_1_cache_regression.py
.\.venv\Scripts\pytest.exe -v tests\
```

实测结果：**`21 passed, 1 warning in 13.15s`**（原 9 项 V2.0 + 6 项 V2.1 全部保持通过；该 warning 为 XGBoost CUDA 模型接收 CPU NumPy 矩阵预测提示，预测值一致）：

| 新增回归测试 | 验证点 | 结果 |
| :--- | :--- | :---: |
| `test_subset_cache_never_reused_for_full_request_and_cannot_overwrite_official` | 2 口井子集缓存不被全量 3 口井请求误用；子集写入官方全量缓存路径触发 `ValueError` | **PASSED** |
| `test_same_count_different_well_names_cache_not_reused` | 同为 2 口井但井名集合不同（`14+15` vs `14+23`）强制重建 | **PASSED** |
| `test_rhob_change_changes_data_fingerprint_and_penalty_matrix` | 仅改 `RHOB=2.0`（保留 `SAMPLE_ID`/`LITHOLOGY_CODE`/`GR` 不变）与修改惩罚矩阵均使指纹变化 | **PASSED** |
| `test_group_change_invalidates_experiment_cache` | 修改 `GROUP` 列使 `data_fingerprint` 与 `pipeline_signature` 失效并重算 | **PASSED** |
| `test_rolling_window_and_gap_threshold_change_invalidates_feature_cache` | 修改 `gap_threshold_m` 或 `rolling_short_window` 使特征缓存失效并实际改变特征值 | **PASSED** |
| `test_incomplete_artifacts_detected_and_csv_recovered_from_oof` | 删除 `per_well_metrics_v2.csv` 可从 OOF 无重训恢复；删除 `xgb_geo_fold0.json` 被明确标为 `complete=False` | **PASSED** |

---

## 四、V2.1.1 正式全量训练前检查清单

以下每项均已在本次会话中通过代码与本地实测核验：

- [x] **原始 `.las` 文件数量**：`list_las_files(LAS_DIR)` 实测 **`118`** 口井。
- [x] **全新独立 V2 结果目录**：`data/processed/v2_1_1/` 当前尚未创建（`exists: False`），完全干净。
- [x] **V1.0 历史归档完好**：Git tag `v1.0` 指向 `7f2caa6`；`data/processed/phase3_results.pkl`（`True`）与 `data/processed/block_15_9_reservoir_summary.csv`（`True`）原样保留。
- [x] **`notebooks/03` 正式运行入口已确认**：
  - `all_df=None`（逐口从完整原始 `.las` 构建全井物性与非监督特征）
  - `use_cache=False`（首次正式运行不复用任何缓存）
  - `force_rebuild_features=True`（首次正式运行强制重建全量监督特征表与 `.manifest.json`）
  - `save_models=True`（保存每折 `xgb_raw_fold{k}.json`、`xgb_geo_fold{k}.json` 及配套 `*_meta.json` 至 `data/processed/v2_1_1/models_v2/`）
  - `oof_path=OOF_PREDICTIONS_V2_PATH`（启用全量 OOF Parquet 保存与 5 项强校验）
  - `splits_manifest_path=CV_WELL_SPLITS_PATH`、`per_well/per_lith/per_group_path`、`cache_path=PHASE3_V2_CACHE_PATH` 均指向 `data/processed/v2_1_1/`
- [x] **自动化测试全通过**：`pytest` **`21 passed, 1 warning in 13.15s`**。
- [x] **训练前/后核验机制就绪**：启动时自动打印 `[DATASET VERIFY]`（原始 LAS 井数、监督训练井数、样本总数）；完成时自动校验全部 7 类产物并写入 `results["artifact_completeness"]`。
- [ ] **尚未启动**：全量 118 口井 `notebooks/03` 与 `notebooks/02` 正式重跑（等待用户下达启动指令）。
