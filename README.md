# North Sea Well-Log Facies & Reservoir Evaluation

**基于挪威北海真实测井数据的岩相智能识别、受控特征消融与储层精细评价**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset: FORCE 2020](https://img.shields.io/badge/Dataset-FORCE%202020%20(118%20Wells)-1F618D)](https://zenodo.org/records/4351156)
[![Tests: 27 passed](https://img.shields.io/badge/Pytest-27%20passed-27AE60)](tests/)
[![Version: v2.2.1](https://img.shields.io/badge/Release-v2.2.1-C0392B)](https://github.com/wtznb319/north-sea-well-log-facies/releases)

本项目是一个面向油气勘探方向的开源研究仓库，基于公开的 **FORCE 2020** 挪威北海 **118 口真实探井**（`2,337,639` 条原始完整测井网格行、`1,431,383` 条有效岩相标注采样点），构建从**测井数据质控（QC）→ 无标签全井岩石物理评价与 Block 15/9 连井对比 → 严格防数据泄露受控基准实验 → 地质上下文特征消融（`A`–`E`）与 `SHETLAND GP.` 等误报对齐排序诊断**的完整可复现研究流程，并配套 Streamlit 交互式测井工作台。

> [!NOTE]
> **研究里程碑与科学边界声明（当前正式版本：`v2.2.1`；初版基线完整保留于标签 `v1.0`）**
> - **产物隔离**：V1.0 原始图件与缓存保留于 `figures/01..10.png` 及历史目录；V2.1.1 正式受控实验图件位于 `figures/v2_1_1/`；V2.2 / V2.2.1 消融与诊断图件位于 `figures/v2_2/`。
> - **适用范围**：特征工程采用单井完整曲线分位数统计（P5/P95、中位数）与中心对称滑窗，属于**完整测井资料条件下的离线解释（offline full-well interpretation）**，不等同于随钻实时预测（LWD/MWD）。
> - **厚度与任务口径**：文中所有纵向长度均为防重复、断缺测的**累计测深井段长度（MD）**，缺乏可靠井斜与地层产状数据时**不得称为地层真厚度（TST）**；`Vsh ≤ 0.40 & φe ≥ 0.10` 属于**候选储层物性筛选条件**，不得直接等同于纯砂岩岩性分类标准。
> - **可解释性与诊断边界**：当前 TreeSHAP 仅基于包含 `15/9-14` 的**单个验证折分层抽样**，不代表全部 118 口井自然分布的全局解释；V2.2.1 等误报对齐利用验证折真实标签对齐 FP 上限，属于**观察性事后诊断（非可部署阈值）**。

---

## 一、版本演进与研究报告导航

| 版本 / 标签 | 核心里程碑 | 详尽报告 |
| :--- | :--- | :--- |
| **`v1.0`** *(tag)* | 初版全流程跑通、类期刊报告、Streamlit 工作台（保留作历史对照） | [docs/research_report.md](docs/research_report.md) |
| **`v2.0`** | 第一阶段科研严谨性整改：统一超参数、折内编码、分段滑窗、分离物性筛选与岩性分类、MD 积分与 pytest | [docs/v2_audit_report.md](docs/v2_audit_report.md) |
| **`v2.1`** | 正式训练前补丁：全井原始网格预处理、`SAMPLE_ID` 全程追溯、OOF Parquet 与折模型持久化、SHA-256 缓存签名 | [docs/v2_1_patch_report.md](docs/v2_1_patch_report.md) |
| **`v2.1.1`** | 缓存与产物完整性加固 + **第一批 118 口井正式受控全量基准实验**（独立输出隔离） | [补丁报告](docs/v2_1_1_patch_report.md) · [全量实验报告](docs/v2_1_1_full_experiment_report.md) |
| **`v2.2`** | 五组特征消融（`A`–`E`）、`SHETLAND GP.` 四口径二分类审计与 4 口重点井深度异常分析 | [docs/v2_2_ablation_and_shetland_report.md](docs/v2_2_ablation_and_shetland_report.md) |
| **`v2.2.1`** *(latest)* | **`SHETLAND GP.` 等误报对齐与分折排序复核**（拆解工作点偏移 vs 排序退化，27 项测试全部通过） | [§6.3 补充诊断](docs/v2_2_ablation_and_shetland_report.md) · [CHANGELOG.md](CHANGELOG.md) |

---

## 二、核心研究成果展示

### 阶段 1：118 口井数据质控（QC）与经典测井特征

- **数据规模与状态诊断**：`118` 个原始 `.las` 文件 / `118` 口唯一探井，原始完整测井网格 `2,337,639` 行；其中有效岩相标注 **`1,431,383` 行**，无岩性标签但含有效测井曲线的 **`881,043` 行**在 V2.1+ 中全部保留参与全井物性基线、归一化与滑动窗口计算；原始 `.las` 中 `> 0.50 m` 深度缺口与重复深度均为 `0`。
- **严重类不均衡**：泥页岩（`65000`）占 **61.27%**（`877,043` 点），砂岩（`30000`）占 **14.51%**（`207,704` 点），砂泥互层（`65030`）占 **12.63%**（`180,820` 点），而白云岩（`0.17%`）、硬石膏（`0.13%`）与结晶基底（`0.01%`，仅 1 口井）极罕见——因此建模评估必须结合 **FORCE 非对称惩罚矩阵 + 12 类 Macro-F1**，避免仅看 Accuracy。
- **典型工程质控发现**：`PEF`（光电吸收指数）有 **4.17%（`36,857` 点）大于 15 b/e**（最高 `383.13`），**可能受到井眼环境或钻井液（如潜在重晶石加重泥浆体系）影响**，具体成因尚需结合钻井液记录与完井资料进一步验证；后续阶段对超出物理合理边界的异常值预先置缺清洗。

![FORCE 2020 测井数据集全局质控与特征概览](figures/01_dataset_qc_overview.png)

![15/9-14 井深部目的层综合测井柱状图放大](figures/02b_well_15_9_14_reservoir_zoom.png)

![FORCE 2020 主要岩相经典岩石物理三联交会图](figures/03_petrophysical_crossplots.png)

---

### 阶段 2：无标签全井岩石物理评价与 Block 15/9 多井连井对比（V2.1.1 正式结果）

- **全井无标签基线一致性核验（`15/9-14`，`2350–3576 m`）**：严格基于完整原始测井网格（`22,875` 行）先计算无标签物性参数（`GR P5 = 14.630042`，`GR P95 = 87.219177`，`phi_sh = 0.25`），再按 `SAMPLE_ID` 关联评价段 `8,046` 个有效标注点（真纯砂岩 `1,915` 点、真非砂岩 `6,131` 点）。
- **“传统物性截止值作砂岩代理”的局限性审计**：`Vsh ≤ 0.40 & φe ≥ 0.10` 在该段筛出候选储层 **`5,117` 点**（累计 MD `777.71 m`）；若误用作纯砂岩分类代理，精确率仅 **`33.85%`**（F1 `49.26%`），并在 `SHETLAND GP.` 段产生 **`1,107` 个真实非砂岩误判**（灰岩 `861`、白垩岩 `160`、泥灰岩 `86`，纯碳酸盐岩 `1,021` 点）。
- **Block 15/9 五井连井对比与标签覆盖率审计（累计测深 MD，非 TST）**：
  - 古新世 **`ROGALAND GP.`**（Heimdal 海底扇砂体）由南西向北东呈现侧向尖灭与再发育：`104.73 m`（`15/9-14`）→ `20.06 m`（`15/9-23`）→ **`0.00 m`**（`15/9-15`）→ `96.67 m`（`15/9-13`）→ `95.30 m`（`15/9-17`）；
  - 中侏罗统 **`VESTLAND GP.`** 在 `15/9-14` 纯砂岩 `185.29 m`（标签覆盖率 `99.24%`，标注口径 `53.39%` / 观测口径 `52.99%`），在 `15/9-23` 标签覆盖率为 **`91.13%`**（显式区分标注口径 **`26.00%`** 与观测口径 **`23.69%`**），在 **`15/9-15` 缺失**。

![V2.1.1 15/9-14 单井岩石物理评价与传统截止值陷阱](figures/v2_1_1/04_well_15_9_14_petrophysics.png)

![V2.1.1 Block 15/9 五井连井地层与砂体对比剖面](figures/v2_1_1/05_well_correlation_block_15_9.png)

![V2.1.1 Block 15/9 主力地层岩石物理特征与储层非均质性定量评价](figures/v2_1_1/06_block_15_9_heterogeneity.png)

---

### 阶段 3：V2.1.1 防数据泄露审计与 118 口井正式受控基准

- **数据泄露幻觉定量审计**（等距 1/3 采样，`n_eval = 477,128`，相同 `n_estimators=120`）：随机 5 折交叉验证（同井相邻点泄露）得到 Accuracy **`87.82%`**、Macro-F1 **`80.84%`**、平均惩罚 **`0.3187`**；严格按井分组盲测（`StratifiedGroupKFold`）真实泛化为 Accuracy **`76.15%`**、Macro-F1 **`48.81%`**、惩罚 **`0.6064`**——随机划分凭空制造了 **Accuracy `+11.67` 个百分点、Macro-F1 `+32.03` 个百分点** 的虚高幻觉。
- **全量 118 口井（`n_eval = 1,431,383`）受控基准对比**（`XGBoost Raw` 与 `+Geo` 统一 `n_estimators=200`、相同五折井划分、种子 `42+fold_i`、原生 NaN 处理、无样本权重）：

| 模型 | 特征维数 | Accuracy | Weighted-F1 | Sandstone-F1 | Macro-F1 (12类) | FORCE 平均惩罚代价 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Raw Logs)* | 10 | 71.23% | 65.21% | 58.53% | 34.67% | 0.7935 |
| Random Forest (Raw Logs)* | 10 | 73.95% | 70.50% | 72.05% | 41.39% | 0.6857 |
| XGBoost (Raw Point Logs, 200 trees) | 10 | 73.53% | 70.87% | 72.87% | 37.42% | 0.6845 |
| **XGBoost (+Geo Context, 200 trees)** | **28** | **76.00%** | **74.10%** | **76.08%** | **48.74%** | **0.6091** |

*\*注：LR 按既定基线使用每折 `150,000` 行子样本（5 折均触发 `lbfgs max_iter=200` 未收敛警告，未额外调参）；RF 使用 `max_samples=0.25`。受控对比 `XGB Geo − Raw`：Accuracy **`+2.48`** 个百分点、Macro-F1 **`+11.32`** 个百分点、Sandstone-F1 **`+3.21`** 个百分点、平均惩罚 **`−0.0754`（相对 `−11.01%`）**；逐井维度 **99 口井惩罚改善、19 口井恶化**。*

- **示范井 `15/9-14`（`2350–3576 m`，Fold 4 盲测）**：纯砂岩分类中 `XGB Geo` 精确率 **`74.25%`**、F1 **`79.63%`**，`SHETLAND GP.` 非砂岩误判 **`0` 点**（`XGB Raw` 精确率 `56.76%`、F1 `69.26%`、`SHETLAND` 误判 `268` 点）。
- **不利现象与误差剖析**：`砂泥互层→泥页岩`（`27.94%`）、`泥页岩→砂泥互层`（`12.57%`）与 `砂岩→泥页岩`（`11.62%`）合计占总惩罚代价 **`52.12%`**；**结晶基底**仅见于 1 口井（盲测召回 `0.00%`）；白云岩 Geo 召回率仍仅 `2.09%`。**TreeSHAP 仅基于 Fold 4 分层抽样**，不得表述为全量自然分布全局解释。

![V2.1.1 防数据泄露验证与 118 口井 5 折盲井模型对比](figures/v2_1_1/07_model_benchmark_and_leakage.png)

![V2.1.1 XGBoost 盲测混淆矩阵与 Top 10 惩罚代价误差对](figures/v2_1_1/08_confusion_and_penalty_matrix.png)

![V2.1.1 单验证折分层抽样 TreeSHAP 特征重要性](figures/v2_1_1/09_shap_feature_importance.png)

![V2.1.1 示范井 15/9-14 盲井诊断审计](figures/v2_1_1/10_blind_well_15_9_14_error_audit.png)

---

### 阶段 4：V2.2 特征消融（`A`–`E`）、`SHETLAND GP.` 漏判研究与 V2.2.1 等误报排序诊断

严格复用 V2.1.1 特征表、五折井划分与已存 `A`/`E` OOF，**仅新增训练 `B`/`C`/`D`**（统一 200 棵树，总耗时 `133.49 s`，且自动化测试确认 `E \ D == {"GROUP_CODE"}`）：

| 组别 | 特征构成（维数） | Accuracy (主) | 12 类 Macro-F1 (主) | Sandstone-F1 (主) | FORCE 惩罚 (主, ↓) | 三类碎屑岩均值 F1 (辅)* | 去蒸发岩 10 类 F1 (辅)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A** | 原始测井（10维，复用 V2.1.1） | 73.53% | 37.42% | 72.87% | 0.6845 | 61.42% | 34.50% |
| **B** | A + 岩石物理/单井归一（15维） | 73.87% | 37.83% | 73.06% | 0.6743 | 62.05% | 34.75% |
| **C** | A + 纵向邻域滑窗（22维） | 74.05% | 41.96% | 73.12% | 0.6702 | 61.82% | 35.71% |
| **D** | 全部增强，**不含 `GROUP_CODE`**（27维） | 74.53% | 43.11% | 73.08% | 0.6585 | 62.52% | 37.11% |
| **E** | **D + `GROUP_CODE`**（28维，复用 V2.1.1） | **76.00%** | **48.74%** | **76.08%** | **0.6091** | **64.88%** | **41.95%** |

*\*辅助指标仅用于拆解增量来源，不替代官方 12 类 Macro-F1。`A → E` 的 `+11.32` 个百分点 Macro-F1 增量中，**石盐（4 井）+ 硬石膏（10 井）贡献了 `+5.11` 个百分点（`45.13%`）**；`D → E` 中两类蒸发岩占 `28.40%`，且全区 **92 口井惩罚改善、26 口井恶化**。*

**核心新发现（诚实保留不利结果与反例）：**
1. **`SHETLAND GP.` 内部 `D → E` 双向权衡**（`n=308,316`，真砂岩 `3,615` 点、占 `1.17%`）：加入 `GROUP_CODE` 使非砂岩 FP 从 **`10,931` 骤降至 `2,570`**（FPR `3.59% → 0.84%`），但真砂岩 TP 同步从 **`969` 骤降至 `304`**（Recall `26.81% → 8.41%`）；34 口含砂井逐井净变化中，`A → D` 为 **15 升 / 16 平 / 3 降**，而 **`D → E` 为 0 升 / 15 平 / 19 降**。此外 **`CROMER KNOLL GP.`**（95 井、`65,742` 点）在 `D → E` 后也出现 Accuracy **`−2.03`** 个百分点、砂岩 F1 **`−8.62`** 个百分点的明显恶化。
2. **拒绝单一归因（4 口重点井审计）**：
   - `15/9-14`（无真砂岩）：正面清除假阳性（`A=268 → D=137 → E=0`；注：`BS` 100% 缺失，`washout=0.0%` 不得解读为井壁规则）；
   - `25/10-10`（厚砂体，最大 MD `31.31 m`）：`A=380 → D=424 → E=96`，**`D → E` 为主跌段**（但砂岩本身 `GR~77 API`、`PEF~5.31 b/e`）；
   - `34/12-1`（薄互层，中位 MD `0.91 m`）：`A=162 → B=25 → C=140 → D=34 → E=0`，**主跌发生在 `A → B`（`−137`）** 而非仅 `D → E`（`−34`）；
   - `34/8-7 R`（无 `SHETLAND GP.`，`PEF` 100% 缺失、`CALI > BS` 占比 `84.39%`）：惩罚 `A=0.6774 → B=0.9932 → D=1.0038 → E=1.0072`，**`E − D` 仅 `+0.0034`**，退化主要源于 `B`/`D` 特征与严重井眼/缺测条件耦合。
3. **V2.2.1 等误报对齐与分折排序诊断（观察性事后诊断，非可部署阈值）**：回放已落盘折模型对齐 `FP=10,931` 后，`E`（分差）TP 由 `304` 恢复至 **`853`**（工作点下移解释原 `−665` 差距中的 **`82.6%`**，剩余 `−116`）；`E@10931` 平均 FORCE 惩罚 **`0.5813`** 仍优于 `D_argmax`（`0.6364`）。分折 `FPR ≈ 1.0%` 下，**折 1–4 均 `E > D`，仅折 0（含 `25/10-10` 与 `34/2-4`）`D` 占优**（`369 vs 198`）；同时仅在 34 口含砂井内部排序时 `D` 概率 AP（`0.1554`）高于 `E`（`0.1187`）。

![V2.2 五组特征消融主/辅指标与 FORCE 惩罚对比](figures/v2_2/01_ablation_overall_performance.png)

![V2.2 SHETLAND GP. 内部 Recall 与 FPR 权衡](figures/v2_2/04_shetland_recall_vs_fpr_tradeoff.png)

![V2.2 34 口含砂 SHETLAND 井 A/D/E 逐井对比](figures/v2_2/05_shetland_34_sand_wells_comparison.png)

![V2.2 25/10-10 典型砂岩漏判井段 10 道综合诊断图](figures/v2_2/06_well_25_10_10_shetland_diagnostic.png)

![V2.2.1 SHETLAND GP. 等误报对齐与分折排序诊断](figures/v2_2/10_shetland_matched_fp_and_fold_ranking.png)

---

## 三、仓库结构

```text
north-sea-well-log-facies/
├── README.md                          # 项目主页（V2.1.1 / V2.2 / V2.2.1 正式成果展示）
├── CHANGELOG.md                       # 完整中文版本修改日志（v1.0 → v2.2.1）
├── LICENSE                            # MIT 开源协议
├── pyproject.toml                     # Python 项目配置（Requires Python 3.12）
├── requirements.txt                   # 依赖包清单（含 pyarrow）
├── app.py                             # Streamlit 纯 Python 交互式测井与盲井诊断工作台
├── data/                              # 原始与处理产物（gitignored，仅保留 .gitkeep）
│   ├── raw/                           # FORCE 2020 官方文件与 .las（由下载脚本获取）
│   └── processed/                     # v2_1_1/ 与 v2_2/ 隔离缓存、OOF、模型包与 CSV 汇总
├── notebooks/
│   ├── 01_data_qc_and_eda.ipynb              # 阶段 1：全局 QC、岩相分布与交会图
│   ├── 02_petrophysics_and_correlation.ipynb # 阶段 2：无标签全井物性与 Block 15/9 连井对比
│   └── 03_ml_facies_and_error.ipynb          # 阶段 3：受控 118 井基准、OOF/模型持久化与 SHAP
├── src/
│   ├── config.py                      # 路径、版本隔离、官方编码常量、超参数与绘图样式
│   ├── data_loader.py                 # LAS 解析、SAMPLE_ID 生成、地层挂载与惩罚矩阵读取
│   ├── petrophysics.py                # 清洗、无标签 phi_sh、候选储层筛选与缺测感知 MD 积分
│   ├── evaluation.py                  # 统一评价函数与 SHETLAND 真实非砂岩假阳性细拆
│   ├── modeling.py                    # 全井特征网格、缓存清单与指纹、折模型持久化、受控 CV 与 SHAP
│   ├── ablation_v2_2.py               # V2.2 五组特征消融（A–E）、四口径审计与重点井分析
│   ├── shetland_ranking_audit.py      # V2.2.1 等误报对齐回放与分折排序诊断（无重训）
│   ├── plotting.py                    # 阶段 1–3 出版级科研图件
│   ├── plotting_v2_2.py               # V2.2 / V2.2.1 全部 10 张专题研究图件
│   └── download_data.py               # 从 Zenodo 官方源自动下载并解压 FORCE 2020 数据
├── tests/                             # 27 项自动化测试（pytest）
│   ├── test_v2_rigor.py               # V2.0 核心严谨性测试（9 项）
│   ├── test_v2_1_integration.py       # V2.1 真实井端到端集成测试（6 项）
│   ├── test_v2_1_1_cache_regression.py# V2.1.1 缓存/指纹/完整性回归测试（6 项）
│   └── test_v2_2_ablation.py          # V2.2 / V2.2.1 消融、混淆口径与等误报测试（6 项）
├── figures/
│   ├── 01..10.png                     # 阶段 1 与 V1.0 历史基线成图（完整保留）
│   ├── v2_1_1/04..10.png              # V2.1.1 正式受控实验成图（7 张）
│   └── v2_2/01..10.png                # V2.2 / V2.2.1 消融与 SHETLAND 诊断成图（10 张）
└── docs/                              # 全套中文审计与实验报告
    ├── research_report.md
    ├── v2_audit_report.md
    ├── v2_1_patch_report.md
    ├── v2_1_1_patch_report.md
    ├── v2_1_1_full_experiment_report.md
    └── v2_2_ablation_and_shetland_report.md
```

---

## 四、快速开始（复现环境）

```powershell
# 1. 创建 Python 3.12 虚拟环境（推荐使用 uv）
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. 下载 FORCE 2020 官方数据集（约 162 MB）并解压至 data/raw/las/
.venv\Scripts\python.exe src/download_data.py
# 若触发 Zenodo 人机验证，手动下载 5 个文件到 data/raw/ 后执行：
# .venv\Scripts\python.exe src/download_data.py --extract-only

# 3. 运行全套 27 项自动化测试
.venv\Scripts\pytest.exe -v tests\

# 4. 复现 V2.2 特征消融（仅新训 B/C/D，复用 V2.1.1 A/E）与 V2.2.1 等误报回放（无重训）
.venv\Scripts\python.exe src/ablation_v2_2.py
.venv\Scripts\python.exe src/shetland_ranking_audit.py

# 5. 启动 JupyterLab 或 Streamlit 交互工作台
.venv\Scripts\jupyter-lab.exe
.venv\Scripts\streamlit.exe run app.py
```

---

## 五、数据来源、授权与引用

本仓库**不包含**任何涉密数据，也不直接打包上传大体积原始 `.las`、`parquet` 或模型权重文件。原始测井与岩相标定数据均来自公开数据集 **FORCE 2020**：

- **Zenodo 官方归档（CC-BY 4.0）**：`https://zenodo.org/records/4351156`（DOI: [`10.5281/zenodo.4351156`](https://doi.org/10.5281/zenodo.4351156)）
- **原始测井数据授权**：挪威政府 / Norwegian Offshore Directorate（原 NPD），遵循 **NOLD 2.0** 开放数据许可协议。
- **官方竞赛仓库**：[bolgebrygg/Force-2020-Machine-Learning-competition](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition)

本仓库自身代码采用 [MIT License](LICENSE) 开源。
