# 基于测井数据质控、岩石物理评价与防泄露机器学习的挪威北海岩相智能识别研究

> **⚠️ V2.0 科研严谨性整改状态说明（第一阶段）**
> 本文保留了 **V1.0 基线（Git tag `v1.0`）** 实际运行得到的全部历史实验数据，**未编造任何新的 V2.0 实验指标**。经 V2.0 科研审计（详见 [docs/v2_audit_report.md](v2_audit_report.md)），以下问题已定位并在代码中完成修复，但**相关数值结论在重新运行 V2.0 受控实验前均标记为“待重新验证”**：
> 1. **超参数混杂**：V1 中 `XGBoost (Raw)` 使用 `n_estimators=160`、`XGBoost (+Geo Context)` 使用 `n_estimators=200`，因此“特征工程使 Macro-F1 提升 +10.2 个百分点、惩罚代价降低 9.5%”的结论**暂撤回为待重新验证**；且实际特征总数为 **28 维**（原文误写 27 维）。
> 2. **任务边界分离**：`Vsh ≤ 0.40` 且 `φe ≥ 0.10` 属于**候选储层物性筛选条件**，不能等同于纯砂岩岩性分类标准；文中对比案例已修正为“传统物性截止值作纯砂岩代理指标的局限性审计”。
> 3. **SHETLAND 假阳性与口径细拆**：`15/9-14` `SHETLAND GP.` 中被 V1 截止值命中的 `1,106` 点实际由 **灰岩 `862` + 白垩岩 `160` + 泥灰岩 `84`** 组成（纯碳酸盐岩 `1,022` 点），并非全部为灰岩；且 V1 代码未显式核验 `LITHOLOGY_CODE != 30000`。
> 4. **潜在泄露与缺测滑窗**：V1 存在（a）滑窗在已剔除未标注行的序列上运行，55/118 口井跨越 `>0.5 m` 缺测区间（最大 `269.344 m`）；（b）`GROUP_CODE` 全局编码；（c）`compute_porosities` 默认使用真实泥岩标签估计 `phi_sh`。
> 5. **厚度与应用场景边界**：文中所有由固定步长 `0.152 m` 估算的厚度实为**累计测深井段长度（MD）**，在缺乏井斜与地层倾角数据时不得称为“地层真厚度（TST）”；且本项目属于**完整测井资料条件下的离线解释**，不可与随钻实时预测（LWD/MWD）混为一谈。
> 6. **单位修正**：全文涉及百分比差值之处均已由 `%` 修正为 **`个百分点`**（pp）。

**Lithofacies Identification and Reservoir Evaluation in the Norwegian North Sea Using Well-Log Quality Control, Classic Petrophysics, and Leakage-Free Machine Learning**

---

**作者**：wtznb319（资源勘查工程 · 油气勘探方向）  
**数据来源**：FORCE 2020 挪威北海公开测井数据集（DOI: `10.5281/zenodo.4351156`）  
**开源仓库**：`north-sea-well-log-facies`（Python 3.12 · MIT License）

---

## 摘要

岩相精确识别与储层非均质性表征是含油气盆地勘探评价和优质“甜点”预测的核心基础。针对传统经验截止值法在混合岩性剖面中易产生假阳性误判、以及现有测井人工智能研究中普遍存在同井随机划分数据泄露等问题，本文基于挪威北海 **FORCE 2020 公开测井数据集（118 口真实探井、1,431,383 条人工标定采样点）**，构建了“**测井质控（QC）→ 经典岩石物理评价 → 多井连井地层/砂体对比 → 防数据泄露机器学习识别 → TreeSHAP 可解释性与盲井误差审计**”的完整可复现研究流程。研究表明：

1. **数据质控与类不均衡特征**：`GR`、`RDEP`、`RHOB`、`NPHI`、`DTC`、`CALI` 井覆盖率达 100%，但 `PEF` 存在 **4.17%（36,857 点）大于 15 b/e** 的异常高值（最高达 383.13），**可能受到井眼环境或钻井液（如潜在重晶石加重泥浆体系）影响**，具体成因尚需结合钻井液记录与完井资料进一步验证；全区岩相极度不均衡，泥页岩占比 **61.3%**，结晶基底仅见于 1 口井（0.01%）。
2. **Block 15/9 储层非均质性与传统方法局限（V1.0 历史基线）**：沿 31.1 km 五井连井剖面（`15/9-14 → 15/9-17`），古新世 `ROGALAND GP.`（Heimdal 海底扇）纯砂岩累计测深井段长度（MD，V1 固定步长估算，非地层真厚度 TST）由 `104.7 m` 变化至 `15/9-15` 的 **`0 m`** 后再次发育；中侏罗统 `VESTLAND GP.` 在 `15/9-15` 受不整合剥蚀缺失，且 `VIKING GP.` 现今测深埋深向北东抬升约 **464 m**。传统候选储层物性截止值（`Vsh ≤ 0.40` 且 `φe ≥ 0.10`）若误作纯砂岩代理指标，在示范井 `15/9-14` 深部段（2350–3576 m）召回率虽达 90.1%，但精确率仅 **34.2%**，圈定 `5,042` 点中有 **`1,106` 点（占预测阳性 21.94%）** 为 `SHETLAND GP.` 低伽马真实非砂岩（灰岩 `862`、白垩岩 `160`、泥灰岩 `84`，纯碳酸盐岩 `1,022` 点）。
3. **防泄露盲井建模与地质误差剖析（V1.0 历史基线，待 V2.0 受控重跑验证）**：同井随机 5 折交叉验证相比严格按井分组盲测（`StratifiedGroupKFold`）制造了 **Accuracy +11.8 个百分点、Macro-F1 +32.0 个百分点** 的虚高幻觉。引入中子-密度交会值、深中电阻率差、井内归一化伽马及按井分组滑动窗口上下文特征（实际 **28 维**）后，V1 中 XGBoost 在全量 118 口井 5 折盲测中 Macro-F1 由 **37.5%** 变为 **47.7%（+10.2 个百分点，因树数量 `160` vs `200` 不一致，待 V2.0 受控重跑验证）**，FORCE 官方平均惩罚代价由 **0.683** 降至 **0.618（相对 -9.5%，待重新验证）**。在完全留出的 `15/9-14` V1 盲井测试中，纯砂岩识别精确率为 **73.8%（F1 79.3%）**，`SHETLAND GP.` 真实非砂岩误判为 **0 点（占预测阳性 0.00%）**。TreeSHAP 显示模型判别砂岩与灰岩的重要特征符合岩石物理响应规律；剩余总惩罚代价的 **51.8%** 集中于 `砂泥互层 ↔ 泥页岩` 与 `砂岩 → 泥页岩` 等薄互层过渡误判。

**关键词**：挪威北海；测井岩相识别；岩石物理评价；连井对比；防数据泄露；XGBoost；TreeSHAP

---

## Abstract

*Abstract Note (V2.0 Audit Status)*: Quantitative metrics below reflect the preserved **V1.0 baseline** (Git tag `v1.0`) pending controlled V2.0 re-execution; no new V2 metrics have been fabricated. Specifically, the V1 ablation comparing Raw-log XGBoost (`n_estimators=160`) vs. Geo-context XGBoost (`n_estimators=200`, actual feature count **28**, not 27) is marked *pending re-verification*. The cutoff (`Vsh ≤ 0.40, φe ≥ 0.10`) is explicitly reframed as a *candidate-reservoir petrophysical screening rule* audited as a sandstone proxy, and all interval lengths are cumulative **measured-depth (MD)** lengths (not true stratigraphic thickness).

Accurate lithofacies identification and reservoir heterogeneity characterization underpin hydrocarbon exploration and sweet-spot prediction. Addressing two common pitfalls—false-positive carbonate flags in deterministic clastic cutoffs and intra-well data leakage in random train/test splits—we establish an end-to-end, reproducible workflow on the public **FORCE 2020 Norwegian North Sea dataset (118 wells, 1,431,383 hand-crafted labeled depth samples)** for **offline full-well interpretation**. Quality control identifies **36,857 PEF readings (4.17%) exceeding 15 b/e** (max 383.13), **potentially affected by borehole environment or drilling mud** (exact cause requires mud-log verification), alongside extreme class imbalance (Shale 61.3% vs. Basement 0.01% in a single well). Across a 31.1 km five-well correlation transect in Block 15/9, the Paleocene Heimdal submarine fan (`ROGALAND GP.`) decreases laterally from 104.7 m cumulative MD sandstone length to **0 m at well `15/9-15`**, while the Middle Jurassic `VESTLAND GP.` is eroded beneath an unconformity and `VIKING GP.` rises in present-day MD by **~464 m** toward the northeast. On `15/9-14`, deterministic candidate-reservoir cutoffs (`Vsh ≤ 0.40, φe ≥ 0.10`) used as a pure-sandstone proxy yield **34.2% precision** (5,042 flagged points), with **1,106 true non-sandstone misclassifications (21.94% of predicted positives)** inside `SHETLAND GP.` (862 limestone, 160 chalk, 84 marl; 1,022 pure carbonates). V1 controlled leakage experiments show that naive random 5-fold splitting inflates **Accuracy by +11.8 percentage points** and **Macro-F1 by +32.0 percentage points** relative to strict well-grouped blind validation (`StratifiedGroupKFold`). Engineering 18 petrophysical and vertical-context features (28 total) yielded V1 blind XGBoost **Macro-F1 47.7% vs. 37.5%** and FORCE penalty cost **0.618 vs. 0.683** (*pending controlled V2.0 re-run with unified hyperparameters and gap-safe rolling windows*). On V1 blind well `15/9-14`, sandstone precision reached **73.8% (F1 79.3%)** with **0 true non-sandstone false positives in `SHETLAND GP.`** Exact TreeSHAP on a **single validation-fold stratified subsample** (not full 118-well natural-distribution global SHAP) highlights sandstone (`ND_CROSSOVER`, `GR`) and limestone (`DTC`, `DTC_roll11_std`) drivers, while **51.8%** of total penalty cost arises from gradational sand/shale transition beds.

**Keywords**: Norwegian North Sea; Well-log lithofacies; Petrophysics; Stratigraphic correlation; Leakage-free validation; XGBoost; TreeSHAP

---

## 1. 引言

在常规与非常规油气勘探阶段，地球物理测井数据因其纵向分辨率高、连续性强、覆盖面广，是识别沉积岩相、划分有效储层、开展多井连井对比的核心资料。传统岩相解释主要依赖资深地质师结合自然伽马（GR）、密度（RHOB）、中子（NPHI）、声波时差（DTC）与电阻率（RDEP/RMED）交会图和截止值开展人工判断，工作周期长且在过渡岩性段主观性较强。

近年来，以随机森林、梯度提升树（XGBoost/LightGBM）和深度学习为代表的数据驱动方法被广泛引入测井岩相识别领域。然而，在实际科研与工程应用中仍普遍存在三类突出问题：

1. **忽略测井工程质控与环境干扰**：直接将未清洗的异常高值 `PEF` 尖峰或井径严重扩径段输入模型，易引发伪相关；
2. **验证策略存在严重同井数据泄露**：常规测井采样步长仅为 `0.152 m`（0.5 ft），若采用 `train_test_split` 随机打乱采样点划分训练集与测试集，相邻深度点的强自相关性将导致准确率严重虚高，无法反映未知探井的真实泛化能力；
3. **重指标轻机理，缺乏地质误差闭环**：只追求单一整体准确率（Accuracy），忽视泥页岩占绝对多数造成的类别不均衡以及误判不同岩性对储层评价的差异化代价，更缺少与传统岩石物理评价和典型误判层段的对比解剖。

针对上述问题，本研究依托挪威政府公开的 **FORCE 2020** 真实测井数据集，打造了一套严格可复现、兼顾经典石油地质基本功与可解释人工智能的研究范例。

---

## 2. 研究区数据概况与测井质控（QC）

### 2.1 数据集与分层元数据

原始资料源自 Zenodo 官方归档记录（`10.5281/zenodo.4351156`，CC-BY 4.0 协议；原始测井遵循 NOLD 2.0 协议），共包含挪威海/北海 **118 口真实探井 `.las` 文件**（采样间距约 `0.152 m`），配套 NPD 官方群级（`NPD_Lithostratigraphy_groups_all_wells.xlsx`）与组/段级地层分层表、套管鞋深度表及 12×12 官方非对称岩相惩罚矩阵。全区经 `lasio` 统一解析后，共计获得 **1,431,383 条带资深地质师人工标定岩相的有效采样点**。

### 2.2 曲线覆盖率与工程质控发现

![FORCE 2020 测井数据集全局质控与特征概览](../figures/01_dataset_qc_overview.png)

表 1 总结了核心测井曲线的井级覆盖率、有效采样点覆盖率与超出物理合理范围的比例：

| 曲线 | 含曲线井数 | 井覆盖率 (%) | 有效采样点覆盖率 (%) | 物理合理范围 | 超界占比 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GR` | 118 | 100.00 | 99.88 | [0, 300] API | 0.077 |
| `RDEP` | 118 | 100.00 | 99.20 | [0.05, 10000] ohm·m | 0.001 |
| `RMED` | 117 | 99.15 | 96.52 | [0.05, 10000] ohm·m | 0.001 |
| `RHOB` | 118 | 100.00 | 86.84 | [1.0, 3.2] g/cm³ | 0.005 |
| `NPHI` | 118 | 100.00 | 67.56 | [-0.15, 0.85] v/v | 0.216 |
| `DTC` | 118 | 100.00 | 93.92 | [30, 220] μs/ft | 0.012 |
| `CALI` | 118 | 100.00 | 93.18 | [4, 30] in | 0.066 |
| `PEF` | 88 | 74.58 | 61.93 | [0.5, 15] b/e | **4.174** |

质控分析揭示两项关键特征：

- **异常高值 `PEF` 伪影**：886,447 个有效 `PEF` 采样点中，有 **36,857 点（4.17%）大于 15 b/e**（99 分位数达 `37.73`，最大值高达 `383.13`），**可能受到井眼环境或钻井液（如潜在重晶石加重泥浆体系）影响，具体成因尚需结合钻井液记录与完井资料进一步验证**；后续岩石物理交会图与机器学习建模均预先将其置为缺失值清洗。
- **极端岩相类不均衡**：12 类岩相中，**泥页岩（Shale）占 61.27%（877,043 点）**、砂岩占 14.51%（207,704 点）、砂泥互层占 12.63%（180,820 点）、灰岩占 4.86%（69,498 点）、泥灰岩占 2.87%（41,038 点）；其余罕见岩相如石盐（1.03%，仅 4 口井）、白垩岩（0.98%，15 口井）、煤层（0.33%）、白云岩（0.17%）、硬石膏（0.13%）与结晶基底（**0.01%，141 点，仅 1 口井**）样本极少。这决定了后续建模必须采用 **Macro-F1 与 FORCE 2020 官方非对称惩罚矩阵**进行评价。

### 2.3 典型单井特征与经典交会图响应

选取曲线完整性极高（`RHOB`/`NPHI` 覆盖率 100%、`DTC` 99.4%、涵盖 8 类岩相）且位于核心邻井群的 **`15/9-14` 井（98.8–3575.7 m）** 作为示范井。其深部目的层放大综合柱状图（图 2）清晰刻画了从古新世 `ROGALAND GP.` 到上白垩统 `SHETLAND GP.`（低伽马、高密度、低声波时差碳酸盐岩段）、`CROMER KNOLL GP.`、上侏罗统 `VIKING GP.`（高伽马暗色泥岩）直至中侏罗统 `VESTLAND GP.`（主力砂岩/砂泥互层）的完整沉积旋回。

![15/9-14 深部目的层综合测井柱状图放大](../figures/02b_well_15_9_14_reservoir_zoom.png)

三联岩石物理交会图（图 3）进一步验证了多曲线联合判别的必要性：`NPHI–RHOB` 交会图中砂岩沿石英骨架线展布，石盐因低密度、低中子聚成孤立团块；`PEF–RHOB` 借助石英（`1.81`）、白云石（`3.14`）与方解石（`5.08`）参考线显著区分碎屑岩与碳酸盐岩；然而，砂泥互层与纯砂岩、泥页岩在二维常规交会空间内仍存在明显过渡重叠。

![FORCE 2020 主要岩相经典岩石物理三联交会图](../figures/03_petrophysical_crossplots.png)

---

## 3. 经典岩石物理评价与 Block 15/9 储层非均质性

### 3.1 单井岩石物理参数计算与“碳酸盐岩陷阱”

依据碎屑岩常规测井评价流程，在 `src/petrophysics.py` 中对清洗后的曲线计算伽马指数 $I_{GR}$、Larionov 新生代/中生代非线性泥质含量 $V_{sh} = 0.083(2^{3.7 I_{GR}} - 1)$、石英骨架密度孔隙度 $\phi_D = (\rho_{ma} - RHOB)/(\rho_{ma} - \rho_f)$（$\rho_{ma}=2.65\,\text{g/cm}^3$）、Wyllie 声波孔隙度 $\phi_S$ 及泥质校正有效孔隙度 $\phi_e = \text{clip}(\phi_{ND} - V_{sh}\phi_{sh}, 0, 0.50)$。

![15/9-14 单井岩石物理评价与传统截止值陷阱](../figures/04_well_15_9_14_petrophysics.png)

图 4 定量暴露了经典碎屑岩截止值法（`Vsh ≤ 0.40 & φe ≥ 0.10`）在混合岩性剖面中的**系统性失效**：在 `15/9-14` 深部段（2350–3576 m），若将其直接用于圈定纯砂岩储层，虽然召回率高达 **90.1%**，但**精确率仅为 34.2%**（F1 仅 **49.6%**）——所圈定 5,042 个点中有 **1,106 点（21.94%）** 实际上是 **`SHETLAND GP.` 低伽马灰岩/白垩岩**。这一“碳酸盐岩陷阱”直接说明了仅依赖单维低伽马和视孔隙度截止值的局限性，为第 4 章引入多曲线智能识别提供了清晰的岩石物理动机。

### 3.2 Block 15/9 五井连井地层与砂体对比

选取 Block 15/9 沿西南—北东向展布的 5 口邻井（`15/9-14 → 15/9-23 → 15/9-15 → 15/9-13 → 15/9-17`，井间距依次为 `10.8 / 4.2 / 8.0 / 8.0 km`，剖面总长约 **31.1 km**），以全区稳定分布的上白垩统碳酸盐岩标志层 **`SHETLAND GP. Top`** 拉平建立连井对比剖面（图 5）。

![Block 15/9 五井连井地层与砂体对比剖面](../figures/05_well_correlation_block_15_9.png)

表 2 汇总了主力储层群与区域盖层的定量参数（*V1.0 历史基线：按有效标注点数 × 固定步长 `0.152 m` 估算，未计入缺测井段；实为累计测深井段长度 MD，缺乏井斜与地层倾角数据时不得称为地层真厚度 TST。V2.0 代码已升级为防重复、断缺测 MD 积分并同步计算标签覆盖率*）：

| 井名 | `ROGALAND` 净砂厚 / N/G | `ROGALAND` 砂岩平均 $\phi_e$ | `VIKING` 总厚 (m) | `VESTLAND` 净砂厚 / N/G | `VESTLAND` 砂岩平均 $\phi_e$ | 扩径突出层段 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `15/9-14` | 104.7 m / 28.4% | 0.283 | 50.0 | **185.3 m / 53.4%** | 0.170 | 无显著扩径 (0%) |
| `15/9-23` | 20.1 m / 8.9% | 0.228 | **149.0** | 32.7 m / 26.0% | 0.152 | 极轻微 (≤1%) |
| `15/9-15` | **0.0 m / 0.0%** | — | 69.9 | **缺失 (`HEGRE`)** | — | **SHETLAND 52.6% / ROGALAND 27.7%** |
| `15/9-13` | 96.7 m / 39.9% | **0.365** | 23.0 | 17.8 m / 3.6% | 0.165 | 无显著扩径 (0%) |
| `15/9-17` | 95.3 m / 33.7% | 0.280 | 2.9 | 55.6 m / 14.1% | 0.173 | 无显著扩径 (0%) |

![Block 15/9 主力地层岩石物理特征与储层非均质性定量评价](../figures/06_block_15_9_heterogeneity.png)

结合图 5 与图 6，总结出三项清晰区域地质认识：

1. **古新世海底扇强非均质性**：`ROGALAND GP.`（Heimdal 组深水浊积扇）砂体在 `15/9-14`、`15/9-13`、`15/9-17` 均厚层发育（95–105 m），高孔优质（平均 $\phi_e$ 0.28–0.365），却在 `15/9-23` 减薄至 20.1 m 并在 **`15/9-15` 彻底尖灭至 0 m**，典型体现浊积水道侧向迁移特征；
2. **区域生储盖配置与不整合剥蚀**：上覆 `VIKING GP.`（Draupne 组高伽马暗色泥岩）全区 5 口井连续分布，构成优质烃源岩与区域盖层；下伏中侏罗统 `VESTLAND GP.` 在西南 `15/9-14` 发育最厚（净砂 185.3 m），而在 **`15/9-15` 受区域不整合剥蚀完全缺失**，直接下伏三叠系 `HEGRE GP.`；
3. **现今构造起伏**：自西南 `15/9-14` 向北东 `15/9-17`，`VIKING GP.` 顶界现今埋深由 `3176 m` 抬升至 `2712 m`，构造高差约 **464 m**。

---

## 4. 防数据泄露智能岩相识别与可解释误差剖析

### 4.1 特征工程与防数据泄露验证设计

为还原地质师“既看当前点多曲线组合、又看上下岩层旋回背景”的综合解释逻辑，在 `src/modeling.py` 中基于清洗后的 10 维基础特征（`GR`, `log10(RDEP)`, `log10(RMED)`, `RHOB`, `NPHI`, `DTC`, `PEF`, `CALI`, `DEPTH_MD`, `Z_LOC`），额外构建 **18 维岩石物理与垂向地层上下文特征**（总计 **28 维**；注：V1 文档误写为 17+10=27 维）：

- **岩石物理交互与井内归一化（5 维）**：深中电阻率差 `LOG10_RDEP_RMED_DIFF`（泥浆侵入/渗透性代理）、中子-密度交会值 `ND_CROSSOVER`、视密度孔隙度 `PHI_D_APPROX`、井内 P5–P95 归一化 `GR_NORM_WELL`（削弱不同井测井仪器刻度漂移）及井内密度偏差 `RHOB_DEV_WELL`；
- **垂向滑动上下文（12 维，严格按井分组计算，绝不跨井越界）**：`GR/RHOB/NPHI/DTC/log10(RDEP)` 短窗（`window=11`，约 ±0.76 m）均值与标准差（捕捉层内韵律与过渡带震荡）、`GR` 中窗（`window=51`，约 ±3.8 m）均值与旋回趋势 `GR_TREND_51`；
- **地层先验（1 维）**：NPD 群级地层编码 `GROUP_CODE`。

所有正式评估严格采用 **`StratifiedGroupKFold(n_splits=5, groups=WELL)`**——每次验证集整井留出，训练阶段从未见过验证井的任何一个采样点。

### 4.2 数据泄露幻觉定量审计与 4 模型盲井基准

![防数据泄露验证与 118 口井 5 折盲井模型对比](../figures/07_model_benchmark_and_leakage.png)

表 3（V1.0 对照实验，等距 1/3 采样相同 XGBoost，待 V2.0 按分段滑窗+折内编码重跑核验）证实了随机划分的严重危害：同井随机 5 折相比严格按井盲测将 **Accuracy 虚高 +11.8 个百分点、Macro-F1 虚高 +32.0 个百分点**，并将平均惩罚代价人为压低近一半（`0.319` vs `0.609`）。

| 划分策略（相同 XGBoost 模型） | Accuracy | Weighted-F1 | Macro-F1 | Sandstone-F1 | FORCE 平均惩罚代价 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 随机 5 折（存在同井泄露） | 87.8% | 87.3% | 80.6% | 85.1% | 0.319 |
| **按井分组 5 折（严格盲井）** | **76.0%** | **74.1%** | **48.6%** | **76.3%** | **0.609** |

表 4 展示了 **全部 118 口井（1,431,383 条采样点）** 严格 5 折盲井交叉验证结果（XGBoost 启用 CUDA GPU 自动加速，全流程耗时 156.9 s）：

| 模型 | Accuracy | Weighted-F1 | Sandstone-F1 | Macro-F1 (12类) | FORCE 平均惩罚代价 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Raw Logs) | 71.2% | 65.2% | 58.5% | 34.7% | 0.794 |
| Random Forest (Raw Logs) | 73.9% | 70.5% | 72.1% | 41.4% | 0.686 |
| XGBoost (Raw Point Logs, V1: 160 trees) | 73.6% | 70.9% | 72.9% | 37.5% | 0.683 |
| **XGBoost (+Geo Context, V1: 200 trees)** | **75.7%** | **73.7%** | **76.0%** | **47.7%** | **0.618** |

引入岩石物理交互与垂向滑动上下文特征后，V1.0 历史基线中 XGBoost 的 **Macro-F1 为 47.7% vs 37.5%（差值 +10.2 个百分点）**、**Sandstone-F1 为 76.0% vs 72.9%（差值 +3.1 个百分点）**、**FORCE 平均惩罚代价为 0.618 vs 0.683（相对 -9.5%）**。*(重要声明：因 V1 中 Raw 为 `n_estimators=160` 而 Geo 为 `n_estimators=200`，且存在滑窗跨缺测段与全局 `GROUP_CODE` 编码问题，上述“提升幅度”现暂撤回并标记为**待 V2.0 受控重跑验证**。)*

### 4.3 混淆矩阵、惩罚代价分解与地质误差成因

![XGBoost 盲测混淆矩阵与 Top 10 惩罚代价误差对](../figures/08_confusion_and_penalty_matrix.png)

盲测归一化混淆矩阵（图 8a）显示：石盐（**99%**）、泥页岩（**91%**）、砂岩（**76%**）、灰岩（**62%**）、硬石膏（**60%**）和煤层（**57%**）具备稳健的跨井泛化能力；而**结晶基底（93000）仅见于 1 口井（141 点）**，在严格留井验证下召回率必然为 0%，清晰揭示了小样本特殊岩相的盲测边界。

图 8b 按总地质惩罚代价拆解发现，**前三名误判类型合计贡献 51.8% 的总惩罚代价**：

- `砂泥互层 → 泥页岩`：**27.8%**（103,589 点，单点权重 2.375）；
- `泥页岩 → 砂泥互层`：**12.5%**（46,547 点，单点权重 2.375）；
- `砂岩 → 泥页岩`：**11.5%**（29,029 点，单点权重 3.500）。

其核心地质与测井物理成因在于：**常规测井仪器（如中子、密度、声波）垂向探测分辨率有限（约 0.5–1.0 m），在薄互层砂泥过渡带存在显著“围岩平均效应”**，同时人工岩性划分在砂泥互层边界本身具有一定过渡主观性。

### 4.4 TreeSHAP 可解释性分析（范围声明）与 `15/9-14` 盲井对比

![盲井 XGBoost 模型 TreeSHAP 岩石物理可解释性分析](../figures/09_shap_feature_importance.png)

> **解释范围限制声明（V2.1）**：图 9 的 TreeSHAP 计算仅基于包含示范井 `15/9-14` 的**单个验证折**并采用**分层抽样（每类最多 280 点、合计 2,500 点）**。在完成全量五折自然分布 SHAP 前，**不得将其表述为全部 118 口井自然分布的全局解释结果**。

该单验证折分层抽样剖析（图 9，V1 缓存）提示以下局部特征贡献：

- **砂岩判别重要特征**：`GROUP_CODE`、**`ND_CROSSOVER`（中子-密度交会）**、`CALI`（渗透砂岩泥饼/井径响应）、`GR_roll51_mean`、`GR`；
- **灰岩判别重要特征**：`GROUP_CODE`、`Z_LOC`、**`DTC_roll11_std`（致密碳酸盐岩声波平稳度特征）**、`GR_NORM`、**`DTC`（快声波时差）**。

*(严谨说明：该抽样中排名靠前的 `GROUP_CODE` 亦可能源于石盐、硬石膏、凝灰岩等特殊岩相高度受控于特定地层群年代分布；若将模型迁移至缺少地层分层的新区预探井，应同步评估去除 `GROUP_CODE` 后的无先验基线性能。)*

![示范井 15/9-14 盲井诊断审计](../figures/10_blind_well_15_9_14_error_audit.png)

在训练阶段完全留出的 **`15/9-14` 盲井（2350–3576 m）** 上，与阶段 2 传统碎屑岩截止值法开展正面定量对比（表 5）：

| 评价对象（`15/9-14`，2350–3576 m，V1.0 缓存） | 阳性点数 | 精确率 (%) | 召回率 (%) | F1 (%) | `SHETLAND GP.` 真实非砂岩误判（占预测阳性） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 传统物性截止值（作纯砂岩代理指标审计：`Vsh≤0.40 & φe≥0.10`） | 5,042 | 34.2 | **90.1** | 49.6 | **1,106 点（21.94%：灰岩 862 + 白垩岩 160 + 泥灰岩 84）** |
| 盲井 XGBoost（纯砂岩岩性分类，V1 历史基线） | **2,227** | **73.8** | 85.8 | **79.3** | **0 点（0.00%）** |

V1.0 历史基线中，盲井 XGBoost 在几乎保持砂岩召回率的同时，将**精确率提高 +39.6 个百分点、F1 提高 +29.7 个百分点**，并将 `SHETLAND GP.` 真实非砂岩误判由 `1,106` 点降至 `0` 点（注：待 V2.0 受控重跑验证；且严禁将纯砂岩岩性分类准确率直接等同于有效储层评价准确率）。图 10 中 Track 6（正误热条）直观呈现碳酸盐岩段几乎全绿（`cost = 0`），而剩余橙色轻微误差主要集中于 `ROGALAND` 与 `VESTLAND` 内部砂泥薄互层过渡段。

---

## 5. 讨论：方法局限性与向国内含油气盆地迁移前景

### 5.1 本研究局限性

1. **缺乏实测岩心孔渗与试油数据刻度**：受公开数据集范围限制，阶段 2 孔隙度仍基于石英骨架经验公式计算，未完成“岩心刻度测井”的渗透率及含油饱和度精细建模；
2. **垂向上下文依赖单向对称滑窗且未接入地震约束**：常规测井受薄互层限制，未来引入成像测井（FMI）或三维地震属性约束可进一步降低过渡带误判；
3. **极端罕见岩相泛化受限**：如结晶基底（1 口井）等零样本/极少样本岩相仍需先验地质约束或迁移学习策略；
4. **`GROUP_CODE` 先验依赖**：在缺乏可靠层位标定的风险预探井中，需构建“无地层先验”和“弱层位约束”双模型协同评估；
5. **离线解释与厚度口径边界**：单井分位数统计及中心滑窗依赖完整测井资料，属于**离线解释**而非随钻实时预测（LWD/MWD）；同时缺乏井斜/方位与地层产状数据时，累计测深井段长度（MD）不能等同于地层真厚度（TST）。

### 5.2 向中国典型含油气盆地的迁移价值

本套开源工程流程可直接迁移至我国东部断陷盆地与中西部叠合盆地（如**渤海湾盆地济阳坳陷砂砾岩/页岩油、鄂尔多斯盆地致密砂岩气、准噶尔盆地风城组/芦草沟组页岩油**）的测井评价中：在数据层面只需将 `.las` 输入替换为对应区块脱敏常规曲线，即可快速完成质控（识别异常 `PEF` 及扩径段）、岩心-测井孔渗标定、连井相带对比与防泄露智能岩相识别；针对我国陆相湖盆**岩相变化更快、薄互层更发育**的特点，后续研究可进一步结合 **1D-CNN/BiLSTM 序列网络**及**井震联合储层预测**提升识别精度。

---

## 6. 结论

1. 建立了面向挪威北海 FORCE 2020 全量 118 口井（1,431,383 点）的标准化开源研究框架，涵盖数据质控、岩石物理评价、五井连井对比、防泄露盲井建模、精确 TreeSHAP 与交互式展示工作台（`app.py`）。
2. 揭示了 `PEF > 15 b/e` 的异常高值现象（4.17%，可能受井眼环境或钻井液影响，成因待进一步资料验证），并通过 Block 15/9 连井剖面刻画了古新世 Heimdal 海底扇测深砂岩发育差异、Draupne 暗色泥岩连续覆盖及中侏罗统不整合缺失特征。
3. *(V1.0 历史基线，待 V2.0 受控重跑验证)* 量化揭示了同井随机划分导致的 **Accuracy +11.8 个百分点、Macro-F1 +32.0 个百分点** 数据泄露幻觉；关于地质上下文特征工程的净提升幅度（V1 中为 Macro-F1 +10.2 个百分点、惩罚代价相对下降 9.5%），因超参数未统一（`160` vs `200` 棵树）及缺测滑窗/全局编码问题，待 V2.0 受控重跑后方可确认。
4. *(V1.0 历史基线，待 V2.0 受控重跑验证)* 在 `15/9-14` V1 盲井缓存上，纯砂岩分类 F1 为 **79.3%**（vs 物性截止值作代理指标审计的 **49.6%**），`SHETLAND GP.` 真实非砂岩误判为 **0 点**（vs V1 截止值代理 `1,106` 点：灰岩 `862` + 白垩岩 `160` + 泥灰岩 `84`）。

---

## 参考文献

1. Bormann, P., Aursand, P., Dilib, F., Dischington, P., Manral, S. (2020). *FORCE 2020 Well well log and lithofacies dataset for machine learning competition*. Zenodo. https://doi.org/10.5281/zenodo.4351156
2. Norwegian Offshore Directorate (formerly NPD). *Norwegian Open Licence for Public Data (NOLD 2.0) — Wellbore & Lithostratigraphy Data*.
3. Larionov, V. V. (1969). *Borehole Radiometry*. Nedra, Moscow.
4. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
5. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD*, 785–794.
6. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
