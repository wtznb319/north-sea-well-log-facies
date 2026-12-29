# North Sea Well-Log Facies & Reservoir Evaluation

**基于挪威北海真实测井数据的岩相智能识别与储层精细评价**

本项目是一个面向油气勘探方向的开源研究仓库，基于公开的 **FORCE 2020** 挪威北海真实测井与人工岩相标定数据集，构建从**测井数据质控（QC）→ 经典岩石物理评价 → 多井连井地层/砂体对比 → 防数据泄露机器学习岩相识别与地质误差剖析**的完整可复现研究流程。

---

## 一、研究背景与目标

在油气勘探与储层评价中，岩相识别与物性评价是刻画沉积微相、预测优质储层“甜点”的基础工作。传统人工解释依赖专家经验且耗时较长，而直接套用“黑箱”机器学习模型往往忽略井间地质差异与数据泄露风险。

本项目旨在完成以下四个核心目标：

1. **规范化的测井数据质控与探索分析**：梳理原始 `.las` 文件的曲线覆盖率、缺失值分布、井径扩径与异常值特征。
2. **扎实的经典岩石物理分析**：绘制单井综合测井柱状图与交会图（中子-密度、自然伽马-声波等），计算泥质含量 $V_{sh}$、孔隙度 $\phi$ 等参数，总结典型岩性测井响应规律。
3. **多井连井对比与储层非均质性认识**：选取代表性井组开展连井地层/砂体对比，认识储层纵向叠置与横向展布特征。
4. **严谨的“地质 + AI”岩相识别与可解释性**：严格按**井（Well）**划分训练集与验证集（避免同井相邻采样点泄露），使用 Random Forest / XGBoost 建模，并结合 SHAP 与地质知识深入剖析薄互层、过渡岩性的误判原因。

---

## 二、项目推进路线图

| 阶段 | 核心内容 | 状态 |
| :--- | :--- | :--- |
| **阶段 0：项目搭台** | 搭建 Python 3.12 (`uv`) 环境、初始化仓库结构、接入并校验 FORCE 2020 官方数据集 | [x] 已完成 |
| **阶段 1：数据质控与成图** | 读取真实 `.las` 文件，统计曲线缺失与岩相分布，绘制单井综合测井柱状图与交会图 | [x] 已完成 |
| **阶段 2：岩石物理与连井对比** | 计算 $V_{sh}$ 与孔隙度，开展多井连井地层/砂体对比与储层非均质性分析 | [x] 已完成 |
| **阶段 3：智能岩相识别与误差分析** | 按井交叉验证（GroupKFold），训练 RF/XGBoost，基于 SHAP 与地质原理解析误判 | [x] 已完成 |
| **阶段 4：成果整理与开源发布** | 撰写类期刊格式研究报告、整理复试 PPT 提纲/高频问答及 Streamlit 交互 Demo | [x] 已完成 |

> - 完整类期刊格式研究报告：[docs/research_report.md](docs/research_report.md)  
> - 考研复试 PPT 蓝图、导师高频 12 问、简历 STAR 与套磁模板：[docs/interview_defense_guide.md](docs/interview_defense_guide.md)  
> - 详细分阶段学习与科研路线：[docs/roadmap.md](docs/roadmap.md)

---

## 三、核心阶段成果预览（阶段 1）

已完成 **118 口真实探井（1,431,383 条有效岩相标注采样点）** 的全量数据质控（QC）与经典测井成图：

- **严重类不均衡**：泥页岩（Shale）占 **61.3%**（877,043 点），砂岩占 **14.5%**，砂泥互层占 **12.6%**，而白云岩（0.17%）、硬石膏（0.13%）与结晶基底（0.01%）极罕见——后续建模必须使用**非对称地质惩罚矩阵 + Macro-F1**，而非单纯看 Accuracy。
- **典型工程质控发现**：`PEF`（光电吸收指数）有 **4.17%（36,857 点）大于 15 b/e**（最高达 383.13），主要受含**重晶石（Barite）钻井液**污染影响，而非真实地层岩性信号，阶段 2/3 需针对性清洗或截断。
- **示范井 `15/9-14` 深部目的层特征清晰**：2676–3576 m 完整揭露 Rogaland、Shetland（白垩/灰岩低伽马段）、Cromer Knoll、Viking（典型高伽马暗色泥岩盖层/烃源岩段）至 Vestland（主力砂岩/砂泥互层储层段）。

![FORCE 2020 测井数据集全局质控与特征概览](figures/01_dataset_qc_overview.png)

![15/9-14 井深部目的层综合测井柱状图放大](figures/02b_well_15_9_14_reservoir_zoom.png)

![FORCE 2020 主要岩相经典岩石物理三联交会图](figures/03_petrophysical_crossplots.png)

### 核心阶段成果预览（阶段 2：岩石物理与 Block 15/9 五井连井对比）

- **传统截止值的“碳酸盐岩陷阱”定量实证（`15/9-14`, 2350–3576 m）**：仅用 `Vsh ≤ 0.40 & φe ≥ 0.10` 识别纯砂岩时，召回率虽达 **90.4%**，但精确率仅 **33.8%**，其中 **21.6%** 的假阳性直接来自 **`SHETLAND GP.` 低伽马灰岩/白垩岩段**（仅灰岩就误判 861 点）——直接凸显阶段 3 机器学习多曲线联合判别的必要性。
- **古新世 Heimdal 海底扇侧向尖灭（`ROGALAND GP.`）**：沿 31.1 km 剖面（`15/9-14 → 15/9-17`），净砂厚由 `104.7 m` 减薄至 `20.1 m`（`15/9-23`），在 **`15/9-15` 尖灭至 `0 m`**，向北东又在 `15/9-13`（`96.7 m`）与 `15/9-17`（`95.3 m`）厚层发育。
- **生储盖组合与构造抬升**：上覆 `VIKING GP.`（Draupne 组暗色泥岩）全区连续覆盖；下伏中侏罗统 `VESTLAND GP.` 在 `15/9-14` 最厚（净砂 `185.3 m`，N/G **53.4%**），在 `15/9-15` **受不整合剥蚀缺失**（直接下伏三叠系 `HEGRE GP.`）；`VIKING GP.` 现今埋深由 `3176 m` 抬升至 `2712 m`（**构造高差约 464 m**）。
- **井径扩径质控亮点**：`15/9-15` 在 `SHETLAND GP.` 与 `ROGALAND GP.` 扩径占比分别达 **52.6%** 和 **27.7%**，其余 4 口邻井几乎无扩径。

![15/9-14 单井岩石物理评价与传统截止值陷阱](figures/04_well_15_9_14_petrophysics.png)

![Block 15/9 五井连井地层与砂体对比剖面](figures/05_well_correlation_block_15_9.png)

![Block 15/9 主力地层岩石物理特征与储层非均质性定量评价](figures/06_block_15_9_heterogeneity.png)

### 核心阶段成果预览（阶段 3：地质 + AI 岩相识别、SHAP 与盲井误差剖析）

- **数据泄露幻觉定量警示**：同井随机 5 折交叉验证在相同模型下得到 Accuracy **87.8%**、Macro-F1 **80.6%**、惩罚代价 **0.319**；而严格按井分组盲测（`StratifiedGroupKFold`）真实泛化性能为 Accuracy **76.0%**、Macro-F1 **48.6%**、惩罚代价 **0.609**——随机划分凭空制造了 **Accuracy +11.8%、Macro-F1 +32.0%** 的虚高幻觉！
- **全量 118 口井（1,431,383 点）5 折盲井模型对比**（FORCE 官方惩罚代价 ↓ 越低越好）：

| 模型 | Accuracy | Weighted-F1 | Sandstone-F1 | Macro-F1 (12类) | FORCE 平均惩罚代价 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Raw Logs) | 71.2% | 65.2% | 58.5% | 34.7% | 0.794 |
| Random Forest (Raw Logs) | 73.9% | 70.5% | 72.1% | 41.4% | 0.686 |
| XGBoost (Raw Point Logs) | 73.6% | 70.9% | 72.9% | 37.5% | 0.683 |
| **XGBoost (+Geo Context)** | **75.7%** | **73.7%** | **76.0%** | **47.7%** | **0.618** |

- **100% 盲井 `15/9-14` 正面击败传统截止值陷阱（2350–3576 m 纯砂岩识别）**：
  - 阶段 2 传统截止值（`Vsh≤0.40 & φe≥0.10`）：精确率 **34.2%**、F1 **49.6%**，且 `SHETLAND GP.` 灰岩/白垩岩假阳性 **1,106 点（21.94%）**；
  - 阶段 3 盲井 XGBoost（+地质上下文）：精确率跃升至 **73.8%（+39.6 pts）**、F1 **79.3%（+29.7 pts）**，`SHETLAND GP.` 假阳性降至 **0 点（0.00%）**！
- **误差剖析与 SHAP 科学性**：`砂泥互层 ↔ 泥页岩` 与 `砂岩 → 泥页岩` 三类过渡带误判合计贡献 **51.8%** 的总惩罚代价（源于薄互层测井垂向平均效应）；极罕见**结晶基底**仅见于 1 口井（141 点），盲测召回率为 0%。精确 TreeSHAP 验证：判别砂岩主要依赖 **`GROUP_CODE`、`ND_CROSSOVER`、`CALI` 与 `GR`**，判别灰岩主要依赖 **`GROUP_CODE`、`Z_LOC`、`DTC_roll11_std` 与 `DTC`**，高度契合岩石物理机理（注：全局 Top 1 为 `GROUP_CODE` 亦部分源于石盐/硬石膏/凝灰岩等特殊岩相受特定地层群约束）。

![防数据泄露验证与 118 口井 5 折盲井模型对比](figures/07_model_benchmark_and_leakage.png)

![XGBoost 盲测混淆矩阵与 Top 10 惩罚代价误差对](figures/08_confusion_and_penalty_matrix.png)

![盲井 XGBoost 模型 TreeSHAP 岩石物理可解释性分析](figures/09_shap_feature_importance.png)

![示范井 15/9-14 盲井诊断审计](figures/10_blind_well_15_9_14_error_audit.png)

---

## 四、仓库结构

```text
north-sea-well-log-facies/
├── README.md                 # 项目主页：研究背景、路线图、成果图展示与复现指南
├── LICENSE                   # 代码开源协议（MIT）
├── pyproject.toml            # Python 项目配置（Requires Python 3.12）
├── requirements.txt          # 依赖包清单
├── .python-version           # 固定 Python 版本 3.12
├── data/
│   ├── raw/                  # 原始 FORCE 2020 数据（不提交至 Git，由脚本自动下载）
│   └── processed/            # 清洗缓存（well_summary.csv / all_wells_labeled.pkl，不提交至 Git）
├── app.py                    # Streamlit 纯 Python 交互式测井与盲井诊断工作台
├── notebooks/
│   ├── 01_data_qc_and_eda.ipynb              # 阶段 1：全局 QC、岩相分布、单井图与交会图分析
│   ├── 02_petrophysics_and_correlation.ipynb # 阶段 2：岩石物理评价与 Block 15/9 五井连井对比
│   └── 03_ml_facies_and_error.ipynb          # 阶段 3：防泄露盲井 ML、SHAP 解释与误差剖析
├── src/
│   ├── __init__.py
│   ├── config.py             # 路径、岩相配色字典、QC 阈值与 Matplotlib 样式
│   ├── data_loader.py        # LAS 解析、NPD 地层挂载、惩罚矩阵读取与缓存构建
│   ├── petrophysics.py       # 曲线异常值清洗、Vsh、孔隙度与有效储层截止值评价
│   ├── modeling.py           # 地质特征工程、防泄露盲井 CV（自动 CUDA/CPU）、TreeSHAP
│   ├── plotting.py           # 出版级 QC、单井、交会图、连井、模型评估与盲井诊断图
│   └── download_data.py      # 从 Zenodo 官方源自动下载并解压 FORCE 2020 数据
├── figures/                  # 11 张 300 DPI 高清科研成图（01 ~ 10）
│   ├── 01_dataset_qc_overview.png
│   ├── 02_well_15_9_14_composite_log.png
│   ├── 02b_well_15_9_14_reservoir_zoom.png
│   ├── 03_petrophysical_crossplots.png
│   ├── 04_well_15_9_14_petrophysics.png
│   ├── 05_well_correlation_block_15_9.png
│   ├── 06_block_15_9_heterogeneity.png
│   ├── 07_model_benchmark_and_leakage.png
│   ├── 08_confusion_and_penalty_matrix.png
│   ├── 09_shap_feature_importance.png
│   └── 10_blind_well_15_9_14_error_audit.png
└── docs/
    ├── roadmap.md                 # 分阶段科研与 Python 学习路线
    ├── research_report.md         # 类核心期刊格式完整研究报告（中英文摘要）
    └── interview_defense_guide.md # 考研复试 PPT 提纲、12 问问答、简历与套磁模板
```

---

## 五、快速开始（复现环境）

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 3.12 虚拟环境，避免系统多版本 Python 冲突。

### 1. 创建虚拟环境并安装依赖

```powershell
# 在项目根目录运行
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 注册 Jupyter 内核
.venv\Scripts\python.exe -m ipykernel install --user --name north-sea-facies --display-name "Python 3.12 (North Sea Facies)"
```

### 2. 下载官方 FORCE 2020 数据集

```powershell
# 下载全部 5 个官方文件（约 162 MB）并解压 .las 文件至 data/raw/las/
.venv\Scripts\python.exe src/download_data.py

# 若仅想先查看 Zenodo 元数据与文件清单
.venv\Scripts\python.exe src/download_data.py --metadata-only
```

> **提示（若自动下载触发 Zenodo HTTP 403 / 人机验证）**：请在浏览器打开官方页面 [`https://zenodo.org/records/4351156`](https://zenodo.org/records/4351156)，完成验证后手动将 5 个文件下载放到 `data/raw/` 目录，再运行本地解压命令：
>
> ```powershell
> .venv\Scripts\python.exe src/download_data.py --extract-only
> ```

### 3. 启动 JupyterLab

```powershell
.venv\Scripts\jupyter-lab.exe
```

在 Notebook 右上角选择内核 `Python 3.12 (North Sea Facies)` 即可运行。

### 4. 启动交互式网页 Demo（Streamlit）

```powershell
.venv\Scripts\streamlit.exe run app.py
```

浏览器将自动打开 4 标签页交互式测井工作台（支持切换井名、动态调节 $V_{sh}$ 与 $\phi_e$ 截止值、查看连井对比、盲井基准与 `15/9-14` 诊断）。

---

## 六、数据来源、授权与引用

本仓库**不包含**任何涉密数据，也不直接打包上传大体积原始 `.las` 文件。所有原始测井与岩相标定数据均来自公开科研数据集 **FORCE 2020**：

- **Zenodo 官方归档（CC-BY 4.0）**：`https://zenodo.org/records/4351156`（DOI: [`10.5281/zenodo.4351156`](https://doi.org/10.5281/zenodo.4351156)）
- **原始测井数据授权**：挪威政府 / Norwegian Offshore Directorate（原 NPD），遵循 **NOLD 2.0** 开放数据许可协议。
- **官方竞赛文档与代码仓库**：[bolgebrygg/Force-2020-Machine-Learning-competition](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition)

如使用本仓库的公开数据流程，请按上述 Zenodo DOI 与官方仓库同时标注引用。本仓库自身代码采用 [MIT License](LICENSE) 开源。
