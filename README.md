# North Sea Well-Log Facies & Reservoir Evaluation

**基于挪威北海真实测井数据的岩相智能识别与储层精细评价（V2.0 第一阶段科研严谨性整改进行中）**

> **⚠️ V2.0 科研严谨性整改声明（阶段 1）**
> 本仓库已通过 Git 标签 `v1.0` 完整保留初版代码、图件与实验结果。V2.0 第一阶段完成了实验控制统一、信息泄露排查修复、统计口径统一、厚度（累计测深井段长度 MD）积分升级与自动化测试（详阅 [docs/v2_audit_report.md](docs/v2_audit_report.md) 与 [CHANGELOG.md](CHANGELOG.md)）。
> - **未重新运行受控实验前，下文保留的所有数值均明确标注为 V1.0 历史基线结果，未编造任何新的 V2.0 指标。**
> - **V1.0 中“特征工程使 XGBoost Macro-F1 提升 +10.2 个百分点”等结论因超参数不一致（`160` vs `200` 棵树）、滑窗跨越未标注缺测区间与全局地层编码问题，现标记为待 V2.0 受控重跑验证。**
> - **适用范围声明**：本项目特征工程采用单井完整曲线分位数统计与中心对称滑窗，属于**完整测井资料条件下的离线解释**，不等同于随钻实时预测（LWD/MWD）。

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
| **阶段 4：成果整理与开源发布** | 撰写类期刊格式研究报告并构建 Streamlit 纯 Python 交互工作台 | [x] 已完成 |

> 完整类期刊格式研究报告：[docs/research_report.md](docs/research_report.md)

---

## 三、核心阶段成果预览（阶段 1）

已完成 **118 口真实探井（1,431,383 条有效岩相标注采样点）** 的全量数据质控（QC）与经典测井成图：

- **严重类不均衡**：泥页岩（Shale）占 **61.3%**（877,043 点），砂岩占 **14.5%**，砂泥互层占 **12.6%**，而白云岩（0.17%）、硬石膏（0.13%）与结晶基底（0.01%）极罕见——后续建模必须使用**非对称地质惩罚矩阵 + Macro-F1**，而非单纯看 Accuracy。
- **典型工程质控发现**：`PEF`（光电吸收指数）有 **4.17%（36,857 点）大于 15 b/e**（最高达 383.13），**可能受到井眼环境或钻井液（如潜在重晶石加重泥浆体系）影响**，具体成因尚需结合钻井液记录与完井资料进一步验证；阶段 2/3 对超出物理合理边界的异常值预先置为缺失值清洗。
- **示范井 `15/9-14` 深部目的层特征清晰**：2676–3576 m 完整揭露 Rogaland、Shetland（白垩/灰岩低伽马段）、Cromer Knoll、Viking（典型高伽马暗色泥岩盖层/烃源岩段）至 Vestland（主力砂岩/砂泥互层储层段）。

![FORCE 2020 测井数据集全局质控与特征概览](figures/01_dataset_qc_overview.png)

![15/9-14 井深部目的层综合测井柱状图放大](figures/02b_well_15_9_14_reservoir_zoom.png)

![FORCE 2020 主要岩相经典岩石物理三联交会图](figures/03_petrophysical_crossplots.png)

### 核心阶段成果预览（阶段 2：岩石物理与 Block 15/9 五井连井对比 — *V1.0 历史基线，待 V2.0 重跑核验*）

- **任务边界澄清与“碳酸盐岩陷阱”定量审计（`15/9-14`, 2350–3576 m）**：`Vsh ≤ 0.40 & φe ≥ 0.10` 属于**候选储层物性筛选条件**，不能直接等同于纯砂岩岩性分类标准；下文指标系将其误作纯砂岩代理指标时的局限性审计。*(V1 口径差异说明：`notebooks/02` 对全井段 22,875 行计算 `GR P5/P95` 得到 5,117 点 / 精确率 33.8% / `SHETLAND` 1,107 点；`src/modeling.py` 对有标签 20,336 行计算得到 5,042 点 / 精确率 34.2% / `SHETLAND` 1,106 点，其中灰岩 `70000` 为 862 点、白垩岩 `70032` 为 160 点、泥灰岩 `80000` 为 84 点、纯碳酸盐岩合计 1,022 点；且 V1 默认 `phi_sh` 曾参考真实泥岩标签，V2.0 已修复。)*
- **古新世 Heimdal 海底扇侧向尖灭（`ROGALAND GP.`，V1 固定步长 MD 估算）**：沿 31.1 km 剖面（`15/9-14 → 15/9-17`），砂岩累计测深井段长度（非地层真厚度 TST）由 `104.7 m` 减薄至 `20.1 m`（`15/9-23`），在 **`15/9-15` 为 `0 m`**，向北东又在 `15/9-13`（`96.7 m`）与 `15/9-17`（`95.3 m`）厚层发育。
- **生储盖组合与现今测深起伏**：上覆 `VIKING GP.`（Draupne 组暗色泥岩）全区连续覆盖；下伏中侏罗统 `VESTLAND GP.` 在 `15/9-14` V1 估算砂岩累计井段长度 `185.3 m`（标注口径占比 **53.4%**），在 `15/9-15` **受不整合剥蚀缺失**（直接下伏三叠系 `HEGRE GP.`）；`VIKING GP.` 现今测深埋深（MD）由 `3176 m` 抬升至 `2712 m`（高差约 **464 m**）。
- **井径扩径质控亮点**：`15/9-15` 在 `SHETLAND GP.` 与 `ROGALAND GP.` 扩径占比分别达 **52.6%** 和 **27.7%**，其余 4 口邻井几乎无扩径。

![15/9-14 单井岩石物理评价与传统截止值陷阱](figures/04_well_15_9_14_petrophysics.png)

![Block 15/9 五井连井地层与砂体对比剖面](figures/05_well_correlation_block_15_9.png)

![Block 15/9 主力地层岩石物理特征与储层非均质性定量评价](figures/06_block_15_9_heterogeneity.png)

### 核心阶段成果预览（阶段 3：地质 + AI 岩相识别、SHAP 与盲井误差剖析 — *V1.0 历史基线，待 V2.0 受控重跑验证*）

- **数据泄露幻觉定量警示（V1.0 历史结果）**：同井随机 5 折交叉验证在相同模型下得到 Accuracy **87.8%**、Macro-F1 **80.6%**、惩罚代价 **0.319**；而严格按井分组盲测（`StratifiedGroupKFold`）真实泛化性能为 Accuracy **76.0%**、Macro-F1 **48.6%**、惩罚代价 **0.609**——随机划分凭空制造了 **Accuracy +11.8 个百分点、Macro-F1 +32.0 个百分点** 的虚高幻觉！
- **全量 118 口井（1,431,383 点）5 折盲井模型对比（V1.0 历史基线，注意：`XGBoost Raw` 为 `n_estimators=160`，`XGBoost +Geo` 为 `n_estimators=200`，且特征数为 28 维而非 V1 文本误写的 27 维；待 V2.0 统一超参数重跑验证）**：

| 模型 | Accuracy | Weighted-F1 | Sandstone-F1 | Macro-F1 (12类) | FORCE 平均惩罚代价 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Raw Logs) | 71.2% | 65.2% | 58.5% | 34.7% | 0.794 |
| Random Forest (Raw Logs) | 73.9% | 70.5% | 72.1% | 41.4% | 0.686 |
| XGBoost (Raw Point Logs, V1: 160 trees) | 73.6% | 70.9% | 72.9% | 37.5% | 0.683 |
| **XGBoost (+Geo Context, V1: 200 trees)** | **75.7%** | **73.7%** | **76.0%** | **47.7%** | **0.618** |

- **`15/9-14` 盲井对比（2350–3576 m，V1.0 历史基线，待 V2.0 受控重跑验证）**：
  - 传统物性截止值（作纯砂岩代理指标审计）：精确率 **34.2%**、F1 **49.6%**，`SHETLAND GP.` 真实非砂岩误判 **1,106 点**（占预测阳性 **21.94%**，其中灰岩 `862`、白垩岩 `160`、泥灰岩 `84`，纯碳酸盐岩 `1,022` 点）；
  - 盲井 XGBoost（纯砂岩岩性分类，V1 缓存）：精确率 **73.8%（+39.6 个百分点）**、F1 **79.3%（+29.7 个百分点）**，`SHETLAND GP.` 真实非砂岩误判 **0 点（占预测阳性 0.00%）**。
- **误差剖析与 SHAP 解释边界**：`砂泥互层 ↔ 泥页岩` 与 `砂岩 → 泥页岩` 三类过渡带误判合计贡献 **51.8%** 的总惩罚代价（源于薄互层测井垂向平均效应，V1.0 历史结果）；极罕见**结晶基底**仅见于 1 口井（141 点），盲测召回率为 0%。**TreeSHAP 范围说明**：当前展示的 SHAP 仅基于包含 `15/9-14` 的**单个验证折分层抽样**（每类最多 280 点，合计 2,500 点），在五折自然分布 SHAP 尚未完成前，**不得将其表述为全部 118 口井自然分布的全局解释**。该抽样结果提示 `GROUP_CODE`、`ND_CROSSOVER`、`CALI`/`GR` 与 `DTC`/`DTC_roll11_std` 等特征具有较高局部贡献度（注：V1 历史模型，待 V2 受控重跑验证）。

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
│   ├── config.py             # 路径、官方岩相编码常量、集中实验超参数与 Matplotlib 样式
│   ├── evaluation.py         # V2.0 统一评价函数与 SHETLAND 真实非砂岩假阳性细拆审计
│   ├── data_loader.py        # LAS 解析、NPD 地层挂载、惩罚矩阵读取与缓存构建
│   ├── petrophysics.py       # 曲线清洗、无标签 phi_sh、候选储层筛选与缺测感知 MD 长度积分
│   ├── modeling.py           # 分段滑窗、折内编码、五折井划分持久化、受控盲井 CV 与 TreeSHAP
│   ├── plotting.py           # 出版级 QC、单井、交会图、连井、模型评估与盲井诊断图
│   └── download_data.py      # 从 Zenodo 官方源自动下载并解压 FORCE 2020 数据
├── tests/
│   └── test_v2_rigor.py      # V2.0 科研严谨性自动化测试（9 项核心测试）
├── CHANGELOG.md              # 中文版本修改日志（v1.0 → v2.0-stage1）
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
├── docs/
    ├── research_report.md         # 类核心期刊格式研究报告（V1.0 历史结果与 V2 整改声明）
    ├── v2_audit_report.md         # V2.0 科研严谨性整改与审计报告
    └── v2_1_patch_report.md       # V2.1 正式训练前补丁报告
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
