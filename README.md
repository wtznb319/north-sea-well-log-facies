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
| **阶段 0：项目搭台** | 搭建 Python 3.12 (`uv`) 环境、初始化仓库结构、接入并校验 FORCE 2020 官方数据集 | [x] 已完成（环境、骨架与真实测井数据就绪） |
| **阶段 1：数据质控与成图** | 读取真实 `.las` 文件，统计曲线缺失与岩相分布，绘制单井综合测井柱状图与交会图 | [ ] 待开始 |
| **阶段 2：岩石物理与连井对比** | 计算 $V_{sh}$ 与孔隙度，开展多井连井地层/砂体对比与储层非均质性分析 | [ ] 待开始 |
| **阶段 3：智能岩相识别与误差分析** | 按井交叉验证（GroupKFold），训练 RF/XGBoost，基于 SHAP 与地质原理解析误判 | [ ] 待开始 |
| **阶段 4：成果整理与开源发布** | 撰写类期刊格式研究报告、整理高清图件与答辩 PPT（可选上线 Streamlit 交互 Demo） | [ ] 待开始 |

> 详细学习节奏与技能对照见 [docs/roadmap.md](docs/roadmap.md)。

---

## 三、仓库结构

```text
north-sea-well-log-facies/
├── README.md                 # 项目主页：研究背景、路线图、复现指南与数据引用
├── LICENSE                   # 代码开源协议（MIT）
├── pyproject.toml            # Python 项目配置（Requires Python 3.12）
├── requirements.txt          # 依赖包清单
├── .python-version           # 固定 Python 版本 3.12
├── data/
│   ├── raw/                  # 原始 FORCE 2020 数据（不提交至 Git，由脚本自动下载）
│   └── processed/            # 清洗与特征工程后的中间数据（不提交至 Git）
├── notebooks/                # 分阶段分析与学习 Jupyter Notebook
├── src/                      # 可复用的 Python 模块
│   ├── __init__.py
│   └── download_data.py      # 从 Zenodo 官方源自动下载并解压 FORCE 2020 数据
├── figures/                  # 高清成果图件（可直接用于 README 与汇报 PPT）
└── docs/
    └── roadmap.md            # 分阶段科研与 Python 学习路线
```

---

## 四、快速开始（复现环境）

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

---

## 五、数据来源、授权与引用

本仓库**不包含**任何涉密数据，也不直接打包上传大体积原始 `.las` 文件。所有原始测井与岩相标定数据均来自公开科研数据集 **FORCE 2020**：

- **Zenodo 官方归档（CC-BY 4.0）**：`https://zenodo.org/records/4351156`（DOI: [`10.5281/zenodo.4351156`](https://doi.org/10.5281/zenodo.4351156)）
- **原始测井数据授权**：挪威政府 / Norwegian Offshore Directorate（原 NPD），遵循 **NOLD 2.0** 开放数据许可协议。
- **官方竞赛文档与代码仓库**：[bolgebrygg/Force-2020-Machine-Learning-competition](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition)

如使用本仓库的公开数据流程，请按上述 Zenodo DOI 与官方仓库同时标注引用。本仓库自身代码采用 [MIT License](LICENSE) 开源。
