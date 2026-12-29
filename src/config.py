"""Project paths, lithology metadata, QC thresholds, and Matplotlib styling."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
LAS_DIR = RAW_DIR / "las"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"

GROUPS_XLSX = RAW_DIR / "NPD_Lithostratigraphy_groups_all_wells.xlsx"
FORMATIONS_XLSX = RAW_DIR / "NPD_Lithostratigraphy_member_formations_all_wells.xlsx"
CASING_XLSX = RAW_DIR / "NPD_Casing_depth_most_wells.xlsx"
SCORING_MATRIX_XLSX = RAW_DIR / "lithology scoring matrix cost function.xlsx"

CORE_CURVES: list[str] = ["GR", "RDEP", "RMED", "RHOB", "NPHI", "DTC", "PEF", "CALI"]
COVERAGE_CURVES: list[str] = [
    "GR",
    "RDEP",
    "RMED",
    "RHOB",
    "NPHI",
    "DTC",
    "CALI",
    "PEF",
    "BS",
    "SP",
    "DTS",
]
EXTENDED_CURVES: list[str] = [
    "DEPT",
    "DEPTH_MD",
    "X_LOC",
    "Y_LOC",
    "Z_LOC",
    "GR",
    "RDEP",
    "RMED",
    "RSHA",
    "RXO",
    "RHOB",
    "DRHO",
    "NPHI",
    "DTC",
    "DTS",
    "PEF",
    "CALI",
    "BS",
    "SP",
    "ROP",
    "MUDWEIGHT",
    "FORCE_2020_LITHOFACIES_LITHOLOGY",
    "FORCE_2020_LITHOFACIES_CONFIDENCE",
]

# Official FORCE 2020 lithofacies codes, bilingual names, and geologically standard colors
LITHOLOGY_INFO: dict[int, dict[str, str]] = {
    30000: {"en": "Sandstone", "short_en": "Sandstone", "cn": "砂岩", "color": "#F4D03F"},
    65030: {"en": "Sandstone/Shale", "short_en": "Sand/Shale", "cn": "砂泥互层", "color": "#C5B358"},
    65000: {"en": "Shale", "short_en": "Shale", "cn": "泥页岩", "color": "#7F8C8D"},
    80000: {"en": "Marl", "short_en": "Marl", "cn": "泥灰岩", "color": "#5DADE2"},
    74000: {"en": "Dolomite", "short_en": "Dolomite", "cn": "白云岩", "color": "#9B59B6"},
    70000: {"en": "Limestone", "short_en": "Limestone", "cn": "灰岩", "color": "#2980B9"},
    70032: {"en": "Chalk", "short_en": "Chalk", "cn": "白垩岩", "color": "#AED6F1"},
    88000: {"en": "Halite", "short_en": "Halite", "cn": "石盐", "color": "#F1948A"},
    86000: {"en": "Anhydrite", "short_en": "Anhydrite", "cn": "硬石膏", "color": "#D2B4DE"},
    99000: {"en": "Tuff", "short_en": "Tuff", "cn": "凝灰岩", "color": "#E67E22"},
    90000: {"en": "Coal", "short_en": "Coal", "cn": "煤层", "color": "#2C3E50"},
    93000: {"en": "Basement", "short_en": "Basement", "cn": "结晶基底", "color": "#C0392B"},
}

LITHOLOGY_ORDER: list[int] = [
    65000,
    30000,
    65030,
    70000,
    80000,
    99000,
    88000,
    70032,
    90000,
    74000,
    86000,
    93000,
]


def get_lithology_code_by_en(en_name: str) -> int:
    """Resolve an official FORCE 2020 lithology code from ``LITHOLOGY_INFO`` by English name."""
    target = en_name.strip().lower()
    for code, info in LITHOLOGY_INFO.items():
        if info["en"].strip().lower() == target:
            return int(code)
    raise KeyError(f"Unknown FORCE 2020 lithology name: '{en_name}'")


# Official FORCE lithology code constants resolved directly from LITHOLOGY_INFO
SANDSTONE_CODE: int = get_lithology_code_by_en("Sandstone")
SAND_SHALE_CODE: int = get_lithology_code_by_en("Sandstone/Shale")
SHALE_CODE: int = get_lithology_code_by_en("Shale")
LIMESTONE_CODE: int = get_lithology_code_by_en("Limestone")
CHALK_CODE: int = get_lithology_code_by_en("Chalk")
DOLOMITE_CODE: int = get_lithology_code_by_en("Dolomite")
MARL_CODE: int = get_lithology_code_by_en("Marl")

# Carbonate definitions (strictly separated from Marl for transparent auditing)
CARBONATE_CODES: tuple[int, ...] = (LIMESTONE_CODE, CHALK_CODE, DOLOMITE_CODE)
CARBONATE_AND_MARL_CODES: tuple[int, ...] = (
    LIMESTONE_CODE,
    CHALK_CODE,
    DOLOMITE_CODE,
    MARL_CODE,
)

# Centralized showcase well, regional correlation, and petrophysical evaluation defaults
SHOWCASE_WELL: str = "15/9-14"
SHOWCASE_DEPTH_RANGE: tuple[float, float] = (2350.0, 3576.0)
BLOCK_15_9_WELLS: list[str] = ["15/9-14", "15/9-23", "15/9-15", "15/9-13", "15/9-17"]
BLOCK_15_9_TARGET_GROUPS: list[str] = [
    "ROGALAND GP.",
    "SHETLAND GP.",
    "CROMER KNOLL GP.",
    "VIKING GP.",
    "VESTLAND GP.",
]
DEFAULT_VSH_CUTOFF: float = 0.40
DEFAULT_PHI_CUTOFF: float = 0.10
ROLLING_GAP_THRESHOLD_M: float = 0.50
THICKNESS_GAP_THRESHOLD_M: float = 0.50
UNKNOWN_GROUP_CODE: float = -1.0

# Versioned cache, OOF, metrics, model bundle, and CV split manifest paths
# Official V2.1.1 outputs live in a fresh dedicated directory; V1 caches stay untouched.
V2_RESULTS_DIR: Path = PROCESSED_DIR / "v2_1_1"
V2_FIGURES_DIR: Path = FIGURES_DIR / "v2_1_1"
# V2.2 ablation & SHETLAND study outputs (isolated — never overwrite V1 or V2.1.1)
V2_2_RESULTS_DIR: Path = PROCESSED_DIR / "v2_2"
V2_2_FIGURES_DIR: Path = FIGURES_DIR / "v2_2"
V2_2_MODELS_DIR: Path = V2_2_RESULTS_DIR / "models_v2_2"
V2_2_OOF_PATH: Path = V2_2_RESULTS_DIR / "oof_ablation_v2_2.parquet"
CV_WELL_SPLITS_PATH: Path = V2_RESULTS_DIR / "cv_well_splits_v2.csv"
PHASE3_V1_CACHE_PATH: Path = PROCESSED_DIR / "phase3_results.pkl"
PHASE3_V2_CACHE_PATH: Path = V2_RESULTS_DIR / "phase3_results_v2.pkl"
SUPERVISED_FEATURES_V2_PATH: Path = V2_RESULTS_DIR / "supervised_features_v2.parquet"
OOF_PREDICTIONS_V2_PATH: Path = V2_RESULTS_DIR / "oof_predictions_v2.parquet"
PER_WELL_METRICS_V2_PATH: Path = V2_RESULTS_DIR / "per_well_metrics_v2.csv"
PER_LITHOLOGY_METRICS_V2_PATH: Path = V2_RESULTS_DIR / "per_lithology_metrics_v2.csv"
PER_GROUP_METRICS_V2_PATH: Path = V2_RESULTS_DIR / "per_group_metrics_v2.csv"
MODELS_V2_DIR: Path = V2_RESULTS_DIR / "models_v2"
BLOCK_15_9_V1_SUMMARY_PATH: Path = PROCESSED_DIR / "block_15_9_reservoir_summary.csv"
BLOCK_15_9_V2_SUMMARY_PATH: Path = V2_RESULTS_DIR / "block_15_9_reservoir_summary_v2.csv"

# Centralized controlled ML experiment configuration (V2.1.1)
# Both XGBoost (Raw Point Logs) and XGBoost (+Geo Context) MUST share xgb_controlled_params.
EXPERIMENT_CONFIG: dict[str, object] = {
    "version": "v2.1.1",
    "n_splits": 5,
    "random_state": 42,
    "sample_weight": None,
    "missing_value_policy": "native_nan_for_xgb_fold_median_for_lr_rf",
    "feature_grid_policy": "full_raw_well_before_label_filter",
    "petrophysics_baseline_policy": "full_raw_well_label_free_high_vsh",
    "rolling_gap_threshold_m": ROLLING_GAP_THRESHOLD_M,
    "rolling_short_window": 11,
    "rolling_long_window": 51,
    "xgb_controlled_params": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "max_bin": 256,
    },
    "xgb_leakage_audit_params": {
        "n_estimators": 120,
        "max_depth": 6,
        "learning_rate": 0.12,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "max_bin": 256,
    },
    "rf_baseline_params": {
        "n_estimators": 70,
        "max_depth": 16,
        "min_samples_leaf": 10,
        "max_samples": 0.25,
    },
    "lr_baseline_params": {
        "max_iter": 200,
        "max_train_samples": 150_000,
    },
    "application_scope_note": (
        "本项目特征工程采用单井完整曲线分位数统计（P5/P95、中位数）与中心对称滑动窗口，"
        "属于完整测井资料条件下的离线解释（offline full-well interpretation），"
        "不得与随钻实时预测（LWD/MWD real-time prediction）混为一谈。"
    ),
}


def resolve_project_artifacts(
    processed_dir: Path = PROCESSED_DIR,
    preferred_version: str = "auto",
    v2_subdir: str = "v2_1_1",
) -> dict[str, object]:
    """Resolve V1/V2 processed artifacts consistently without silent version mixing.

    Checks ``processed_dir / v2_subdir / <name>`` first for V2 artifacts, falling back
    to flat ``processed_dir / <name>`` for compatibility with legacy/temp layouts.
    """
    if preferred_version not in {"auto", "v2", "v1"}:
        raise ValueError(f"Unsupported preferred_version='{preferred_version}'. Use 'auto', 'v2', or 'v1'.")

    p_dir = Path(processed_dir)
    v2_dir = p_dir / v2_subdir

    def _locate_v2(filename: str) -> Path:
        sub_p = v2_dir / filename
        if sub_p.exists():
            return sub_p
        flat_p = p_dir / filename
        if flat_p.exists():
            return flat_p
        return sub_p

    p3_v2 = _locate_v2("phase3_results_v2.pkl")
    p3_v1 = p_dir / "phase3_results.pkl"
    b15_v2 = _locate_v2("block_15_9_reservoir_summary_v2.csv")
    b15_v1 = p_dir / "block_15_9_reservoir_summary.csv"
    oof_v2 = _locate_v2("oof_predictions_v2.parquet")
    pw_v2 = _locate_v2("per_well_metrics_v2.csv")
    pl_v2 = _locate_v2("per_lithology_metrics_v2.csv")
    pg_v2 = _locate_v2("per_group_metrics_v2.csv")
    splits_v2 = _locate_v2("cv_well_splits_v2.csv")
    models_v2 = _locate_v2("models_v2")
    well_summary = p_dir / "well_summary.csv"

    def _pick(v2_path: Path, v1_path: Path | None) -> tuple[Path | None, str]:
        if preferred_version == "v1":
            if v1_path is not None and v1_path.exists():
                return v1_path, "v1.0"
            return None, "none"
        if preferred_version == "v2":
            if v2_path.exists():
                return v2_path, "v2"
            return None, "none"
        # auto
        if v2_path.exists():
            return v2_path, "v2"
        if v1_path is not None and v1_path.exists():
            return v1_path, "v1.0"
        return None, "none"

    p3_path, p3_ver = _pick(p3_v2, p3_v1)
    b15_path, b15_ver = _pick(b15_v2, b15_v1)
    oof_path, oof_ver = _pick(oof_v2, None)
    pw_path, pw_ver = _pick(pw_v2, None)
    pl_path, pl_ver = _pick(pl_v2, None)
    pg_path, pg_ver = _pick(pg_v2, None)
    splits_path, splits_ver = _pick(splits_v2, None)

    v2_core_present = {
        "phase3": p3_v2.exists(),
        "oof": oof_v2.exists(),
        "block15": b15_v2.exists(),
    }
    selected_core_versions = {p3_ver, b15_ver}
    is_mixed = ("v2" in selected_core_versions and "v1.0" in selected_core_versions)

    if preferred_version == "v1":
        if p3_path is None and b15_path is None:
            overall_status = "none"
            status_message = "未检测到 V1.0 历史成果缓存。"
        else:
            overall_status = "v1_only"
            status_message = "当前显式读取 V1.0 历史基线缓存（非 V2 受控重跑结果）。"
    elif all(v2_core_present.values()):
        overall_status = "v2_complete"
        status_message = "V2 核心成果齐全（phase3_results_v2.pkl、oof_predictions_v2.parquet、block_15_9_reservoir_summary_v2.csv）。"
    elif any(v2_core_present.values()) or pw_v2.exists() or pl_v2.exists() or pg_v2.exists():
        overall_status = "v2_partial"
        missing = [k for k, ok in v2_core_present.items() if not ok]
        status_message = (
            f"V2 结果不完整（缺少核心文件：{', '.join(missing)}）；"
            "已逐项标注版本，禁止未经说明混用 V1 与 V2 结果。"
        )
    elif p3_v1.exists() or b15_v1.exists():
        overall_status = "v1_only" if preferred_version == "auto" else "none"
        status_message = (
            "尚未生成 V2 正式运行产物；当前仅存在 V1.0 历史基线缓存（待 V2 受控重跑验证）。"
            if preferred_version == "auto"
            else "未检测到任何 V2 正式运行产物（显式 V2 模式下不回退至 V1）。"
        )
    else:
        overall_status = "none"
        status_message = "未检测到 V1 或 V2 缓存文件。"

    return {
        "preferred_version": preferred_version,
        "overall_status": overall_status,
        "is_mixed": is_mixed,
        "status_message": status_message,
        "v2_results_dir": v2_dir,
        "models_dir": models_v2 if models_v2.exists() else None,
        "well_summary_path": well_summary if well_summary.exists() else None,
        "phase3_path": p3_path,
        "phase3_version": p3_ver,
        "block15_path": b15_path,
        "block15_version": b15_ver,
        "oof_path": oof_path,
        "oof_version": oof_ver,
        "per_well_path": pw_path,
        "per_well_version": pw_ver,
        "per_lith_path": pl_path,
        "per_lith_version": pl_ver,
        "per_group_path": pg_path,
        "per_group_version": pg_ver,
        "splits_path": splits_path,
        "splits_version": splits_ver,
    }

# Sensible physical quality-control bounds for conventional open-hole logs
PHYSICAL_QC_BOUNDS: dict[str, tuple[float, float]] = {
    "GR": (0.0, 300.0),
    "RHOB": (1.0, 3.2),
    "NPHI": (-0.15, 0.85),
    "DTC": (30.0, 220.0),
    "RDEP": (0.05, 10000.0),
    "RMED": (0.05, 10000.0),
    "PEF": (0.5, 15.0),
    "CALI": (4.0, 30.0),
}

# Standard matrix / fluid parameters for clean NPHI-RHOB crossplot reference lines
MATRIX_PARAMS: dict[str, dict[str, float | str]] = {
    "砂岩 (Quartz)": {"rho_ma": 2.65, "phi_n_ma": -0.02, "color": "#D4AC0D", "ls": "-"},
    "灰岩 (Calcite)": {"rho_ma": 2.71, "phi_n_ma": 0.00, "color": "#1F618D", "ls": "--"},
    "白云岩 (Dolomite)": {"rho_ma": 2.87, "phi_n_ma": 0.02, "color": "#7D3C98", "ls": "-."},
}


def configure_matplotlib_style() -> None:
    """Configure crisp publication styling with Windows Chinese font fallback."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.edgecolor": "#34495E",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.color": "#95A5A6",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#BDC3C7",
            "legend.framealpha": 0.92,
        }
    )
