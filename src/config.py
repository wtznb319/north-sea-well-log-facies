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
