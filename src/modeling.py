"""Well-grouped ML lithofacies modeling, leakage audit, penalty evaluation, and SHAP analysis."""

from __future__ import annotations

import hashlib
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CV_WELL_SPLITS_PATH,
    DEFAULT_PHI_CUTOFF,
    DEFAULT_VSH_CUTOFF,
    EXPERIMENT_CONFIG,
    GROUPS_XLSX,
    LAS_DIR,
    LITHOLOGY_INFO,
    MODELS_V2_DIR,
    OOF_PREDICTIONS_V2_PATH,
    PER_GROUP_METRICS_V2_PATH,
    PER_LITHOLOGY_METRICS_V2_PATH,
    PER_WELL_METRICS_V2_PATH,
    PHASE3_V2_CACHE_PATH,
    PHYSICAL_QC_BOUNDS,
    PROCESSED_DIR,
    ROLLING_GAP_THRESHOLD_M,
    SANDSTONE_CODE,
    SHOWCASE_WELL,
    SUPERVISED_FEATURES_V2_PATH,
    UNKNOWN_GROUP_CODE,
)
from src.data_loader import attach_sample_id, load_lithostratigraphy, load_single_well
from src.petrophysics import evaluate_well_petrophysics

# Exact alignment with rows/columns of lithology scoring matrix cost function.xlsx
SCORING_CODE_ORDER: list[int] = [
    30000,  # Sandstone
    65030,  # Sandstone/Shale
    65000,  # Shale
    80000,  # Marl
    74000,  # Dolomite
    70000,  # Limestone
    70032,  # Chalk
    88000,  # Halite
    86000,  # Anhydrite
    99000,  # Tuff
    90000,  # Coal
    93000,  # Crystalline Basement
]
CODE_TO_IDX: dict[int, int] = {code: i for i, code in enumerate(SCORING_CODE_ORDER)}
IDX_TO_CODE: dict[int, int] = {i: code for i, code in enumerate(SCORING_CODE_ORDER)}

# Official Excel row/column name mapping used by validate_scoring_matrix_alignment()
SCORING_MATRIX_EXPECTED_NAMES: list[str] = [
    "Sandstone",
    "Sandstone/Shale",
    "Shale",
    "Marl",
    "Dolomite",
    "Limestone",
    "Chalk",
    "Halite",
    "Anhydrite",
    "Tuff",
    "Coal",
    "Crystalline Basement",
]

FORBIDDEN_FEATURE_COLS: set[str] = {
    "LITHOLOGY_CODE",
    "LITHOLOGY_EN",
    "LITHOLOGY_CN",
    "CONFIDENCE",
    "FORCE_2020_LITHOFACIES_LITHOLOGY",
    "FORCE_2020_LITHOFACIES_CONFIDENCE",
}

PETRO_CARRY_COLS: list[str] = [
    "VSH",
    "PHI_D",
    "PHI_S",
    "PHI_ND",
    "PHI_E",
    "CANDIDATE_RES_CUTOFF",
    "NET_RES_CLASTIC_CUTOFF",
    "IS_WASHOUT",
]

QC_FLAG_COLS: list[str] = [
    "HAS_VALID_LABEL",
    "IS_DUPLICATE_DEPTH",
    "HAS_PARTIAL_CURVE_MISSING",
]

CORE_LOG_CHECK_COLS: tuple[str, ...] = ("GR", "RDEP", "RMED", "RHOB", "NPHI", "DTC", "PEF", "CALI")

OOF_REQUIRED_COLS: list[str] = [
    "SAMPLE_ID",
    "WELL",
    "DEPTH_MD",
    "GROUP",
    "FOLD",
    "TRUE_CODE",
    "PRED_LR",
    "PRED_RF",
    "PRED_XGB_RAW",
    "PRED_XGB_GEO",
    "PENALTY_RAW",
    "PENALTY_GEO",
]

RAW_FEATURES: list[str] = [
    "GR",
    "LOG10_RDEP",
    "LOG10_RMED",
    "RHOB",
    "NPHI",
    "DTC",
    "PEF",
    "CALI",
    "DEPTH_MD",
    "Z_LOC",
]

FEATURE_LABELS_CN: dict[str, str] = {
    "GR": "GR (自然伽马)",
    "LOG10_RDEP": "log10(RDEP) (深电阻率)",
    "LOG10_RMED": "log10(RMED) (中电阻率)",
    "RHOB": "RHOB (体积密度)",
    "NPHI": "NPHI (中子孔隙度)",
    "DTC": "DTC (声波时差)",
    "PEF": "PEF (光电吸收指数)",
    "CALI": "CALI (井径)",
    "DEPTH_MD": "DEPTH_MD (测深)",
    "Z_LOC": "Z_LOC (海拔深度)",
    "LOG10_RDEP_RMED_DIFF": "Δlog10R (深中电阻差)",
    "ND_CROSSOVER": "ND_CROSSOVER (中子-密度交会)",
    "PHI_D_APPROX": "PHI_D_APPROX (视密度孔隙度)",
    "GR_NORM_WELL": "GR_NORM (井内归一化GR)",
    "RHOB_DEV_WELL": "RHOB_DEV (井内密度偏差)",
    "GR_roll11_mean": "GR_roll11_mean (短窗GR均值)",
    "GR_roll11_std": "GR_roll11_std (短窗GR方差)",
    "RHOB_roll11_mean": "RHOB_roll11_mean (短窗密度均值)",
    "RHOB_roll11_std": "RHOB_roll11_std (短窗密度方差)",
    "NPHI_roll11_mean": "NPHI_roll11_mean (短窗中子均值)",
    "NPHI_roll11_std": "NPHI_roll11_std (短窗中子方差)",
    "DTC_roll11_mean": "DTC_roll11_mean (短窗声波均值)",
    "DTC_roll11_std": "DTC_roll11_std (短窗声波方差)",
    "LOG10_RDEP_roll11_mean": "RDEP_roll11_mean (短窗电阻均值)",
    "LOG10_RDEP_roll11_std": "RDEP_roll11_std (短窗电阻方差)",
    "GR_roll51_mean": "GR_roll51_mean (中窗GR均值)",
    "GR_TREND_51": "GR_TREND_51 (旋回趋势特征)",
    "GROUP_CODE": "GROUP_CODE (NPD地层群)",
}

# V2.0 writes to a separate cache path so V1.0 results (phase3_results.pkl) stay preserved
PHASE3_CACHE_PATH = PHASE3_V2_CACHE_PATH


def validate_scoring_matrix_alignment(scoring_matrix_df: pd.DataFrame) -> None:
    """Assert that ``SCORING_CODE_ORDER`` aligns exactly with the official FORCE matrix."""
    rows = [str(v).strip() for v in scoring_matrix_df.index.tolist()]
    cols = [str(v).strip() for v in scoring_matrix_df.columns.tolist()]
    if rows != SCORING_MATRIX_EXPECTED_NAMES:
        raise ValueError(
            f"Scoring matrix row order mismatch! Expected {SCORING_MATRIX_EXPECTED_NAMES}, got {rows}"
        )
    if cols != SCORING_MATRIX_EXPECTED_NAMES:
        raise ValueError(
            f"Scoring matrix column order mismatch! Expected {SCORING_MATRIX_EXPECTED_NAMES}, got {cols}"
        )
    arr = scoring_matrix_df.to_numpy(dtype=float)
    if arr.shape != (len(SCORING_CODE_ORDER), len(SCORING_CODE_ORDER)):
        raise ValueError(f"Unexpected scoring matrix shape: {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Scoring matrix contains non-finite values.")
    if not np.allclose(np.diag(arr), 0.0):
        raise ValueError(f"Scoring matrix diagonal must be 0, got {np.diag(arr)}")
    if (arr < 0.0).any():
        raise ValueError("Scoring matrix contains negative penalty values.")


class StratigraphicGroupEncoder:
    """Fold-safe categorical encoder for NPD stratigraphic groups.

    Fit ONLY on training-fold wells; unseen, missing, or NaN groups are mapped to
    ``UNKNOWN_GROUP_CODE`` (``-1.0``) without leaking validation-fold categories.
    """

    def __init__(self, unknown_value: float = UNKNOWN_GROUP_CODE) -> None:
        self.unknown_value = float(unknown_value)
        self.mapping_: dict[str, float] = {}

    def fit(self, groups: pd.Series | np.ndarray) -> StratigraphicGroupEncoder:
        s = pd.Series(groups)
        valid = s.dropna().astype(str)
        uniq = sorted({g.strip() for g in valid if g.strip() and g.strip().lower() != "nan"})
        self.mapping_ = {g: float(i) for i, g in enumerate(uniq)}
        return self

    def transform(self, groups: pd.Series | np.ndarray) -> np.ndarray:
        s = pd.Series(groups)
        out = np.full(len(s), self.unknown_value, dtype=np.float32)
        for i, val in enumerate(s):
            if pd.isna(val):
                continue
            key = str(val).strip()
            if key in self.mapping_:
                out[i] = np.float32(self.mapping_[key])
        return out

    def fit_transform(self, groups: pd.Series | np.ndarray) -> np.ndarray:
        return self.fit(groups).transform(groups)

    def inverse_map(self) -> dict[int, str]:
        return {int(v): k for k, v in self.mapping_.items()}


def assign_depth_segments(
    df: pd.DataFrame,
    well_col: str = "WELL_STR",
    depth_col: str = "DEPTH_MD",
    gap_threshold_m: float = ROLLING_GAP_THRESHOLD_M,
) -> pd.Series:
    """Assign contiguous depth segment IDs within each well, breaking on gaps or NaN depths."""
    seg_ids = np.zeros(len(df), dtype=np.int32)
    well_vals = df[well_col].astype(str).to_numpy()
    depth_vals = pd.to_numeric(df[depth_col], errors="coerce").to_numpy(dtype=float)
    if len(df) == 0:
        return pd.Series(seg_ids, index=df.index, name="DEPTH_SEG_ID")

    seg = 0
    for i in range(1, len(df)):
        new_well = well_vals[i] != well_vals[i - 1]
        invalid_d = (not np.isfinite(depth_vals[i])) or (not np.isfinite(depth_vals[i - 1]))
        gap = (not invalid_d) and ((depth_vals[i] - depth_vals[i - 1]) > gap_threshold_m)
        if new_well:
            seg = 0
        elif invalid_d or gap:
            seg += 1
        seg_ids[i] = seg
    return pd.Series(seg_ids, index=df.index, name="DEPTH_SEG_ID")


def evaluate_predictions(
    y_true_codes: np.ndarray | pd.Series,
    y_pred_codes: np.ndarray | pd.Series,
    penalty_matrix_np: np.ndarray,
    drop_missing_truth: bool = True,
) -> dict[str, float]:
    """Compute accuracy, F1 metrics (weighted, macro, present-macro, sandstone), and FORCE penalty.

    Safely drops missing/NaN ground-truth entries when ``drop_missing_truth=True`` and
    handles empty arrays or absent classes without crashing.
    """
    yt = pd.to_numeric(pd.Series(y_true_codes), errors="coerce").to_numpy(dtype=float)
    yp = pd.to_numeric(pd.Series(y_pred_codes), errors="coerce").to_numpy(dtype=float)
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: y_true={len(yt)}, y_pred={len(yp)}")

    if drop_missing_truth:
        valid = np.isfinite(yt) & np.isfinite(yp)
        yt = yt[valid]
        yp = yp[valid]
    elif not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("y_true_codes or y_pred_codes contains NaN/non-finite values.")

    if len(yt) == 0:
        return {
            "accuracy": float("nan"),
            "weighted_f1": float("nan"),
            "macro_f1": float("nan"),
            "macro_f1_present": float("nan"),
            "sandstone_f1": float("nan"),
            "mean_penalty": float("nan"),
            "force_score": float("nan"),
            "n_eval": 0,
        }

    yt_i = np.round(yt).astype(np.int32)
    yp_i = np.round(yp).astype(np.int32)
    unknown_true = sorted({int(c) for c in yt_i if int(c) not in CODE_TO_IDX})
    unknown_pred = sorted({int(c) for c in yp_i if int(c) not in CODE_TO_IDX})
    if unknown_true or unknown_pred:
        raise ValueError(
            f"Unknown FORCE lithology codes encountered: true={unknown_true}, pred={unknown_pred}"
        )

    true_idx = np.array([CODE_TO_IDX[int(c)] for c in yt_i], dtype=np.int32)
    pred_idx = np.array([CODE_TO_IDX[int(c)] for c in yp_i], dtype=np.int32)
    penalties = penalty_matrix_np[true_idx, pred_idx]
    mean_penalty = float(np.mean(penalties))

    present_labels = sorted({int(c) for c in yt_i})
    sand_f1 = float(
        f1_score(yt_i == SANDSTONE_CODE, yp_i == SANDSTONE_CODE, zero_division=0)
    )
    return {
        "accuracy": float(accuracy_score(yt_i, yp_i)),
        "weighted_f1": float(
            f1_score(yt_i, yp_i, average="weighted", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(
                yt_i,
                yp_i,
                labels=SCORING_CODE_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "macro_f1_present": float(
            f1_score(
                yt_i,
                yp_i,
                labels=present_labels,
                average="macro",
                zero_division=0,
            )
        ),
        "sandstone_f1": sand_f1,
        "mean_penalty": mean_penalty,
        "force_score": -mean_penalty,
        "n_eval": int(len(yt_i)),
    }


def _get_geo_feature_names() -> list[str]:
    short_cols: list[str] = []
    for col in ("GR", "RHOB", "NPHI", "DTC", "LOG10_RDEP"):
        short_cols.extend([f"{col}_roll11_mean", f"{col}_roll11_std"])
    return RAW_FEATURES + [
        "LOG10_RDEP_RMED_DIFF",
        "ND_CROSSOVER",
        "PHI_D_APPROX",
        "GR_NORM_WELL",
        "RHOB_DEV_WELL",
        *short_cols,
        "GR_roll51_mean",
        "GR_TREND_51",
        "GROUP_CODE",
    ]


def build_single_well_full_features(
    raw_well_df: pd.DataFrame,
    gap_threshold_m: float = ROLLING_GAP_THRESHOLD_M,
    vsh_cutoff: float = DEFAULT_VSH_CUTOFF,
    phi_cutoff: float = DEFAULT_PHI_CUTOFF,
    rolling_short_window: int = int(EXPERIMENT_CONFIG["rolling_short_window"]),
    rolling_long_window: int = int(EXPERIMENT_CONFIG["rolling_long_window"]),
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run QC, label-free petrophysics, and unsupervised features on ONE COMPLETE raw well.

    Enforces the V2.1 unified pipeline order:
    complete raw LAS -> outlier QC -> full-well label-free petrophysics ->
    full-well unsupervised feature engineering (unlabeled valid logs participate!) ->
    preserve stable unique ``SAMPLE_ID`` -> (later) filter valid labels for training.

    Strictly distinguishes 4 data states:
    1. Unlabeled rows with valid log curves (kept for baselines & rolling windows);
    2. Labeled rows with partial curve missingness (flagged in ``HAS_PARTIAL_CURVE_MISSING``);
    3. True measured-depth gaps > ``gap_threshold_m`` (increment ``DEPTH_SEG_ID``);
    4. Duplicate depths (flagged in ``IS_DUPLICATE_DEPTH``).
    """
    df = raw_well_df.copy()
    if "WELL_STR" not in df.columns:
        df["WELL_STR"] = df["WELL"].astype(str) if "WELL" in df.columns else "UNKNOWN"
    else:
        df["WELL_STR"] = df["WELL_STR"].astype(str)
    if "WELL" not in df.columns:
        df["WELL"] = df["WELL_STR"]
    if "GROUP" not in df.columns:
        df["GROUP"] = "UNKNOWN"
    if "CONFIDENCE" not in df.columns:
        df["CONFIDENCE"] = np.nan
    if "BS" not in df.columns:
        df["BS"] = np.nan
    if "LITHOLOGY_CODE" not in df.columns:
        df["LITHOLOGY_CODE"] = pd.Series(pd.NA, index=df.index, dtype="Int64")

    df = attach_sample_id(df)
    df = df.sort_values("DEPTH_MD", kind="mergesort").reset_index(drop=True)

    # Full-well QC + label-free petrophysics BEFORE any label filtering
    df = evaluate_well_petrophysics(
        df,
        vsh_cutoff=vsh_cutoff,
        phi_cutoff=phi_cutoff,
        use_label_shale_baseline=False,
    )
    gr_clean = df.attrs.get("gr_clean")
    gr_shale = df.attrs.get("gr_shale")
    phi_sh = df.attrs.get("phi_sh")
    phi_sh_source = df.attrs.get("phi_sh_source")

    # Ensure raw base columns exist (as numeric float32) even on sparse test frames
    for base_c in ("GR", "RDEP", "RMED", "RHOB", "NPHI", "DTC", "PEF", "CALI", "DEPTH_MD", "Z_LOC"):
        if base_c not in df.columns:
            df[base_c] = np.nan

    # 4-category data-state diagnostics on the cleaned full well
    has_label = df["LITHOLOGY_CODE"].notna().to_numpy(dtype=bool)
    present_core = [c for c in CORE_LOG_CHECK_COLS if c in df.columns]
    curve_nonnull = df[present_core].apply(pd.to_numeric, errors="coerce").notna()
    any_valid_log = curve_nonnull.any(axis=1).to_numpy(dtype=bool)
    partial_curve_missing = (~curve_nonnull.all(axis=1)).to_numpy(dtype=bool)

    depth_num = pd.to_numeric(df["DEPTH_MD"], errors="coerce").to_numpy(dtype=float)
    is_dup_depth = np.zeros(len(df), dtype=bool)
    if len(depth_num) > 1:
        finite_pair = np.isfinite(depth_num[1:]) & np.isfinite(depth_num[:-1])
        is_dup_depth[1:] = finite_pair & (depth_num[1:] == depth_num[:-1])

    df["HAS_VALID_LABEL"] = has_label
    df["IS_DUPLICATE_DEPTH"] = is_dup_depth
    df["HAS_PARTIAL_CURVE_MISSING"] = partial_curve_missing

    # Log-transformed resistivities (safe against non-positive readings)
    with np.errstate(divide="ignore", invalid="ignore"):
        rdep = pd.to_numeric(df["RDEP"], errors="coerce").to_numpy(dtype=np.float32)
        rmed = pd.to_numeric(df["RMED"], errors="coerce").to_numpy(dtype=np.float32)
        df["LOG10_RDEP"] = np.where(rdep > 0, np.log10(rdep), np.nan).astype(np.float32)
        df["LOG10_RMED"] = np.where(rmed > 0, np.log10(rmed), np.nan).astype(np.float32)

    # Rock-physics interaction features (label-free, full-well)
    rhob_s = pd.to_numeric(df["RHOB"], errors="coerce")
    nphi_s = pd.to_numeric(df["NPHI"], errors="coerce")
    gr_s = pd.to_numeric(df["GR"], errors="coerce")
    df["LOG10_RDEP_RMED_DIFF"] = (df["LOG10_RDEP"] - df["LOG10_RMED"]).astype(np.float32)
    df["ND_CROSSOVER"] = ((2.95 - (nphi_s + 0.15) / 0.60) - rhob_s).astype(np.float32)
    df["PHI_D_APPROX"] = np.clip((2.65 - rhob_s) / 1.65, -0.1, 0.6).astype(np.float32)

    # Per-well calibration-drift normalization on the COMPLETE raw well (offline full-well scope)
    if gr_s.notna().any():
        gr_p5_val = float(np.nanpercentile(gr_s, 5))
        gr_p95_val = float(np.nanpercentile(gr_s, 95))
        denom = max(gr_p95_val - gr_p5_val, 1.0)
        df["GR_NORM_WELL"] = np.clip((gr_s - gr_p5_val) / denom, -0.5, 2.0).astype(np.float32)
    else:
        df["GR_NORM_WELL"] = np.float32(np.nan)
    rhob_med_val = float(rhob_s.median()) if rhob_s.notna().any() else np.nan
    df["RHOB_DEV_WELL"] = (rhob_s - rhob_med_val).astype(np.float32)

    # Contiguous depth segments on the COMPLETE raw well grid (true depth gaps break segments)
    df["DEPTH_SEG_ID"] = assign_depth_segments(
        df, well_col="WELL_STR", depth_col="DEPTH_MD", gap_threshold_m=gap_threshold_m
    )
    grp_seg = df.groupby("DEPTH_SEG_ID", sort=False)

    for col in ("GR", "RHOB", "NPHI", "DTC", "LOG10_RDEP"):
        s_col = pd.to_numeric(df[col], errors="coerce")
        df[col] = s_col
        df[f"{col}_roll11_mean"] = (
            grp_seg[col]
            .transform(lambda s: s.rolling(window=int(rolling_short_window), center=True, min_periods=1).mean())
            .astype(np.float32)
        )
        df[f"{col}_roll11_std"] = (
            grp_seg[col]
            .transform(lambda s: s.rolling(window=int(rolling_short_window), center=True, min_periods=1).std())
            .astype(np.float32)
        )

    df["GR_roll51_mean"] = (
        grp_seg["GR"]
        .transform(lambda s: s.rolling(window=int(rolling_long_window), center=True, min_periods=1).mean())
        .astype(np.float32)
    )
    df["GR_TREND_51"] = (df["GR_roll11_mean"] - df["GR_roll51_mean"]).astype(np.float32)

    # Placeholder only — MUST be fitted inside each CV training fold by StratigraphicGroupEncoder
    df["GROUP_CODE"] = np.float32(UNKNOWN_GROUP_CODE)

    geo_features = _get_geo_feature_names()
    leaked = FORBIDDEN_FEATURE_COLS.intersection(set(RAW_FEATURES) | set(geo_features))
    assert not leaked, f"Forbidden label/confidence columns leaked into features: {sorted(leaked)}"

    keep_cols = [
        "SAMPLE_ID",
        "WELL_STR",
        "DEPTH_SEG_ID",
        "GROUP",
        "LITHOLOGY_CODE",
        "CONFIDENCE",
        "BS",
        *QC_FLAG_COLS,
        *PETRO_CARRY_COLS,
        *geo_features,
    ]
    out = df[keep_cols].copy()
    assert not out.columns.duplicated().any(), "Duplicate columns in single-well feature table!"
    for c in RAW_FEATURES:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)
    for c in ("VSH", "PHI_D", "PHI_S", "PHI_ND", "PHI_E"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(np.float32)

    if gr_clean is not None:
        out.attrs["gr_clean"] = gr_clean
    if gr_shale is not None:
        out.attrs["gr_shale"] = gr_shale
    if phi_sh is not None:
        out.attrs["phi_sh"] = phi_sh
    if phi_sh_source is not None:
        out.attrs["phi_sh_source"] = phi_sh_source

    n_gaps = int(df["DEPTH_SEG_ID"].nunique() - 1) if len(df) else 0
    well_stats = {
        "n_raw_rows": int(len(df)),
        "n_labeled_rows": int(has_label.sum()),
        "n_unlabeled_with_valid_logs": int((~has_label & any_valid_log).sum()),
        "n_labeled_partial_curve_missing": int((has_label & partial_curve_missing).sum()),
        "n_true_depth_gaps": max(n_gaps, 0),
        "n_duplicate_depths": int(is_dup_depth.sum()),
    }
    return out, well_stats


def _feature_manifest_path(save_path: Path) -> Path:
    return Path(save_path).with_suffix(".manifest.json")


def compute_las_files_version(las_paths: list[Path]) -> str:
    """Compute SHA-256 upstream version over sorted LAS file identities, sizes, and mtimes."""
    from src.data_loader import well_id_from_path

    h = hashlib.sha256()
    records = []
    for p in sorted(las_paths, key=lambda x: x.name.lower()):
        st = p.stat()
        records.append(f"{well_id_from_path(p)}|{p.name}|{st.st_size}|{st.st_mtime_ns}")
    h.update("\n".join(records).encode("utf-8"))
    return h.hexdigest()


def compute_group_tops_version(
    group_tops_df: pd.DataFrame | None = None,
    groups_xlsx: Path = GROUPS_XLSX,
) -> str:
    """Compute SHA-256 version for NPD group-level lithostratigraphy tops."""
    h = hashlib.sha256()
    if group_tops_df is not None:
        cols = [c for c in ("WELL", "MD", "GROUP_NAME") if c in group_tops_df.columns]
        tmp = group_tops_df[cols].copy()
        if "WELL" in tmp.columns:
            tmp["WELL"] = tmp["WELL"].astype(str)
        if "GROUP_NAME" in tmp.columns:
            tmp["GROUP_NAME"] = tmp["GROUP_NAME"].astype(str)
        if "MD" in tmp.columns:
            tmp["MD"] = pd.to_numeric(tmp["MD"], errors="coerce").round(4)
        tmp = tmp.sort_values(cols, kind="mergesort").reset_index(drop=True)
        h.update(tmp.to_csv(index=False).encode("utf-8"))
    else:
        p = Path(groups_xlsx)
        if p.exists():
            st = p.stat()
            h.update(f"{p.name}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8"))
        else:
            h.update(b"missing_groups_xlsx")
    return h.hexdigest()


def compute_penalty_matrix_fingerprint(penalty_matrix_df: pd.DataFrame | None) -> str:
    """Compute canonical SHA-256 fingerprint of the FORCE penalty matrix."""
    if penalty_matrix_df is None:
        return "none"
    h = hashlib.sha256()
    rows = [str(x).strip() for x in penalty_matrix_df.index.tolist()]
    cols = [str(x).strip() for x in penalty_matrix_df.columns.tolist()]
    vals = np.round(penalty_matrix_df.to_numpy(dtype=np.float64), 8)
    h.update(json.dumps({"rows": rows, "cols": cols}, ensure_ascii=False).encode("utf-8"))
    h.update(vals.tobytes())
    return h.hexdigest()


def verify_force_dataset_before_training(
    las_dir: Path,
    feat_df: pd.DataFrame,
    is_full_run: bool,
) -> dict[str, object]:
    """Verify raw LAS well count vs supervised well count and sample count before training."""
    from src.data_loader import list_las_files, well_id_from_path

    raw_wells = sorted(well_id_from_path(p) for p in list_las_files(las_dir))
    sup_wells = sorted(feat_df["WELL_STR"].astype(str).unique().tolist()) if not feat_df.empty else []
    missing_from_sup = sorted(set(raw_wells) - set(sup_wells))
    extra_in_sup = sorted(set(sup_wells) - set(raw_wells))
    if feat_df.empty:
        raise ValueError("Supervised feature table is empty — aborting training.")
    if extra_in_sup:
        raise ValueError(f"Supervised feature table contains wells not found in {las_dir}: {extra_in_sup}")
    summary = {
        "n_raw_las_wells": len(raw_wells),
        "n_supervised_wells": len(sup_wells),
        "n_supervised_samples": int(len(feat_df)),
        "raw_wells_without_labels": missing_from_sup,
        "is_full_run": bool(is_full_run),
    }
    print(
        f"[DATASET VERIFY] Raw LAS wells={summary['n_raw_las_wells']}, "
        f"Supervised wells={summary['n_supervised_wells']}, "
        f"Supervised samples={summary['n_supervised_samples']:,}, "
        f"is_full_run={summary['is_full_run']}"
    )
    if missing_from_sup and is_full_run:
        print(f"[DATASET VERIFY WARNING] Raw wells without labeled rows: {missing_from_sup}")
    return summary


def build_feature_table(
    all_df: pd.DataFrame,
    gap_threshold_m: float = ROLLING_GAP_THRESHOLD_M,
    filter_labeled: bool = False,
    rolling_short_window: int = int(EXPERIMENT_CONFIG["rolling_short_window"]),
    rolling_long_window: int = int(EXPERIMENT_CONFIG["rolling_long_window"]),
    vsh_cutoff: float = DEFAULT_VSH_CUTOFF,
    phi_cutoff: float = DEFAULT_PHI_CUTOFF,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, object]]:
    """Build full-well petrophysics & unsupervised features per well before optional label filtering."""
    df = all_df.copy()
    df["WELL_STR"] = df["WELL"].astype(str) if "WELL" in df.columns else df["WELL_STR"].astype(str)
    df = attach_sample_id(df)

    chunks: list[pd.DataFrame] = []
    agg_stats = {
        "n_raw_rows": 0,
        "n_labeled_rows": 0,
        "n_unlabeled_with_valid_logs": 0,
        "n_labeled_partial_curve_missing": 0,
        "n_true_depth_gaps": 0,
        "n_duplicate_depths": 0,
    }
    for _, w_df in df.groupby("WELL_STR", sort=True):
        w_feat, w_stats = build_single_well_full_features(
            w_df,
            gap_threshold_m=gap_threshold_m,
            vsh_cutoff=vsh_cutoff,
            phi_cutoff=phi_cutoff,
            rolling_short_window=rolling_short_window,
            rolling_long_window=rolling_long_window,
        )
        for k in agg_stats:
            agg_stats[k] += int(w_stats[k])
        if filter_labeled:
            w_feat = w_feat[w_feat["LITHOLOGY_CODE"].notna()].copy()
        if not w_feat.empty:
            chunks.append(w_feat)

    geo_features = _get_geo_feature_names()
    if chunks:
        out = pd.concat(chunks, ignore_index=True)
    else:
        empty_cols = [
            "SAMPLE_ID", "WELL_STR", "DEPTH_SEG_ID", "GROUP", "LITHOLOGY_CODE", "CONFIDENCE", "BS",
            *QC_FLAG_COLS, *PETRO_CARRY_COLS, *geo_features,
        ]
        out = pd.DataFrame(columns=empty_cols)

    assert not out.columns.duplicated().any(), "Duplicate columns in feature table!"
    assert out["SAMPLE_ID"].nunique() == len(out), "SAMPLE_ID must be globally unique!"

    meta: dict[str, object] = {
        "feature_version": "v2.1.1",
        "encoding_policy": "fitted_per_training_fold_via_StratigraphicGroupEncoder",
        "feature_grid_policy": "full_raw_well_before_label_filter",
        "diagnostics": agg_stats,
    }
    return out, RAW_FEATURES.copy(), geo_features, meta


def build_supervised_feature_table_from_las(
    las_dir: Path = LAS_DIR,
    group_tops_df: pd.DataFrame | None = None,
    well_ids: list[str] | None = None,
    gap_threshold_m: float = ROLLING_GAP_THRESHOLD_M,
    rolling_short_window: int = int(EXPERIMENT_CONFIG["rolling_short_window"]),
    rolling_long_window: int = int(EXPERIMENT_CONFIG["rolling_long_window"]),
    vsh_cutoff: float = DEFAULT_VSH_CUTOFF,
    phi_cutoff: float = DEFAULT_PHI_CUTOFF,
    save_path: Path | None = SUPERVISED_FEATURES_V2_PATH,
    force: bool = False,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, object]]:
    """Memory-controlled per-well LAS builder with strict manifest-verified caching."""
    from src.data_loader import list_las_files, well_id_from_path

    is_full_dataset = well_ids is None
    if (not is_full_dataset) and save_path is not None:
        if Path(save_path).resolve() == SUPERVISED_FEATURES_V2_PATH.resolve():
            raise ValueError(
                "Subset run (well_ids != None) is NOT allowed to write to the official "
                f"full supervised feature cache ({SUPERVISED_FEATURES_V2_PATH}). "
                "Use a dedicated subset path or save_path=None."
            )

    geo_features = _get_geo_feature_names()
    all_las_paths = list_las_files(las_dir)
    if well_ids is not None:
        wanted = {w.strip().replace("_", "/").lower() for w in well_ids}
        selected_las_paths = [p for p in all_las_paths if well_id_from_path(p).lower() in wanted]
        found_norm = {well_id_from_path(p).lower() for p in selected_las_paths}
        missing_req = sorted(wanted - found_norm)
        if missing_req:
            raise FileNotFoundError(f"Requested wells not found in {las_dir}: {missing_req}")
    else:
        selected_las_paths = all_las_paths
    if not selected_las_paths:
        raise FileNotFoundError(f"No matching .las files found under {las_dir}")

    requested_wells = sorted(well_id_from_path(p) for p in selected_las_paths)
    las_ver = compute_las_files_version(selected_las_paths)
    tops_ver = compute_group_tops_version(group_tops_df=group_tops_df)
    expected_manifest = {
        "feature_version": "v2.1.1",
        "is_full_dataset": bool(is_full_dataset),
        "requested_wells": requested_wells,
        "n_requested_wells": len(requested_wells),
        "las_data_version": las_ver,
        "group_tops_version": tops_ver,
        "gap_threshold_m": float(gap_threshold_m),
        "rolling_short_window": int(rolling_short_window),
        "rolling_long_window": int(rolling_long_window),
        "vsh_cutoff": float(vsh_cutoff),
        "phi_cutoff": float(phi_cutoff),
        "qc_bounds": {k: [float(v[0]), float(v[1])] for k, v in sorted(PHYSICAL_QC_BOUNDS.items())},
        "raw_cols": RAW_FEATURES.copy(),
        "geo_cols": geo_features,
    }

    manifest_path = _feature_manifest_path(Path(save_path)) if save_path is not None else None
    if save_path is not None and Path(save_path).exists() and not force:
        mismatch_reasons: list[str] = []
        manifest: dict[str, object] | None = None
        if manifest_path is None or not manifest_path.exists():
            mismatch_reasons.append("missing companion .manifest.json")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for key, exp_val in expected_manifest.items():
                if manifest.get(key) != exp_val:
                    mismatch_reasons.append(f"{key} mismatch")
        if not mismatch_reasons and manifest is not None:
            feat_df = pd.read_parquet(save_path)
            required_present = {"SAMPLE_ID", "WELL_STR", "GROUP", "LITHOLOGY_CODE", *PETRO_CARRY_COLS, *geo_features}
            missing_cols = sorted(required_present - set(feat_df.columns))
            if missing_cols:
                mismatch_reasons.append(f"missing columns {missing_cols}")
            else:
                actual_wells = sorted(feat_df["WELL_STR"].astype(str).unique().tolist())
                if actual_wells != manifest.get("present_wells"):
                    mismatch_reasons.append("actual wells differ from manifest present_wells")
                if int(len(feat_df)) != int(manifest.get("n_samples", -1)):
                    mismatch_reasons.append("row count differs from manifest n_samples")
            if not mismatch_reasons:
                print(
                    f"[FEATURE CACHE HIT] Loaded {feat_df['WELL_STR'].nunique()} wells "
                    f"(requested {len(requested_wells)}, full={is_full_dataset}), "
                    f"{len(feat_df):,} supervised samples from {save_path}"
                )
                meta: dict[str, object] = {
                    "feature_version": "v2.1.1",
                    "encoding_policy": "fitted_per_training_fold_via_StratigraphicGroupEncoder",
                    "feature_grid_policy": "full_raw_well_before_label_filter",
                    "loaded_from_cache": True,
                    "loaded_from_parquet": str(save_path),
                    "las_data_version": las_ver,
                    "group_tops_version": tops_ver,
                    "feature_manifest": manifest,
                    "n_wells_processed": int(len(selected_las_paths)),
                    "is_full_dataset": bool(is_full_dataset),
                }
                return feat_df, RAW_FEATURES.copy(), geo_features, meta
        print(
            f"[FEATURE CACHE INVALIDATED] Rebuilding {save_path} "
            f"(reasons: {', '.join(mismatch_reasons)})"
        )

    if group_tops_df is None:
        group_tops_df = load_lithostratigraphy("group")

    chunks: list[pd.DataFrame] = []
    agg_stats = {
        "n_raw_rows": 0,
        "n_labeled_rows": 0,
        "n_unlabeled_with_valid_logs": 0,
        "n_labeled_partial_curve_missing": 0,
        "n_true_depth_gaps": 0,
        "n_duplicate_depths": 0,
    }
    for path in selected_las_paths:
        raw_w = load_single_well(path, group_tops_df=group_tops_df)
        w_feat, w_stats = build_single_well_full_features(
            raw_w,
            gap_threshold_m=gap_threshold_m,
            vsh_cutoff=vsh_cutoff,
            phi_cutoff=phi_cutoff,
            rolling_short_window=rolling_short_window,
            rolling_long_window=rolling_long_window,
        )
        for k in agg_stats:
            agg_stats[k] += int(w_stats[k])
        sup = w_feat[w_feat["LITHOLOGY_CODE"].notna()].copy()
        if not sup.empty:
            sup["LITHOLOGY_CODE"] = pd.to_numeric(sup["LITHOLOGY_CODE"], errors="raise").round().astype("int32")
            sup["GROUP"] = sup["GROUP"].astype(str)
            chunks.append(sup)

    feat_df = pd.concat(chunks, ignore_index=True)
    feat_df["WELL_STR"] = feat_df["WELL_STR"].astype(str)
    feat_df["SAMPLE_ID"] = feat_df["SAMPLE_ID"].astype(str)
    assert feat_df["SAMPLE_ID"].nunique() == len(feat_df), "SAMPLE_ID collision across LAS wells!"

    present_wells = sorted(feat_df["WELL_STR"].astype(str).unique().tolist())
    full_manifest = {
        **expected_manifest,
        "present_wells": present_wells,
        "n_present_wells": len(present_wells),
        "n_samples": int(len(feat_df)),
        "diagnostics": agg_stats,
        "feature_data_fingerprint": compute_data_fingerprint(
            feat_df,
            preprocessing_config={
                "feature_version": "v2.1.1",
                "gap_threshold_m": float(gap_threshold_m),
                "rolling_short_window": int(rolling_short_window),
                "rolling_long_window": int(rolling_long_window),
                "vsh_cutoff": float(vsh_cutoff),
                "phi_cutoff": float(phi_cutoff),
                "qc_bounds": expected_manifest["qc_bounds"],
            },
            upstream_version=f"{las_ver}:{tops_ver}",
        ),
    }

    if save_path is not None and manifest_path is not None:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        feat_df.to_parquet(save_p, index=False)
        manifest_path.write_text(json.dumps(full_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "feature_version": "v2.1.1",
        "encoding_policy": "fitted_per_training_fold_via_StratigraphicGroupEncoder",
        "feature_grid_policy": "full_raw_well_before_label_filter",
        "loaded_from_cache": False,
        "las_data_version": las_ver,
        "group_tops_version": tops_ver,
        "feature_manifest": full_manifest,
        "diagnostics": agg_stats,
        "n_wells_processed": int(len(selected_las_paths)),
        "is_full_dataset": bool(is_full_dataset),
    }
    return feat_df, RAW_FEATURES.copy(), geo_features, meta


def compute_data_fingerprint(
    feat_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    preprocessing_config: dict[str, object] | None = None,
    upstream_version: str | None = None,
    penalty_matrix_df: pd.DataFrame | None = None,
) -> str:
    """Compute SHA-256 fingerprint over ALL model inputs, metadata, upstream, and penalty matrix."""
    h = hashlib.sha256()
    sids = feat_df["SAMPLE_ID"].astype(str).to_numpy()
    order = np.argsort(sids, kind="mergesort")
    h.update(f"rows={len(feat_df)}".encode("utf-8"))

    # Identifiers, depth, well, labels, and stratigraphic group
    for sid in sids[order]:
        h.update(sid.encode("utf-8"))
        h.update(b"|")
    w_col = "WELL_STR" if "WELL_STR" in feat_df.columns else ("WELL" if "WELL" in feat_df.columns else None)
    if w_col is not None:
        for w in feat_df[w_col].astype(str).to_numpy()[order]:
            h.update(w.encode("utf-8"))
            h.update(b"|")
    if "GROUP" in feat_df.columns:
        for g in feat_df["GROUP"].astype(str).to_numpy()[order]:
            h.update(g.encode("utf-8"))
            h.update(b"|")
    if "LITHOLOGY_CODE" in feat_df.columns:
        y_s = pd.to_numeric(feat_df["LITHOLOGY_CODE"], errors="coerce")
        y_na = y_s.isna().to_numpy()[order]
        y_val = y_s.fillna(-1).round().astype(np.int64).to_numpy()[order]
        h.update(y_val.tobytes())
        h.update(y_na.astype(np.uint8).tobytes())

    # ALL actual raw + derived feature columns + petrophysics carry columns (excluding placeholder GROUP_CODE)
    if feature_cols is None:
        candidate_cols = sorted(
            (set(RAW_FEATURES) | set(_get_geo_feature_names()) | set(PETRO_CARRY_COLS)) - {"GROUP_CODE"}
        )
        hash_cols = [c for c in candidate_cols if c in feat_df.columns]
    else:
        hash_cols = [c for c in feature_cols if c in feat_df.columns and c != "GROUP_CODE"]

    for col in hash_cols:
        h.update(f"COL:{col}:".encode("utf-8"))
        series = feat_df[col]
        if pd.api.types.is_bool_dtype(series):
            h.update(series.fillna(False).to_numpy(dtype=np.uint8)[order].tobytes())
        else:
            num = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)[order]
            na_mask = np.isnan(num)
            clean = np.where(na_mask, -9999.0, num)
            h.update(clean.tobytes())
            h.update(na_mask.astype(np.uint8).tobytes())

    if preprocessing_config is not None:
        h.update(json.dumps(preprocessing_config, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8"))
    if upstream_version is not None:
        h.update(f"UPSTREAM:{upstream_version}".encode("utf-8"))
    if penalty_matrix_df is not None:
        h.update(f"PENALTY:{compute_penalty_matrix_fingerprint(penalty_matrix_df)}".encode("utf-8"))
    return h.hexdigest()


def compute_pipeline_signature(
    experiment_config: dict[str, object],
    raw_cols: list[str],
    geo_cols: list[str],
    data_fingerprint: str,
    split_fingerprint: str,
    showcase_well: str,
    pipeline_version: str = "v2.1.1",
    upstream_version: str = "none",
    penalty_matrix_fingerprint: str = "none",
) -> str:
    """Compute canonical SHA-256 signature preventing stale cache reuse."""
    payload = {
        "pipeline_version": pipeline_version,
        "experiment_config": experiment_config,
        "raw_cols": raw_cols,
        "geo_cols": geo_cols,
        "data_fingerprint": data_fingerprint,
        "split_fingerprint": split_fingerprint,
        "showcase_well": showcase_well,
        "upstream_version": upstream_version,
        "penalty_matrix_fingerprint": penalty_matrix_fingerprint,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_experiment_artifacts(
    cache_path: Path | None,
    oof_path: Path | None,
    splits_manifest_path: Path | None,
    per_well_path: Path | None,
    per_lith_path: Path | None,
    per_group_path: Path | None,
    save_models: bool,
    models_dir: Path | None,
    n_splits: int,
) -> dict[str, object]:
    """Verify completeness of all 7 expected experiment artifact groups."""
    missing_core: list[str] = []
    recoverable_csvs: list[str] = []
    missing_models: list[str] = []

    if cache_path is not None and not Path(cache_path).exists():
        missing_core.append(str(cache_path))
    if oof_path is not None and not Path(oof_path).exists():
        missing_core.append(str(oof_path))
    if splits_manifest_path is not None and not Path(splits_manifest_path).exists():
        missing_core.append(str(splits_manifest_path))

    for csv_p in (per_well_path, per_lith_path, per_group_path):
        if csv_p is not None and not Path(csv_p).exists():
            recoverable_csvs.append(str(csv_p))

    if save_models and models_dir is not None:
        m_dir = Path(models_dir)
        for k in range(int(n_splits)):
            for tag in ("xgb_raw", "xgb_geo"):
                mf = m_dir / f"{tag}_fold{k}.json"
                meta_f = m_dir / f"{tag}_fold{k}_meta.json"
                if not mf.exists():
                    missing_models.append(mf.name)
                if not meta_f.exists():
                    missing_models.append(meta_f.name)

    complete = (not missing_core) and (not recoverable_csvs) and (not missing_models)
    parts = []
    if missing_core:
        parts.append(f"core missing: {missing_core}")
    if recoverable_csvs:
        parts.append(f"recoverable CSVs missing: {recoverable_csvs}")
    if missing_models:
        parts.append(f"model files missing: {missing_models}")
    msg = "All expected experiment artifacts are present." if complete else "Incomplete experiment artifacts — " + "; ".join(parts)

    return {
        "complete": complete,
        "missing_core": missing_core,
        "recoverable_csvs": recoverable_csvs,
        "missing_models": missing_models,
        "message": msg,
    }


def _get_dependency_versions() -> dict[str, str]:
    import pyarrow

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "pyarrow": pyarrow.__version__,
    }


def save_fold_xgb_bundle(
    clf: xgb.XGBClassifier,
    feature_names: list[str],
    uniq_classes: np.ndarray,
    fold_idx: int,
    model_tag: str,
    models_dir: Path,
    train_wells: list[str],
    val_wells: list[str],
    random_state: int,
    experiment_config: dict[str, object],
    group_encoder: StratigraphicGroupEncoder | None = None,
    preprocessing_params: dict[str, object] | None = None,
) -> Path:
    """Persist an XGBoost fold model and full metadata JSON for reproducible post-hoc SHAP."""
    models_dir.mkdir(parents=True, exist_ok=True)
    model_filename = f"{model_tag}_fold{fold_idx}.json"
    meta_filename = f"{model_tag}_fold{fold_idx}_meta.json"
    model_path = models_dir / model_filename
    meta_path = models_dir / meta_filename

    clf.save_model(model_path)
    uniq_list = [int(c) for c in uniq_classes]
    meta = {
        "model_file": model_filename,
        "model_tag": model_tag,
        "fold": int(fold_idx),
        "feature_names": list(feature_names),
        "uniq_classes": uniq_list,
        "code_to_local": {str(c): i for i, c in enumerate(uniq_list)},
        "local_to_code": {str(i): c for i, c in enumerate(uniq_list)},
        "group_encoder_mapping": dict(group_encoder.mapping_) if group_encoder is not None else None,
        "unknown_group_code": float(group_encoder.unknown_value) if group_encoder is not None else UNKNOWN_GROUP_CODE,
        "preprocessing_params": preprocessing_params or {},
        "experiment_config": experiment_config,
        "train_wells": sorted(str(w) for w in train_wells),
        "val_wells": sorted(str(w) for w in val_wells),
        "random_state": int(random_state),
        "dependency_versions": _get_dependency_versions(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta_path


def load_fold_xgb_bundle(meta_path: Path | str) -> dict[str, object]:
    """Reload a saved XGBoost fold model bundle and its fold-specific encoder/metadata."""
    mp = Path(meta_path)
    meta = json.loads(mp.read_text(encoding="utf-8"))
    model_path = mp.parent / str(meta["model_file"])
    clf = xgb.XGBClassifier()
    clf.load_model(model_path)

    group_encoder = None
    if meta.get("group_encoder_mapping") is not None:
        group_encoder = StratigraphicGroupEncoder(
            unknown_value=float(meta.get("unknown_group_code", UNKNOWN_GROUP_CODE))
        )
        group_encoder.mapping_ = {str(k): float(v) for k, v in meta["group_encoder_mapping"].items()}

    return {
        "model": clf,
        "meta": meta,
        "group_encoder": group_encoder,
        "uniq_classes": np.asarray(meta["uniq_classes"], dtype=np.int32),
        "feature_names": list(meta["feature_names"]),
    }


def predict_with_fold_bundle(bundle: dict[str, object], feat_df: pd.DataFrame) -> np.ndarray:
    """Predict FORCE lithology codes from a reloaded fold bundle with exact column alignment."""
    clf: xgb.XGBClassifier = bundle["model"]  # type: ignore[assignment]
    feature_names: list[str] = bundle["feature_names"]  # type: ignore[assignment]
    uniq_classes: np.ndarray = bundle["uniq_classes"]  # type: ignore[assignment]
    group_encoder: StratigraphicGroupEncoder | None = bundle["group_encoder"]  # type: ignore[assignment]

    X_df = feat_df.copy()
    if "GROUP_CODE" in feature_names and group_encoder is not None:
        X_df["GROUP_CODE"] = group_encoder.transform(X_df["GROUP"])

    X = X_df[feature_names].to_numpy(dtype=np.float32)
    pred_local = clf.predict(X).astype(np.int32)
    return uniq_classes[pred_local]


def validate_oof_predictions(
    oof_df: pd.DataFrame,
    expected_sample_ids: np.ndarray | pd.Series,
    penalty_matrix_np: np.ndarray,
    benchmark_df: pd.DataFrame,
) -> None:
    """Validate all 5 mandatory invariants of the persisted full OOF prediction table."""
    missing_cols = [c for c in OOF_REQUIRED_COLS if c not in oof_df.columns]
    if missing_cols:
        raise ValueError(f"OOF DataFrame missing required columns: {missing_cols}")

    if oof_df["SAMPLE_ID"].isna().any() or oof_df["SAMPLE_ID"].nunique() != len(oof_df):
        raise ValueError("OOF SAMPLE_ID must be non-null and globally unique.")
    expected_set = set(pd.Series(expected_sample_ids).astype(str))
    actual_set = set(oof_df["SAMPLE_ID"].astype(str))
    if expected_set != actual_set:
        raise ValueError(
            f"OOF SAMPLE_ID set mismatch: expected {len(expected_set)}, actual {len(actual_set)}."
        )
    if oof_df["FOLD"].isna().any():
        raise ValueError("OOF contains unassigned FOLD values.")

    pred_cols = {
        "Logistic Regression\n(Raw Logs)": "PRED_LR",
        "Random Forest\n(Raw Logs)": "PRED_RF",
        "XGBoost\n(Raw Point Logs)": "PRED_XGB_RAW",
        "XGBoost\n(+Geo Context)": "PRED_XGB_GEO",
    }
    y_true = pd.to_numeric(oof_df["TRUE_CODE"], errors="raise").to_numpy(dtype=np.int32)
    for model_name, pcol in pred_cols.items():
        if oof_df[pcol].isna().any():
            raise ValueError(f"OOF prediction column '{pcol}' contains NaN/unassigned values.")
        y_pred = pd.to_numeric(oof_df[pcol], errors="raise").to_numpy(dtype=np.int32)
        unknown = sorted({int(c) for c in y_pred if int(c) not in CODE_TO_IDX})
        if unknown:
            raise ValueError(f"OOF column '{pcol}' has unknown FORCE codes: {unknown}")

        recomputed = evaluate_predictions(y_true, y_pred, penalty_matrix_np)
        row_match = benchmark_df[benchmark_df["model"] == model_name]
        if row_match.empty:
            raise ValueError(f"Model '{model_name}' not found in benchmark_df.")
        ref = row_match.iloc[0]
        for key in ("accuracy", "weighted_f1", "macro_f1", "sandstone_f1", "mean_penalty"):
            if not np.isclose(float(recomputed[key]), float(ref[key]), atol=1e-10, rtol=1e-10):
                raise ValueError(
                    f"OOF metric mismatch for {model_name} [{key}]: "
                    f"recomputed={recomputed[key]} vs benchmark={ref[key]}"
                )


def compute_per_well_metrics(
    oof_df: pd.DataFrame,
    penalty_matrix_np: np.ndarray,
) -> pd.DataFrame:
    """Compute per-well blind metrics from persisted full OOF predictions."""
    rows: list[dict[str, object]] = []
    for wid, grp in oof_df.groupby("WELL", sort=True):
        yt = grp["TRUE_CODE"].to_numpy(dtype=np.int32)
        m_raw = evaluate_predictions(yt, grp["PRED_XGB_RAW"].to_numpy(dtype=np.int32), penalty_matrix_np)
        m_geo = evaluate_predictions(yt, grp["PRED_XGB_GEO"].to_numpy(dtype=np.int32), penalty_matrix_np)
        rows.append(
            {
                "WELL": str(wid),
                "FOLD": int(grp["FOLD"].iloc[0]),
                "n_samples": int(len(grp)),
                "n_true_classes": int(pd.Series(yt).nunique()),
                "xgb_raw_accuracy": round(m_raw["accuracy"], 6),
                "xgb_raw_macro_f1_present": round(m_raw["macro_f1_present"], 6),
                "xgb_raw_sandstone_f1": round(m_raw["sandstone_f1"], 6),
                "xgb_raw_mean_penalty": round(m_raw["mean_penalty"], 6),
                "xgb_geo_accuracy": round(m_geo["accuracy"], 6),
                "xgb_geo_macro_f1_present": round(m_geo["macro_f1_present"], 6),
                "xgb_geo_sandstone_f1": round(m_geo["sandstone_f1"], 6),
                "xgb_geo_mean_penalty": round(m_geo["mean_penalty"], 6),
            }
        )
    return pd.DataFrame(rows)


def compute_per_lithology_metrics(
    oof_df: pd.DataFrame,
    penalty_matrix_np: np.ndarray,
) -> pd.DataFrame:
    """Compute per-lithology precision, recall, F1, and penalty stats from OOF predictions."""
    yt = oof_df["TRUE_CODE"].to_numpy(dtype=np.int32)
    yp_raw = oof_df["PRED_XGB_RAW"].to_numpy(dtype=np.int32)
    yp_geo = oof_df["PRED_XGB_GEO"].to_numpy(dtype=np.int32)
    true_idx = np.array([CODE_TO_IDX[int(c)] for c in yt], dtype=np.int32)
    raw_idx = np.array([CODE_TO_IDX[int(c)] for c in yp_raw], dtype=np.int32)
    geo_idx = np.array([CODE_TO_IDX[int(c)] for c in yp_geo], dtype=np.int32)
    pen_raw = penalty_matrix_np[true_idx, raw_idx]
    pen_geo = penalty_matrix_np[true_idx, geo_idx]

    rows: list[dict[str, object]] = []
    for code in SCORING_CODE_ORDER:
        t_mask = yt == code
        support = int(t_mask.sum())
        n_wells = int(oof_df.loc[t_mask, "WELL"].nunique()) if support > 0 else 0
        rec: dict[str, object] = {
            "lithology_code": int(code),
            "lithology_cn": LITHOLOGY_INFO[code]["cn"],
            "lithology_en": LITHOLOGY_INFO[code]["en"],
            "support": support,
            "n_wells_present": n_wells,
        }
        for tag, yp, pen in (("xgb_raw", yp_raw, pen_raw), ("xgb_geo", yp_geo, pen_geo)):
            p_mask = yp == code
            tp = int((t_mask & p_mask).sum())
            fp = int((~t_mask & p_mask).sum())
            fn = int((t_mask & ~p_mask).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0.0
            rec[f"{tag}_pred_count"] = tp + fp
            rec[f"{tag}_precision"] = round(prec, 6)
            rec[f"{tag}_recall"] = round(recall, 6)
            rec[f"{tag}_f1"] = round(f1, 6)
            rec[f"{tag}_mean_penalty"] = round(float(pen[t_mask].mean()), 6) if support > 0 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_per_group_metrics(
    oof_df: pd.DataFrame,
    penalty_matrix_np: np.ndarray,
) -> pd.DataFrame:
    """Compute per-stratigraphic-group blind metrics from persisted full OOF predictions."""
    rows: list[dict[str, object]] = []
    for gname, grp in oof_df.groupby(oof_df["GROUP"].astype(str), sort=True):
        yt = grp["TRUE_CODE"].to_numpy(dtype=np.int32)
        m_raw = evaluate_predictions(yt, grp["PRED_XGB_RAW"].to_numpy(dtype=np.int32), penalty_matrix_np)
        m_geo = evaluate_predictions(yt, grp["PRED_XGB_GEO"].to_numpy(dtype=np.int32), penalty_matrix_np)
        rows.append(
            {
                "GROUP": str(gname),
                "n_wells": int(grp["WELL"].nunique()),
                "n_samples": int(len(grp)),
                "n_true_sandstone": int((yt == SANDSTONE_CODE).sum()),
                "xgb_raw_accuracy": round(m_raw["accuracy"], 6),
                "xgb_raw_sandstone_f1": round(m_raw["sandstone_f1"], 6),
                "xgb_raw_mean_penalty": round(m_raw["mean_penalty"], 6),
                "xgb_geo_accuracy": round(m_geo["accuracy"], 6),
                "xgb_geo_sandstone_f1": round(m_geo["sandstone_f1"], 6),
                "xgb_geo_mean_penalty": round(m_geo["mean_penalty"], 6),
            }
        )
    return pd.DataFrame(rows).sort_values("n_samples", ascending=False).reset_index(drop=True)


def get_or_create_well_splits(
    feat_df: pd.DataFrame,
    n_splits: int = int(EXPERIMENT_CONFIG["n_splits"]),
    manifest_path: Path | None = CV_WELL_SPLITS_PATH,
    force: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], pd.DataFrame]:
    """Load or deterministically create and persist the 5-fold well split manifest."""
    wells_arr = feat_df["WELL_STR"].astype(str).to_numpy()
    unique_wells = sorted(set(wells_arr))
    all_indices = np.arange(len(feat_df), dtype=np.int64)

    if manifest_path is not None and manifest_path.exists() and not force:
        manifest_df = pd.read_csv(manifest_path)
        if (
            {"well_id", "fold"}.issubset(manifest_df.columns)
            and set(manifest_df["well_id"].astype(str)) == set(unique_wells)
        ):
            well_to_fold = dict(
                zip(manifest_df["well_id"].astype(str), manifest_df["fold"].astype(int))
            )
            folds: list[tuple[np.ndarray, np.ndarray]] = []
            for fold_i in range(n_splits):
                va_mask = np.array([well_to_fold[w] == fold_i for w in wells_arr], dtype=bool)
                tr_idx = all_indices[~va_mask]
                va_idx = all_indices[va_mask]
                folds.append((tr_idx, va_idx))
            _validate_well_splits(wells_arr, folds)
            return folds, manifest_df

    y_all = feat_df["LITHOLOGY_CODE"].to_numpy(dtype=np.int32)
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = []
    well_to_fold: dict[str, int] = {}
    for fold_i, (tr_idx, va_idx) in enumerate(sgkf.split(all_indices, y_all, wells_arr)):
        tr_idx = np.asarray(tr_idx, dtype=np.int64)
        va_idx = np.asarray(va_idx, dtype=np.int64)
        folds.append((tr_idx, va_idx))
        for w in set(wells_arr[va_idx]):
            well_to_fold[str(w)] = int(fold_i)

    _validate_well_splits(wells_arr, folds)

    manifest_rows = []
    for wid in unique_wells:
        w_df = feat_df[feat_df["WELL_STR"].astype(str) == wid]
        mode_s = w_df["LITHOLOGY_CODE"].dropna().mode()
        manifest_rows.append(
            {
                "well_id": wid,
                "fold": int(well_to_fold[wid]),
                "n_samples": int(len(w_df)),
                "dominant_lith_code": int(mode_s.iloc[0]) if not mode_s.empty else -1,
            }
        )
    manifest_df = pd.DataFrame(manifest_rows).sort_values(["fold", "well_id"]).reset_index(drop=True)
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_df.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    return folds, manifest_df


def _validate_well_splits(
    wells_arr: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    """Assert zero train/val well overlap and exact single OOF assignment per sample."""
    seen_counts = np.zeros(len(wells_arr), dtype=np.int32)
    for fold_i, (tr_idx, va_idx) in enumerate(folds):
        tr_wells = set(wells_arr[tr_idx])
        va_wells = set(wells_arr[va_idx])
        overlap = tr_wells.intersection(va_wells)
        assert not overlap, f"Fold {fold_i} has train/val well overlap: {sorted(overlap)}"
        seen_counts[va_idx] += 1
    assert np.all(seen_counts == 1), (
        f"Every sample must appear in OOF exactly once; min={seen_counts.min()}, max={seen_counts.max()}"
    )


_XGB_DEVICE_CACHE: str | None = None


def _detect_xgb_device() -> str:
    """Auto-detect CUDA GPU support for XGBoost with seamless CPU fallback."""
    global _XGB_DEVICE_CACHE
    if _XGB_DEVICE_CACHE is not None:
        return _XGB_DEVICE_CACHE
    try:
        probe = xgb.XGBClassifier(
            n_estimators=2, max_depth=2, tree_method="hist", device="cuda", eval_metric="logloss"
        )
        probe.fit(np.zeros((16, 4), dtype=np.float32), np.array([0, 1] * 8, dtype=np.int32))
        _XGB_DEVICE_CACHE = "cuda"
    except Exception:  # noqa: BLE001
        _XGB_DEVICE_CACHE = "cpu"
    return _XGB_DEVICE_CACHE


def _fit_predict_xgb(
    X_train: np.ndarray,
    y_train_codes: np.ndarray,
    X_val: np.ndarray,
    **xgb_params,
) -> tuple[np.ndarray, xgb.XGBClassifier, np.ndarray]:
    """Train XGBoost safely with contiguous local label remapping for rare classes."""
    uniq = np.sort(np.unique(y_train_codes))
    local_map = {int(c): i for i, c in enumerate(uniq)}
    y_local = np.array([local_map[int(c)] for c in y_train_codes], dtype=np.int32)
    device = _detect_xgb_device()

    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(uniq),
        tree_method="hist",
        device=device,
        eval_metric="mlogloss",
        n_jobs=-1,
        **xgb_params,
    )
    clf.fit(X_train, y_local)
    pred_local = clf.predict(X_val).astype(np.int32)
    pred_codes = uniq[pred_local]
    return pred_codes, clf, uniq


def run_leakage_audit(
    feat_df: pd.DataFrame,
    geo_cols: list[str],
    penalty_matrix_np: np.ndarray,
    random_state: int = int(EXPERIMENT_CONFIG["random_state"]),
) -> pd.DataFrame:
    """Compare naive random K-Fold (data leakage) vs well-grouped blind K-Fold."""
    sub = feat_df.iloc[::3].reset_index(drop=True)
    X_base = sub[geo_cols].to_numpy(dtype=np.float32)
    y = sub["LITHOLOGY_CODE"].to_numpy(dtype=np.int32)
    groups = sub["WELL_STR"].to_numpy()
    grp_names = sub["GROUP"].to_numpy()
    grp_col_idx = geo_cols.index("GROUP_CODE") if "GROUP_CODE" in geo_cols else None

    params = dict(EXPERIMENT_CONFIG["xgb_leakage_audit_params"])
    params["random_state"] = random_state
    n_splits = int(EXPERIMENT_CONFIG["n_splits"])

    records = []
    for label, splitter in [
        ("随机 5 折 (存在同井泄露)", StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)),
        ("按井分组 5 折 (严格盲井)", StratifiedGroupKFold(n_splits=n_splits)),
    ]:
        oof = np.empty_like(y)
        splits = (
            splitter.split(X_base, y)
            if isinstance(splitter, StratifiedKFold)
            else splitter.split(X_base, y, groups)
        )
        for tr_idx, va_idx in splits:
            X_tr = X_base[tr_idx].copy()
            X_va = X_base[va_idx].copy()
            if grp_col_idx is not None:
                enc = StratigraphicGroupEncoder()
                X_tr[:, grp_col_idx] = enc.fit_transform(grp_names[tr_idx])
                X_va[:, grp_col_idx] = enc.transform(grp_names[va_idx])
            pred, _, _ = _fit_predict_xgb(X_tr, y[tr_idx], X_va, **params)
            oof[va_idx] = pred
        metrics = evaluate_predictions(y, oof, penalty_matrix_np)
        records.append({"split_strategy": label, **metrics})
    return pd.DataFrame(records)


def _compute_shap_summary(
    model: xgb.XGBClassifier,
    X_sample: np.ndarray,
    y_sample_codes: np.ndarray,
    uniq_classes: np.ndarray,
    feature_names: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Compute exact TreeSHAP importance via XGBoost native pred_contribs grouped by lithology."""
    backend_used = "XGBoost Exact TreeSHAP (pred_contribs)"
    booster = model.get_booster()
    dmat = xgb.DMatrix(X_sample)
    contribs = booster.predict(dmat, pred_contribs=True)
    # shape: (n_samples, n_classes, n_features + 1) -> strip bias term & transpose to (n_samples, n_features, n_classes)
    if contribs.ndim == 3:
        shap_3d = np.transpose(contribs[:, :, :-1], (0, 2, 1))
    else:
        raise RuntimeError(f"Unexpected pred_contribs shape: {contribs.shape}")

    n_samples, n_feat, n_cls = shap_3d.shape
    assert shap_3d.shape == (len(X_sample), len(feature_names), len(uniq_classes)), (
        f"Unexpected SHAP shape {shap_3d.shape}, expected {(len(X_sample), len(feature_names), len(uniq_classes))}"
    )
    cls_to_local = {int(c): i for i, c in enumerate(uniq_classes)}

    # Mean |SHAP| aggregated by major lithology buckets across all samples
    abs_shap = np.abs(shap_3d)
    buckets = {
        "砂岩 (Sandstone)": [30000],
        "砂泥互层 (Sand/Shale)": [65030],
        "泥页岩 (Shale)": [65000],
        "碳酸盐岩 (Carbonates)": [70000, 70032, 80000, 74000],
        "其他 (Other)": [88000, 86000, 99000, 90000, 93000],
    }
    bucket_data: dict[str, np.ndarray] = {}
    total_imp = np.zeros(n_feat, dtype=np.float64)
    for bname, codes in buckets.items():
        idxs = [cls_to_local[c] for c in codes if c in cls_to_local]
        if idxs:
            vals = abs_shap[:, :, idxs].mean(axis=0).sum(axis=1)
        else:
            vals = np.zeros(n_feat, dtype=np.float64)
        bucket_data[bname] = vals
        total_imp += vals

    global_df = pd.DataFrame({"feature": feature_names, "label": [FEATURE_LABELS_CN.get(f, f) for f in feature_names]})
    for bname, vals in bucket_data.items():
        global_df[bname] = vals
    global_df["total_mean_abs_shap"] = total_imp
    global_df = global_df.sort_values("total_mean_abs_shap", ascending=False).reset_index(drop=True)

    # Class-specific mean |SHAP| for Sandstone (30000) and Limestone (70000)
    def _class_df(code: int) -> pd.DataFrame:
        if code not in cls_to_local:
            return pd.DataFrame({"feature": feature_names, "label": [FEATURE_LABELS_CN.get(f, f) for f in feature_names], "mean_abs_shap": 0.0})
        loc = cls_to_local[code]
        vals = abs_shap[:, :, loc].mean(axis=0)
        return (
            pd.DataFrame({"feature": feature_names, "label": [FEATURE_LABELS_CN.get(f, f) for f in feature_names], "mean_abs_shap": vals})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True)
        )

    return global_df, _class_df(30000), _class_df(70000), backend_used


def run_full_phase3_pipeline(
    all_df: pd.DataFrame | None = None,
    penalty_matrix_df: pd.DataFrame | None = None,
    showcase_well: str = SHOWCASE_WELL,
    use_cache: bool = True,
    random_state: int | None = None,
    splits_manifest_path: Path | None = CV_WELL_SPLITS_PATH,
    force_new_splits: bool = False,
    las_dir: Path | None = None,
    well_ids: list[str] | None = None,
    experiment_config: dict[str, object] | None = None,
    cache_path: Path = PHASE3_V2_CACHE_PATH,
    oof_path: Path | None = OOF_PREDICTIONS_V2_PATH,
    per_well_path: Path | None = PER_WELL_METRICS_V2_PATH,
    per_lith_path: Path | None = PER_LITHOLOGY_METRICS_V2_PATH,
    per_group_path: Path | None = PER_GROUP_METRICS_V2_PATH,
    save_models: bool = True,
    models_dir: Path | None = MODELS_V2_DIR,
    run_leakage_audit_flag: bool = True,
    supervised_features_path: Path | None = SUPERVISED_FEATURES_V2_PATH,
    force_rebuild_features: bool = False,
    require_complete_artifacts: bool = True,
) -> dict:
    """Execute controlled V2.1.1 full-well feature, blind CV, OOF & model persistence pipeline."""
    if penalty_matrix_df is None:
        raise ValueError("penalty_matrix_df must be provided.")
    validate_scoring_matrix_alignment(penalty_matrix_df)

    exp_cfg = dict(EXPERIMENT_CONFIG if experiment_config is None else experiment_config)
    if random_state is None:
        random_state = int(exp_cfg["random_state"])
    else:
        exp_cfg["random_state"] = int(random_state)

    t_start = time.time()
    penalty_matrix_np = penalty_matrix_df.to_numpy(dtype=np.float64)
    n_splits = int(exp_cfg["n_splits"])
    xgb_params_base = dict(exp_cfg["xgb_controlled_params"])
    rf_params_base = dict(exp_cfg["rf_baseline_params"])
    lr_params_base = dict(exp_cfg["lr_baseline_params"])
    short_win = int(exp_cfg.get("rolling_short_window", 11))
    long_win = int(exp_cfg.get("rolling_long_window", 51))
    gap_thr = float(exp_cfg["rolling_gap_threshold_m"])
    sample_weight = exp_cfg.get("sample_weight")
    if sample_weight is not None:
        raise NotImplementedError("Non-None sample_weight requires explicit V2.1.1 config update.")

    # Step 1: Build full-well petrophysics + unsupervised features BEFORE label filtering
    if all_df is None:
        target_las_dir = LAS_DIR if las_dir is None else Path(las_dir)
        feat_df, raw_cols, geo_cols, group_meta = build_supervised_feature_table_from_las(
            las_dir=target_las_dir,
            well_ids=well_ids,
            gap_threshold_m=gap_thr,
            rolling_short_window=short_win,
            rolling_long_window=long_win,
            save_path=supervised_features_path,
            force=force_rebuild_features,
        )
        dataset_verify = verify_force_dataset_before_training(
            las_dir=target_las_dir,
            feat_df=feat_df,
            is_full_run=(well_ids is None),
        )
        upstream_ver = f"{group_meta.get('las_data_version', 'none')}:{group_meta.get('group_tops_version', 'none')}"
    else:
        feat_df, raw_cols, geo_cols, group_meta = build_feature_table(
            all_df,
            gap_threshold_m=gap_thr,
            filter_labeled=True,
            rolling_short_window=short_win,
            rolling_long_window=long_win,
        )
        dataset_verify = {
            "n_raw_las_wells": None,
            "n_supervised_wells": int(feat_df["WELL_STR"].nunique()) if not feat_df.empty else 0,
            "n_supervised_samples": int(len(feat_df)),
            "is_full_run": False,
        }
        upstream_ver = "in_memory_dataframe"

    feat_df["LITHOLOGY_CODE"] = pd.to_numeric(feat_df["LITHOLOGY_CODE"], errors="raise").round().astype(np.int32)
    feat_df["SAMPLE_ID"] = feat_df["SAMPLE_ID"].astype(str)
    feat_df["WELL_STR"] = feat_df["WELL_STR"].astype(str)
    feat_df["GROUP"] = feat_df["GROUP"].astype(str)

    # Resolve/persist well split manifest and compute complete pipeline signature
    folds, well_splits_df = get_or_create_well_splits(
        feat_df=feat_df,
        n_splits=n_splits,
        manifest_path=splits_manifest_path,
        force=force_new_splits,
    )
    preproc_cfg = {
        "feature_version": str(group_meta.get("feature_version", "v2.1.1")),
        "gap_threshold_m": gap_thr,
        "rolling_short_window": short_win,
        "rolling_long_window": long_win,
        "vsh_cutoff": DEFAULT_VSH_CUTOFF,
        "phi_cutoff": DEFAULT_PHI_CUTOFF,
        "qc_bounds": {k: [float(v[0]), float(v[1])] for k, v in sorted(PHYSICAL_QC_BOUNDS.items())},
    }
    penalty_fp = compute_penalty_matrix_fingerprint(penalty_matrix_df)
    data_fp = compute_data_fingerprint(
        feat_df,
        preprocessing_config=preproc_cfg,
        upstream_version=upstream_ver,
        penalty_matrix_df=penalty_matrix_df,
    )
    split_fp = hashlib.sha256(
        well_splits_df[["well_id", "fold"]].to_csv(index=False).encode("utf-8")
    ).hexdigest()
    expected_sig = compute_pipeline_signature(
        experiment_config=exp_cfg,
        raw_cols=raw_cols,
        geo_cols=geo_cols,
        data_fingerprint=data_fp,
        split_fingerprint=split_fp,
        showcase_well=showcase_well,
        pipeline_version=str(exp_cfg.get("version", "v2.1.1")),
        upstream_version=upstream_ver,
        penalty_matrix_fingerprint=penalty_fp,
    )

    if use_cache and Path(cache_path).exists():
        with open(cache_path, "rb") as f:
            cached = pickle.load(f)
        cache_sig = cached.get("pipeline_signature")
        if cache_sig == expected_sig:
            comp = verify_experiment_artifacts(
                cache_path=cache_path,
                oof_path=oof_path,
                splits_manifest_path=splits_manifest_path,
                per_well_path=per_well_path,
                per_lith_path=per_lith_path,
                per_group_path=per_group_path,
                save_models=save_models,
                models_dir=models_dir,
                n_splits=n_splits,
            )
            if comp["missing_core"]:
                print(f"[CACHE INCOMPLETE - CORE MISSING] {comp['message']}. Recomputing.")
            elif comp["missing_models"]:
                print(f"[CACHE INCOMPLETE - MODELS MISSING] {comp['message']}")
                if not require_complete_artifacts:
                    cached["artifact_completeness"] = comp
                    return cached
                print("[CACHE INCOMPLETE] require_complete_artifacts=True -> recomputing.")
            else:
                if comp["recoverable_csvs"] and oof_path is not None and Path(oof_path).exists():
                    oof_rec = pd.read_parquet(oof_path)
                    validate_oof_predictions(oof_rec, feat_df["SAMPLE_ID"], penalty_matrix_np, cached["benchmark_df"])
                    if per_well_path is not None and not Path(per_well_path).exists():
                        pw_df = compute_per_well_metrics(oof_rec, penalty_matrix_np)
                        Path(per_well_path).parent.mkdir(parents=True, exist_ok=True)
                        pw_df.to_csv(per_well_path, index=False, encoding="utf-8-sig")
                        cached["per_well_metrics_df"] = pw_df
                    if per_lith_path is not None and not Path(per_lith_path).exists():
                        pl_df = compute_per_lithology_metrics(oof_rec, penalty_matrix_np)
                        Path(per_lith_path).parent.mkdir(parents=True, exist_ok=True)
                        pl_df.to_csv(per_lith_path, index=False, encoding="utf-8-sig")
                        cached["per_lithology_metrics_df"] = pl_df
                    if per_group_path is not None and not Path(per_group_path).exists():
                        pg_df = compute_per_group_metrics(oof_rec, penalty_matrix_np)
                        Path(per_group_path).parent.mkdir(parents=True, exist_ok=True)
                        pg_df.to_csv(per_group_path, index=False, encoding="utf-8-sig")
                        cached["per_group_metrics_df"] = pg_df
                    print(f"[RECOVERED CSV FROM OOF] Regenerated {comp['recoverable_csvs']} without retraining.")
                    comp = verify_experiment_artifacts(
                        cache_path=cache_path,
                        oof_path=oof_path,
                        splits_manifest_path=splits_manifest_path,
                        per_well_path=per_well_path,
                        per_lith_path=per_lith_path,
                        per_group_path=per_group_path,
                        save_models=save_models,
                        models_dir=models_dir,
                        n_splits=n_splits,
                    )
                cached["artifact_completeness"] = comp
                return cached
        else:
            print(
                f"[CACHE INVALIDATED] Expected signature {expected_sig[:12]}... "
                f"!= cached {str(cache_sig)[:12]}... Recomputing."
            )

    print(
        f"[1/5] Ready supervised feature table (full-well grid first): {len(feat_df):,} rows, "
        f"{feat_df['WELL_STR'].nunique()} wells, {len(raw_cols)} raw / {len(geo_cols)} geo+context features ..."
    )
    y_all = feat_df["LITHOLOGY_CODE"].to_numpy(dtype=np.int32)
    grp_names_all = feat_df["GROUP"].to_numpy()
    grp_col_idx = geo_cols.index("GROUP_CODE")
    X_raw = feat_df[raw_cols].to_numpy(dtype=np.float32)
    X_geo_base = feat_df[geo_cols].to_numpy(dtype=np.float32)

    if run_leakage_audit_flag:
        print("[2/5] Running controlled data-leakage audit (Random 5-Fold vs Well-Grouped 5-Fold) ...")
        leakage_df = run_leakage_audit(feat_df, geo_cols, penalty_matrix_np, random_state=random_state)
        print(leakage_df.to_string(index=False))
    else:
        print("[2/5] Skipping leakage audit (run_leakage_audit_flag=False).")
        leakage_df = pd.DataFrame()

    print(
        f"[3/5] Running controlled {n_splits}-fold well-grouped blind CV on "
        f"{len(y_all):,} rows ({feat_df['WELL_STR'].nunique()} wells) "
        f"with identical XGB params={xgb_params_base} ..."
    )
    oof_lr = np.empty_like(y_all)
    oof_rf = np.empty_like(y_all)
    oof_xgb_raw = np.empty_like(y_all)
    oof_xgb_geo = np.empty_like(y_all)
    oof_fold = np.full(len(y_all), -1, dtype=np.int32)

    showcase_model = None
    showcase_uniq = None
    showcase_val_idx = None
    showcase_fold_num = -1
    showcase_group_map: dict[int, str] = {}
    showcase_X_val_geo = None
    showcase_mask = (feat_df["WELL_STR"] == showcase_well).to_numpy()
    saved_model_manifests: list[str] = []

    rng = np.random.default_rng(random_state)
    for fold_i, (tr_idx, va_idx) in enumerate(folds, start=1):
        t_f = time.time()
        oof_fold[va_idx] = fold_i - 1
        tr_wells = sorted(set(feat_df["WELL_STR"].to_numpy()[tr_idx]))
        va_wells = sorted(set(feat_df["WELL_STR"].to_numpy()[va_idx]))

        # Deterministic subsample for Logistic Regression only (evaluated on 100% blind fold)
        lr_cap = min(int(lr_params_base["max_train_samples"]), len(tr_idx))
        lr_sub = rng.choice(tr_idx, size=lr_cap, replace=False)
        lr_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=int(lr_params_base["max_iter"]), random_state=random_state + fold_i)),
            ]
        )
        lr_pipe.fit(X_raw[lr_sub], y_all[lr_sub])
        oof_lr[va_idx] = lr_pipe.predict(X_raw[va_idx])

        # Random Forest on raw logs (imputer fitted strictly inside training fold)
        imp_rf = SimpleImputer(strategy="median")
        X_tr_rf = imp_rf.fit_transform(X_raw[tr_idx])
        X_va_rf = imp_rf.transform(X_raw[va_idx])
        rf_clf = RandomForestClassifier(
            n_estimators=int(rf_params_base["n_estimators"]),
            max_depth=int(rf_params_base["max_depth"]),
            min_samples_leaf=int(rf_params_base["min_samples_leaf"]),
            max_samples=float(rf_params_base["max_samples"]),
            n_jobs=-1,
            random_state=random_state + fold_i,
        )
        rf_clf.fit(X_tr_rf, y_all[tr_idx])
        oof_rf[va_idx] = rf_clf.predict(X_va_rf)

        # Controlled ablation: IDENTICAL hyperparameters, fold split, seed, weights & NaN policy
        fold_xgb_params = {**xgb_params_base, "random_state": random_state + fold_i}

        # XGBoost on raw point logs (100% of fold)
        pred_raw, clf_raw, uniq_raw = _fit_predict_xgb(
            X_raw[tr_idx],
            y_all[tr_idx],
            X_raw[va_idx],
            **fold_xgb_params,
        )
        oof_xgb_raw[va_idx] = pred_raw

        # Fit stratigraphic group encoder strictly on training fold wells
        grp_enc = StratigraphicGroupEncoder()
        X_tr_geo = X_geo_base[tr_idx].copy()
        X_va_geo = X_geo_base[va_idx].copy()
        X_tr_geo[:, grp_col_idx] = grp_enc.fit_transform(grp_names_all[tr_idx])
        X_va_geo[:, grp_col_idx] = grp_enc.transform(grp_names_all[va_idx])

        # XGBoost with geological context & petrophysics (100% of fold)
        pred_geo, clf_geo, uniq_geo = _fit_predict_xgb(
            X_tr_geo,
            y_all[tr_idx],
            X_va_geo,
            **fold_xgb_params,
        )
        oof_xgb_geo[va_idx] = pred_geo

        if save_models and models_dir is not None:
            raw_meta_p = save_fold_xgb_bundle(
                clf=clf_raw,
                feature_names=raw_cols,
                uniq_classes=uniq_raw,
                fold_idx=fold_i - 1,
                model_tag="xgb_raw",
                models_dir=Path(models_dir),
                train_wells=tr_wells,
                val_wells=va_wells,
                random_state=random_state + fold_i,
                experiment_config=exp_cfg,
                group_encoder=None,
                preprocessing_params={"missing_value_policy": "native_nan"},
            )
            geo_meta_p = save_fold_xgb_bundle(
                clf=clf_geo,
                feature_names=geo_cols,
                uniq_classes=uniq_geo,
                fold_idx=fold_i - 1,
                model_tag="xgb_geo",
                models_dir=Path(models_dir),
                train_wells=tr_wells,
                val_wells=va_wells,
                random_state=random_state + fold_i,
                experiment_config=exp_cfg,
                group_encoder=grp_enc,
                preprocessing_params={
                    "missing_value_policy": "native_nan",
                    "rolling_gap_threshold_m": float(exp_cfg["rolling_gap_threshold_m"]),
                    "feature_grid_policy": "full_raw_well_before_label_filter",
                },
            )
            saved_model_manifests.extend([str(raw_meta_p), str(geo_meta_p)])

        has_showcase = bool(showcase_mask[va_idx].any())
        if has_showcase or (showcase_model is None and fold_i == 1):
            showcase_model = clf_geo
            showcase_uniq = uniq_geo
            showcase_val_idx = va_idx.copy()
            showcase_fold_num = fold_i - 1
            showcase_X_val_geo = X_va_geo.copy()
            showcase_group_map = grp_enc.inverse_map()

        print(f"  Fold {fold_i}/{n_splits} done in {time.time() - t_f:.1f}s (blind showcase well in fold: {has_showcase})")

    model_oofs = [
        ("Logistic Regression\n(Raw Logs)", oof_lr),
        ("Random Forest\n(Raw Logs)", oof_rf),
        ("XGBoost\n(Raw Point Logs)", oof_xgb_raw),
        ("XGBoost\n(+Geo Context)", oof_xgb_geo),
    ]
    bench_rows = []
    for name, oof in model_oofs:
        bench_rows.append({"model": name, **evaluate_predictions(y_all, oof, penalty_matrix_np)})
    benchmark_df = pd.DataFrame(bench_rows)

    # Persist and validate full OOF predictions for ALL models
    true_idx_all = np.array([CODE_TO_IDX[int(c)] for c in y_all], dtype=np.int32)
    raw_idx_all = np.array([CODE_TO_IDX[int(c)] for c in oof_xgb_raw], dtype=np.int32)
    pred_idx_all = np.array([CODE_TO_IDX[int(c)] for c in oof_xgb_geo], dtype=np.int32)
    oof_df = pd.DataFrame(
        {
            "SAMPLE_ID": feat_df["SAMPLE_ID"].to_numpy(dtype=str),
            "WELL": feat_df["WELL_STR"].to_numpy(dtype=str),
            "DEPTH_MD": feat_df["DEPTH_MD"].to_numpy(dtype=np.float32),
            "GROUP": feat_df["GROUP"].to_numpy(dtype=str),
            "FOLD": oof_fold.astype(np.int32),
            "TRUE_CODE": y_all.astype(np.int32),
            "PRED_LR": oof_lr.astype(np.int32),
            "PRED_RF": oof_rf.astype(np.int32),
            "PRED_XGB_RAW": oof_xgb_raw.astype(np.int32),
            "PRED_XGB_GEO": oof_xgb_geo.astype(np.int32),
            "PENALTY_RAW": penalty_matrix_np[true_idx_all, raw_idx_all].astype(np.float64),
            "PENALTY_GEO": penalty_matrix_np[true_idx_all, pred_idx_all].astype(np.float64),
        }
    )
    validate_oof_predictions(oof_df, feat_df["SAMPLE_ID"], penalty_matrix_np, benchmark_df)

    per_well_df = compute_per_well_metrics(oof_df, penalty_matrix_np)
    per_lith_df = compute_per_lithology_metrics(oof_df, penalty_matrix_np)
    per_group_df = compute_per_group_metrics(oof_df, penalty_matrix_np)

    if oof_path is not None:
        Path(oof_path).parent.mkdir(parents=True, exist_ok=True)
        oof_df.to_parquet(oof_path, index=False)
    if per_well_path is not None:
        Path(per_well_path).parent.mkdir(parents=True, exist_ok=True)
        per_well_df.to_csv(per_well_path, index=False, encoding="utf-8-sig")
    if per_lith_path is not None:
        Path(per_lith_path).parent.mkdir(parents=True, exist_ok=True)
        per_lith_df.to_csv(per_lith_path, index=False, encoding="utf-8-sig")
    if per_group_path is not None:
        Path(per_group_path).parent.mkdir(parents=True, exist_ok=True)
        per_group_df.to_csv(per_group_path, index=False, encoding="utf-8-sig")

    print("[4/5] Computing confusion matrix, penalty error pairs, and single-fold stratified TreeSHAP ...")
    cm = confusion_matrix(true_idx_all, pred_idx_all, labels=list(range(len(SCORING_CODE_ORDER))))

    total_penalties = cm * penalty_matrix_np
    total_penalty_sum = float(total_penalties.sum())
    err_rows = []
    for i in range(len(SCORING_CODE_ORDER)):
        for j in range(len(SCORING_CODE_ORDER)):
            if i == j or cm[i, j] == 0:
                continue
            cost_sum = float(total_penalties[i, j])
            err_rows.append(
                {
                    "true_code": SCORING_CODE_ORDER[i],
                    "pred_code": SCORING_CODE_ORDER[j],
                    "true_cn": LITHOLOGY_INFO[SCORING_CODE_ORDER[i]]["cn"],
                    "pred_cn": LITHOLOGY_INFO[SCORING_CODE_ORDER[j]]["cn"],
                    "count": int(cm[i, j]),
                    "unit_penalty": float(penalty_matrix_np[i, j]),
                    "total_cost": cost_sum,
                    "cost_share_pct": cost_sum / total_penalty_sum * 100.0 if total_penalty_sum > 0 else 0.0,
                }
            )
    error_pairs_df = (
        pd.DataFrame(err_rows)
        .sort_values("total_cost", ascending=False)
        .reset_index(drop=True)
    )

    # Single validation-fold stratified subsample TreeSHAP (NOT full-dataset natural distribution!)
    val_y = y_all[showcase_val_idx]
    shap_pos_list = []
    per_cls_cap = 280
    for code in SCORING_CODE_ORDER:
        local_pos = np.flatnonzero(val_y == code)
        if len(local_pos) > 0:
            take = min(per_cls_cap, len(local_pos))
            shap_pos_list.append(rng.choice(local_pos, size=take, replace=False))
    shap_val_pos = np.concatenate(shap_pos_list)
    if len(shap_val_pos) > 2500:
        shap_val_pos = rng.choice(shap_val_pos, size=2500, replace=False)

    shap_global_df, shap_sand_df, shap_lime_df, shap_backend = _compute_shap_summary(
        model=showcase_model,
        X_sample=showcase_X_val_geo[shap_val_pos],
        y_sample_codes=val_y[shap_val_pos],
        uniq_classes=showcase_uniq,
        feature_names=geo_cols,
    )
    shap_scope_meta = {
        "fold_containing_showcase_well": int(showcase_fold_num),
        "n_samples": int(len(shap_val_pos)),
        "per_class_cap": int(per_cls_cap),
        "is_full_5fold_natural_distribution": False,
        "scope_note": (
            f"当前 SHAP 仅基于包含示范井 {showcase_well} 的第 {showcase_fold_num} 折验证集分层抽样"
            f"（每类最多 {per_cls_cap} 点，合计 {len(shap_val_pos)} 点），"
            "不得表述为全部 118 口井自然分布的全局解释结果。"
        ),
    }
    print(f"  SHAP backend: {shap_backend} ({len(shap_val_pos)} stratified rows in fold {showcase_fold_num})")

    print(f"[5/5] Linking blind audit DataFrame for {showcase_well} via SAMPLE_ID (full-well petrophysics preserved) ...")
    # Join OOF predictions directly with the ALREADY-COMPUTED full-well petrophysics via SAMPLE_ID.
    # NEVER re-call evaluate_well_petrophysics() on a label-filtered subset!
    carry_join_cols = [
        "SAMPLE_ID", "DEPTH_MD", "GR", "RHOB", "NPHI", "DTC", "PEF", "CALI", "BS",
        *QC_FLAG_COLS, *PETRO_CARRY_COLS,
    ]
    w_oof = oof_df[oof_df["WELL"] == showcase_well][[
        "SAMPLE_ID", "WELL", "GROUP", "FOLD", "TRUE_CODE", "PRED_LR", "PRED_RF",
        "PRED_XGB_RAW", "PRED_XGB_GEO", "PENALTY_RAW", "PENALTY_GEO",
    ]].copy()
    w_sub = w_oof.merge(feat_df[carry_join_cols], on="SAMPLE_ID", how="left", validate="one_to_one")
    w_sub["LITHOLOGY_CODE"] = w_sub["TRUE_CODE"]
    w_sub["PRED_CODE_RAW"] = w_sub["PRED_XGB_RAW"]
    w_sub["PRED_CODE_GEO"] = w_sub["PRED_XGB_GEO"]
    w_sub["PENALTY_COST"] = w_sub["PENALTY_GEO"]
    w_sub = w_sub.sort_values("DEPTH_MD", kind="mergesort").reset_index(drop=True)

    results = {
        "version": str(exp_cfg.get("version", "v2.1.1")),
        "pipeline_signature": expected_sig,
        "data_fingerprint": data_fp,
        "split_fingerprint": split_fp,
        "upstream_version": upstream_ver,
        "penalty_matrix_fingerprint": penalty_fp,
        "dataset_verification": dataset_verify,
        "experiment_config": exp_cfg,
        "well_splits_df": well_splits_df,
        "benchmark_df": benchmark_df,
        "leakage_df": leakage_df,
        "per_well_metrics_df": per_well_df,
        "per_lithology_metrics_df": per_lith_df,
        "per_group_metrics_df": per_group_df,
        "conf_matrix": cm,
        "error_pairs_df": error_pairs_df,
        "shap_global_df": shap_global_df,
        "shap_sand_df": shap_sand_df,
        "shap_lime_df": shap_lime_df,
        "shap_backend": shap_backend,
        "shap_scope_meta": shap_scope_meta,
        "blind_15_9_14_df": w_sub,
        "raw_cols": raw_cols,
        "geo_cols": geo_cols,
        "group_code_map": showcase_group_map,
        "group_meta": group_meta,
        "saved_model_manifests": saved_model_manifests,
        "artifact_paths": {
            "cache_path": str(cache_path),
            "oof_path": str(oof_path) if oof_path is not None else None,
            "splits_manifest_path": str(splits_manifest_path) if splits_manifest_path is not None else None,
            "per_well_path": str(per_well_path) if per_well_path is not None else None,
            "per_lith_path": str(per_lith_path) if per_lith_path is not None else None,
            "per_group_path": str(per_group_path) if per_group_path is not None else None,
            "models_dir": str(models_dir) if (save_models and models_dir is not None) else None,
            "supervised_features_path": str(supervised_features_path) if (all_df is None and supervised_features_path is not None) else None,
        },
        "total_samples": int(len(y_all)),
        "total_wells": int(feat_df["WELL_STR"].nunique()),
        "runtime_sec": round(time.time() - t_start, 1),
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(results, f)

    comp = verify_experiment_artifacts(
        cache_path=cache_path,
        oof_path=oof_path,
        splits_manifest_path=splits_manifest_path,
        per_well_path=per_well_path,
        per_lith_path=per_lith_path,
        per_group_path=per_group_path,
        save_models=save_models,
        models_dir=models_dir,
        n_splits=n_splits,
    )
    results["artifact_completeness"] = comp
    with open(cache_path, "wb") as f:
        pickle.dump(results, f)
    print(f"[DONE] Phase 3 V2.1.1 pipeline finished in {results['runtime_sec']}s | complete={comp['complete']} | cache={cache_path}")
    return results
