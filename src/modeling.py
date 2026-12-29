"""Well-grouped ML lithofacies modeling, leakage audit, penalty evaluation, and SHAP analysis."""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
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
    LITHOLOGY_INFO,
    PHASE3_V2_CACHE_PATH,
    PROCESSED_DIR,
    ROLLING_GAP_THRESHOLD_M,
    SANDSTONE_CODE,
    SHOWCASE_WELL,
    UNKNOWN_GROUP_CODE,
)
from src.petrophysics import clean_log_outliers, evaluate_well_petrophysics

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


def build_feature_table(
    all_df: pd.DataFrame,
    gap_threshold_m: float = ROLLING_GAP_THRESHOLD_M,
) -> tuple[pd.DataFrame, list[str], list[str], dict[str, str]]:
    """Clean physical outliers and engineer offline full-well petrophysical/context features.

    V2.0 leakage and gap-safety fixes
    ---------------------------------
    1. **Gap-safe rolling windows**: wells are segmented wherever ``diff(DEPTH_MD) > gap_threshold_m``
       (or depth is NaN); rolling statistics are grouped by ``(WELL_STR, DEPTH_SEG_ID)`` so
       windows NEVER cross well boundaries or unlabeled/missing depth gaps.
    2. **Fold-safe group encoding**: ``GROUP_CODE`` is NOT fitted globally on ``all_df``.
       It is initialized to ``UNKNOWN_GROUP_CODE`` (``-1.0``) and MUST be fitted strictly
       inside each training fold via :class:`StratigraphicGroupEncoder`.
    3. **Application scope**: per-well P5/P95 normalization and centered rolling windows
       assume complete open-hole logs (**offline full-well interpretation**, NOT real-time LWD).
    """
    df = all_df.copy()
    df["WELL_STR"] = df["WELL"].astype(str)
    df = df.sort_values(["WELL_STR", "DEPTH_MD"]).reset_index(drop=True)
    df = clean_log_outliers(df)

    # Log-transformed resistivities (safe against non-positive readings)
    with np.errstate(divide="ignore", invalid="ignore"):
        rdep = pd.to_numeric(df["RDEP"], errors="coerce").to_numpy(dtype=np.float32)
        rmed = pd.to_numeric(df["RMED"], errors="coerce").to_numpy(dtype=np.float32)
        df["LOG10_RDEP"] = np.where(rdep > 0, np.log10(rdep), np.nan).astype(np.float32)
        df["LOG10_RMED"] = np.where(rmed > 0, np.log10(rmed), np.nan).astype(np.float32)

    # Rock-physics interaction features (label-free)
    df["LOG10_RDEP_RMED_DIFF"] = (df["LOG10_RDEP"] - df["LOG10_RMED"]).astype(np.float32)
    df["ND_CROSSOVER"] = (
        (2.95 - (df["NPHI"] + 0.15) / 0.60) - df["RHOB"]
    ).astype(np.float32)
    df["PHI_D_APPROX"] = np.clip((2.65 - df["RHOB"]) / 1.65, -0.1, 0.6).astype(np.float32)

    # Per-well calibration-drift normalization (label-free, offline full-well scope)
    grp_w = df.groupby("WELL_STR", sort=False)
    gr_p5 = grp_w["GR"].transform(lambda s: np.nanpercentile(s, 5) if s.notna().any() else np.nan)
    gr_p95 = grp_w["GR"].transform(lambda s: np.nanpercentile(s, 95) if s.notna().any() else np.nan)
    denom = np.maximum(gr_p95 - gr_p5, 1.0)
    df["GR_NORM_WELL"] = np.clip((df["GR"] - gr_p5) / denom, -0.5, 2.0).astype(np.float32)
    rhob_med = grp_w["RHOB"].transform("median")
    df["RHOB_DEV_WELL"] = (df["RHOB"] - rhob_med).astype(np.float32)

    # Vertical stratigraphic context (strictly within each well AND contiguous depth segment)
    df["DEPTH_SEG_ID"] = assign_depth_segments(
        df, well_col="WELL_STR", depth_col="DEPTH_MD", gap_threshold_m=gap_threshold_m
    )
    grp_seg = df.groupby(["WELL_STR", "DEPTH_SEG_ID"], sort=False)

    short_cols: list[str] = []
    for col in ("GR", "RHOB", "NPHI", "DTC", "LOG10_RDEP"):
        m_name = f"{col}_roll11_mean"
        s_name = f"{col}_roll11_std"
        df[m_name] = (
            grp_seg[col]
            .transform(lambda s: s.rolling(window=11, center=True, min_periods=1).mean())
            .astype(np.float32)
        )
        df[s_name] = (
            grp_seg[col]
            .transform(lambda s: s.rolling(window=11, center=True, min_periods=1).std())
            .astype(np.float32)
        )
        short_cols.extend([m_name, s_name])

    df["GR_roll51_mean"] = (
        grp_seg["GR"]
        .transform(lambda s: s.rolling(window=51, center=True, min_periods=1).mean())
        .astype(np.float32)
    )
    df["GR_TREND_51"] = (df["GR_roll11_mean"] - df["GR_roll51_mean"]).astype(np.float32)

    # Placeholder only — MUST be fitted inside each CV training fold by StratigraphicGroupEncoder
    df["GROUP_CODE"] = np.float32(UNKNOWN_GROUP_CODE)

    geo_features = RAW_FEATURES + [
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

    leaked = FORBIDDEN_FEATURE_COLS.intersection(set(RAW_FEATURES) | set(geo_features))
    assert not leaked, f"Forbidden label/confidence columns leaked into features: {sorted(leaked)}"

    keep_cols = [
        "WELL_STR",
        "DEPTH_SEG_ID",
        "GROUP",
        "LITHOLOGY_CODE",
        "CONFIDENCE",
        "BS",
        *geo_features,
    ]
    out = df[keep_cols].copy()
    assert not out.columns.duplicated().any(), "Duplicate columns in feature table!"
    for c in RAW_FEATURES:
        out[c] = out[c].astype(np.float32)
    group_meta = {"encoding_policy": "fitted_per_training_fold_via_StratigraphicGroupEncoder"}
    return out, RAW_FEATURES.copy(), geo_features, group_meta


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
    all_df: pd.DataFrame,
    penalty_matrix_df: pd.DataFrame,
    showcase_well: str = SHOWCASE_WELL,
    use_cache: bool = True,
    random_state: int = int(EXPERIMENT_CONFIG["random_state"]),
    splits_manifest_path: Path | None = CV_WELL_SPLITS_PATH,
    force_new_splits: bool = False,
) -> dict:
    """Execute controlled V2.0 leakage audit, 5-fold blind-well CV, SHAP, and error audit."""
    if use_cache and PHASE3_CACHE_PATH.exists():
        with open(PHASE3_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    validate_scoring_matrix_alignment(penalty_matrix_df)

    t_start = time.time()
    penalty_matrix_np = penalty_matrix_df.to_numpy(dtype=np.float64)
    n_splits = int(EXPERIMENT_CONFIG["n_splits"])
    xgb_params_base = dict(EXPERIMENT_CONFIG["xgb_controlled_params"])
    rf_params_base = dict(EXPERIMENT_CONFIG["rf_baseline_params"])
    lr_params_base = dict(EXPERIMENT_CONFIG["lr_baseline_params"])
    sample_weight = EXPERIMENT_CONFIG["sample_weight"]
    if sample_weight is not None:
        raise NotImplementedError("Non-None sample_weight requires explicit V2.0 config update.")

    feat_df, raw_cols, geo_cols, group_meta = build_feature_table(
        all_df, gap_threshold_m=float(EXPERIMENT_CONFIG["rolling_gap_threshold_m"])
    )
    print(
        f"[1/5] Built cleaned feature table: {len(feat_df):,} rows, "
        f"{len(raw_cols)} raw features, {len(geo_cols)} geo+context features ..."
    )
    y_all = feat_df["LITHOLOGY_CODE"].to_numpy(dtype=np.int32)
    grp_names_all = feat_df["GROUP"].to_numpy()
    grp_col_idx = geo_cols.index("GROUP_CODE")
    X_raw = feat_df[raw_cols].to_numpy(dtype=np.float32)
    X_geo_base = feat_df[geo_cols].to_numpy(dtype=np.float32)

    print("[2/5] Running controlled data-leakage audit (Random 5-Fold vs Well-Grouped 5-Fold) ...")
    leakage_df = run_leakage_audit(feat_df, geo_cols, penalty_matrix_np, random_state=random_state)
    print(leakage_df.to_string(index=False))

    folds, well_splits_df = get_or_create_well_splits(
        feat_df=feat_df,
        n_splits=n_splits,
        manifest_path=splits_manifest_path,
        force=force_new_splits,
    )
    print(
        f"[3/5] Running controlled {n_splits}-fold well-grouped blind CV on "
        f"{len(y_all):,} rows ({feat_df['WELL_STR'].nunique()} wells) "
        f"with identical XGB params={xgb_params_base} ..."
    )
    oof_lr = np.empty_like(y_all)
    oof_rf = np.empty_like(y_all)
    oof_xgb_raw = np.empty_like(y_all)
    oof_xgb_geo = np.empty_like(y_all)

    showcase_model = None
    showcase_uniq = None
    showcase_val_idx = None
    showcase_group_map: dict[int, str] = {}
    showcase_X_val_geo = None
    showcase_mask = (feat_df["WELL_STR"] == showcase_well).to_numpy()

    rng = np.random.default_rng(random_state)
    for fold_i, (tr_idx, va_idx) in enumerate(folds, start=1):
        t_f = time.time()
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
        pred_raw, _, _ = _fit_predict_xgb(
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

        has_showcase = bool(showcase_mask[va_idx].any())
        if has_showcase:
            showcase_model = clf_geo
            showcase_uniq = uniq_geo
            showcase_val_idx = va_idx.copy()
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

    print("[4/5] Computing confusion matrix, penalty error pairs, and TreeSHAP ...")
    true_idx_all = np.array([CODE_TO_IDX[int(c)] for c in y_all], dtype=np.int32)
    pred_idx_all = np.array([CODE_TO_IDX[int(c)] for c in oof_xgb_geo], dtype=np.int32)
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

    # Stratified subsample of up to 2,500 blind validation rows for exact TreeSHAP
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
    print(f"  SHAP backend: {shap_backend} ({len(shap_val_pos)} blind rows)")

    print(f"[5/5] Building blind audit DataFrame for showcase well {showcase_well} ...")
    w_mask = showcase_mask
    w_sub = feat_df.loc[w_mask, ["WELL_STR", "DEPTH_MD", "GROUP", "GR", "RHOB", "NPHI", "DTC", "PEF", "CALI", "BS", "LITHOLOGY_CODE"]].copy()
    w_sub = w_sub.rename(columns={"WELL_STR": "WELL"})
    w_sub["PRED_CODE_RAW"] = oof_xgb_raw[w_mask]
    w_sub["PRED_CODE_GEO"] = oof_xgb_geo[w_mask]
    w_true_idx = np.array([CODE_TO_IDX[int(c)] for c in w_sub["LITHOLOGY_CODE"]], dtype=np.int32)
    w_pred_idx = np.array([CODE_TO_IDX[int(c)] for c in w_sub["PRED_CODE_GEO"]], dtype=np.int32)
    w_sub["PENALTY_COST"] = penalty_matrix_np[w_true_idx, w_pred_idx]
    w_sub = w_sub.sort_values("DEPTH_MD").reset_index(drop=True)
    # Add label-free petrophysical candidate-reservoir cutoff flags
    w_sub = evaluate_well_petrophysics(
        w_sub,
        vsh_cutoff=DEFAULT_VSH_CUTOFF,
        phi_cutoff=DEFAULT_PHI_CUTOFF,
        use_label_shale_baseline=False,
    )

    results = {
        "version": "v2.0",
        "experiment_config": EXPERIMENT_CONFIG,
        "well_splits_df": well_splits_df,
        "benchmark_df": benchmark_df,
        "leakage_df": leakage_df,
        "conf_matrix": cm,
        "error_pairs_df": error_pairs_df,
        "shap_global_df": shap_global_df,
        "shap_sand_df": shap_sand_df,
        "shap_lime_df": shap_lime_df,
        "shap_backend": shap_backend,
        "blind_15_9_14_df": w_sub,
        "raw_cols": raw_cols,
        "geo_cols": geo_cols,
        "group_code_map": showcase_group_map,
        "group_meta": group_meta,
        "total_samples": int(len(y_all)),
        "total_wells": int(feat_df["WELL_STR"].nunique()),
        "runtime_sec": round(time.time() - t_start, 1),
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PHASE3_CACHE_PATH, "wb") as f:
        pickle.dump(results, f)
    print(f"[DONE] Phase 3 V2.0 pipeline finished in {results['runtime_sec']}s and cached to {PHASE3_CACHE_PATH}")
    return results
