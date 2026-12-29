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

from src.config import LITHOLOGY_INFO, PROCESSED_DIR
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

PHASE3_CACHE_PATH = PROCESSED_DIR / "phase3_results.pkl"


def evaluate_predictions(
    y_true_codes: np.ndarray,
    y_pred_codes: np.ndarray,
    penalty_matrix_np: np.ndarray,
) -> dict[str, float]:
    """Compute accuracy, F1 metrics (weighted, macro, sandstone), and FORCE penalty score."""
    true_idx = np.array([CODE_TO_IDX[int(c)] for c in y_true_codes], dtype=np.int32)
    pred_idx = np.array([CODE_TO_IDX[int(c)] for c in y_pred_codes], dtype=np.int32)
    penalties = penalty_matrix_np[true_idx, pred_idx]
    mean_penalty = float(np.mean(penalties))

    sand_f1 = float(
        f1_score(y_true_codes == 30000, y_pred_codes == 30000, zero_division=0)
    )
    return {
        "accuracy": float(accuracy_score(y_true_codes, y_pred_codes)),
        "weighted_f1": float(
            f1_score(y_true_codes, y_pred_codes, average="weighted", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(
                y_true_codes,
                y_pred_codes,
                labels=SCORING_CODE_ORDER,
                average="macro",
                zero_division=0,
            )
        ),
        "sandstone_f1": sand_f1,
        "mean_penalty": mean_penalty,
        "force_score": -mean_penalty,
    }


def build_feature_table(
    all_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], dict[int, str]]:
    """Clean physical outliers and engineer petrophysical + stratigraphic context features."""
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

    # Rock-physics interaction features
    df["LOG10_RDEP_RMED_DIFF"] = (df["LOG10_RDEP"] - df["LOG10_RMED"]).astype(np.float32)
    df["ND_CROSSOVER"] = (
        (2.95 - (df["NPHI"] + 0.15) / 0.60) - df["RHOB"]
    ).astype(np.float32)
    df["PHI_D_APPROX"] = np.clip((2.65 - df["RHOB"]) / 1.65, -0.1, 0.6).astype(np.float32)

    # Per-well calibration-drift normalization
    grp_w = df.groupby("WELL_STR", sort=False)
    gr_p5 = grp_w["GR"].transform(lambda s: np.nanpercentile(s, 5) if s.notna().any() else np.nan)
    gr_p95 = grp_w["GR"].transform(lambda s: np.nanpercentile(s, 95) if s.notna().any() else np.nan)
    denom = np.maximum(gr_p95 - gr_p5, 1.0)
    df["GR_NORM_WELL"] = np.clip((df["GR"] - gr_p5) / denom, -0.5, 2.0).astype(np.float32)
    rhob_med = grp_w["RHOB"].transform("median")
    df["RHOB_DEV_WELL"] = (df["RHOB"] - rhob_med).astype(np.float32)

    # Vertical stratigraphic context (strictly within each well — never crosses well boundaries)
    short_cols: list[str] = []
    for col in ("GR", "RHOB", "NPHI", "DTC", "LOG10_RDEP"):
        m_name = f"{col}_roll11_mean"
        s_name = f"{col}_roll11_std"
        df[m_name] = (
            grp_w[col]
            .transform(lambda s: s.rolling(window=11, center=True, min_periods=1).mean())
            .astype(np.float32)
        )
        df[s_name] = (
            grp_w[col]
            .transform(lambda s: s.rolling(window=11, center=True, min_periods=1).std())
            .astype(np.float32)
        )
        short_cols.extend([m_name, s_name])

    df["GR_roll51_mean"] = (
        grp_w["GR"]
        .transform(lambda s: s.rolling(window=51, center=True, min_periods=1).mean())
        .astype(np.float32)
    )
    df["GR_TREND_51"] = (df["GR_roll11_mean"] - df["GR_roll51_mean"]).astype(np.float32)

    # Deterministic integer encoding of NPD stratigraphic group
    group_names = sorted(df["GROUP"].astype(str).unique())
    name_to_id = {g: i for i, g in enumerate(group_names)}
    group_code_map = {i: g for i, g in enumerate(group_names)}
    df["GROUP_CODE"] = df["GROUP"].astype(str).map(name_to_id).astype(np.float32)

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

    keep_cols = [
        "WELL_STR",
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
    return out, RAW_FEATURES.copy(), geo_features, group_code_map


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
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare naive random K-Fold (data leakage) vs well-grouped blind K-Fold."""
    sub = feat_df.iloc[::3].reset_index(drop=True)
    X = sub[geo_cols].to_numpy(dtype=np.float32)
    y = sub["LITHOLOGY_CODE"].to_numpy(dtype=np.int32)
    groups = sub["WELL_STR"].to_numpy()

    params = dict(
        n_estimators=120,
        max_depth=6,
        learning_rate=0.12,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
    )

    records = []
    for label, splitter in [
        ("随机 5 折 (存在同井泄露)", StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)),
        ("按井分组 5 折 (严格盲井)", StratifiedGroupKFold(n_splits=5)),
    ]:
        oof = np.empty_like(y)
        splits = (
            splitter.split(X, y)
            if isinstance(splitter, StratifiedKFold)
            else splitter.split(X, y, groups)
        )
        for tr_idx, va_idx in splits:
            pred, _, _ = _fit_predict_xgb(X[tr_idx], y[tr_idx], X[va_idx], **params)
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
    showcase_well: str = "15/9-14",
    use_cache: bool = True,
    random_state: int = 42,
) -> dict:
    """Execute full leakage audit, 5-fold blind-well CV across 4 models, SHAP, and error audit."""
    if use_cache and PHASE3_CACHE_PATH.exists():
        with open(PHASE3_CACHE_PATH, "rb") as f:
            return pickle.load(f)

    t_start = time.time()
    penalty_matrix_np = penalty_matrix_df.to_numpy(dtype=np.float64)

    print("[1/5] Building cleaned feature table (27 geological + context features) ...")
    feat_df, raw_cols, geo_cols, group_code_map = build_feature_table(all_df)
    y_all = feat_df["LITHOLOGY_CODE"].to_numpy(dtype=np.int32)
    groups = feat_df["WELL_STR"].to_numpy()
    X_raw = feat_df[raw_cols].to_numpy(dtype=np.float32)
    X_geo = feat_df[geo_cols].to_numpy(dtype=np.float32)

    print("[2/5] Running controlled data-leakage audit (Random 5-Fold vs Well-Grouped 5-Fold) ...")
    leakage_df = run_leakage_audit(feat_df, geo_cols, penalty_matrix_np, random_state=random_state)
    print(leakage_df.to_string(index=False))

    print("[3/5] Running 5-fold StratifiedGroupKFold blind-well benchmark on all 1,431,383 rows ...")
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_lr = np.empty_like(y_all)
    oof_rf = np.empty_like(y_all)
    oof_xgb_raw = np.empty_like(y_all)
    oof_xgb_geo = np.empty_like(y_all)

    showcase_model = None
    showcase_uniq = None
    showcase_val_idx = None
    showcase_mask = (feat_df["WELL_STR"] == showcase_well).to_numpy()

    rng = np.random.default_rng(random_state)
    for fold_i, (tr_idx, va_idx) in enumerate(sgkf.split(X_geo, y_all, groups), start=1):
        t_f = time.time()
        # Deterministic subsample for Logistic Regression only (still evaluated on 100% blind fold)
        lr_cap = min(150_000, len(tr_idx))
        lr_sub = rng.choice(tr_idx, size=lr_cap, replace=False)
        lr_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(max_iter=200, random_state=random_state)),
            ]
        )
        lr_pipe.fit(X_raw[lr_sub], y_all[lr_sub])
        oof_lr[va_idx] = lr_pipe.predict(X_raw[va_idx])

        # Random Forest on raw logs (max_samples=0.25 keeps speed crisp while seeing full fold)
        imp_rf = SimpleImputer(strategy="median")
        X_tr_rf = imp_rf.fit_transform(X_raw[tr_idx])
        X_va_rf = imp_rf.transform(X_raw[va_idx])
        rf_clf = RandomForestClassifier(
            n_estimators=70,
            max_depth=16,
            min_samples_leaf=10,
            max_samples=0.25,
            n_jobs=-1,
            random_state=random_state + fold_i,
        )
        rf_clf.fit(X_tr_rf, y_all[tr_idx])
        oof_rf[va_idx] = rf_clf.predict(X_va_rf)

        # XGBoost on raw point logs (100% of fold)
        pred_raw, _, _ = _fit_predict_xgb(
            X_raw[tr_idx],
            y_all[tr_idx],
            X_raw[va_idx],
            n_estimators=160,
            max_depth=6,
            learning_rate=0.10,
            subsample=0.8,
            colsample_bytree=0.8,
            max_bin=256,
            random_state=random_state + fold_i,
        )
        oof_xgb_raw[va_idx] = pred_raw

        # XGBoost with geological context & petrophysics (100% of fold)
        pred_geo, clf_geo, uniq_geo = _fit_predict_xgb(
            X_geo[tr_idx],
            y_all[tr_idx],
            X_geo[va_idx],
            n_estimators=200,
            max_depth=6,
            learning_rate=0.10,
            subsample=0.8,
            colsample_bytree=0.8,
            max_bin=256,
            random_state=random_state + fold_i,
        )
        oof_xgb_geo[va_idx] = pred_geo

        has_showcase = bool(showcase_mask[va_idx].any())
        if has_showcase:
            showcase_model = clf_geo
            showcase_uniq = uniq_geo
            showcase_val_idx = va_idx.copy()

        print(f"  Fold {fold_i}/5 done in {time.time() - t_f:.1f}s (blind showcase well in fold: {has_showcase})")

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

    # Stratified subsample of 2,500 blind validation rows for fast exact TreeSHAP
    val_df = feat_df.iloc[showcase_val_idx]
    shap_idx_list = []
    per_cls_cap = 280
    for code in SCORING_CODE_ORDER:
        c_idx = val_df.index[val_df["LITHOLOGY_CODE"] == code].to_numpy()
        if len(c_idx) > 0:
            take = min(per_cls_cap, len(c_idx))
            shap_idx_list.append(rng.choice(c_idx, size=take, replace=False))
    shap_global_idx = np.concatenate(shap_idx_list)
    if len(shap_global_idx) > 2500:
        shap_global_idx = rng.choice(shap_global_idx, size=2500, replace=False)

    shap_global_df, shap_sand_df, shap_lime_df, shap_backend = _compute_shap_summary(
        model=showcase_model,
        X_sample=X_geo[shap_global_idx],
        y_sample_codes=y_all[shap_global_idx],
        uniq_classes=showcase_uniq,
        feature_names=geo_cols,
    )
    print(f"  SHAP backend: {shap_backend} ({len(shap_global_idx)} blind rows)")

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
    # Add Phase 2 deterministic cutoff flags for direct apples-to-apples comparison
    w_sub = evaluate_well_petrophysics(w_sub, vsh_cutoff=0.40, phi_cutoff=0.10)

    results = {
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
        "group_code_map": group_code_map,
        "total_samples": int(len(y_all)),
        "total_wells": int(feat_df["WELL_STR"].nunique()),
        "runtime_sec": round(time.time() - t_start, 1),
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PHASE3_CACHE_PATH, "wb") as f:
        pickle.dump(results, f)
    print(f"[DONE] Phase 3 pipeline finished in {results['runtime_sec']}s and cached to {PHASE3_CACHE_PATH}")
    return results
