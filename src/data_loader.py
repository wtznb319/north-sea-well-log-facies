"""Load, parse, quality-check, and cache the FORCE 2020 Norwegian Sea well-log dataset."""

from __future__ import annotations

from pathlib import Path

import lasio
import numpy as np
import pandas as pd

from src.config import (
    CASING_XLSX,
    CORE_CURVES,
    COVERAGE_CURVES,
    EXTENDED_CURVES,
    FORMATIONS_XLSX,
    GROUPS_XLSX,
    LAS_DIR,
    LITHOLOGY_INFO,
    PHYSICAL_QC_BOUNDS,
    PROCESSED_DIR,
    SCORING_MATRIX_XLSX,
)

SUMMARY_CACHE_PATH = PROCESSED_DIR / "well_summary.csv"
LABELED_CACHE_PATH = PROCESSED_DIR / "all_wells_labeled.pkl"
CURVE_COVERAGE_CACHE_PATH = PROCESSED_DIR / "curve_coverage.csv"


def list_las_files(las_dir: Path = LAS_DIR) -> list[Path]:
    """Return sorted unique .las file paths under ``las_dir``."""
    found = list(las_dir.rglob("*.las")) + list(las_dir.rglob("*.LAS"))
    unique_paths = sorted({p.resolve() for p in found}, key=lambda p: p.name.lower())
    return unique_paths


def well_id_from_path(path: Path) -> str:
    """Convert filename like ``15_9-14.las`` to NPD well identifier ``15/9-14``."""
    return path.stem.replace("_", "/")


def find_well_las_path(well_id: str, las_dir: Path = LAS_DIR) -> Path:
    """Find the .las file matching a well identifier (e.g. ``'15/9-14'`` or ``'15_9-14'``)."""
    target = well_id.strip().replace("/", "_").lower()
    for path in list_las_files(las_dir):
        if path.stem.lower() == target:
            return path
    raise FileNotFoundError(f"Could not find .las file for well '{well_id}' in {las_dir}")


def load_lithostratigraphy(level: str = "group") -> pd.DataFrame:
    """Load NPD lithostratigraphy tops at group or member/formation level.

    Parameters
    ----------
    level : {"group", "formation"}
        Choose ``"group"`` for group-level tops or ``"formation"`` for formation/member tops.
    """
    if level == "group":
        path = GROUPS_XLSX
    elif level == "formation":
        path = FORMATIONS_XLSX
    else:
        raise ValueError(f"Unsupported level '{level}'. Expected 'group' or 'formation'.")

    df = pd.read_excel(path)
    df["Well identifier"] = df["Well identifier"].astype(str).str.strip()
    df["MD"] = pd.to_numeric(df["MD"], errors="coerce")
    df = df.dropna(subset=["MD"]).copy()

    raw_name = df["HorizonName"].fillna(df["Surface"]).astype(str).str.strip()
    df["GROUP_NAME"] = raw_name.str.replace(r"\s+Top$", "", regex=True).str.strip()
    df["WELL"] = df["Well identifier"]
    return df.sort_values(["WELL", "MD"]).reset_index(drop=True)


def load_casing_depths() -> pd.DataFrame:
    """Load NPD casing shoe depth records."""
    df = pd.read_excel(CASING_XLSX)
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    if "Well identifier" in df.columns:
        df["Well identifier"] = df["Well identifier"].astype(str).str.strip()
    if "MD" in df.columns:
        df["MD"] = pd.to_numeric(df["MD"], errors="coerce")
    return df


def load_scoring_matrix() -> pd.DataFrame:
    """Parse the official FORCE 2020 12x12 lithology penalty matrix from Excel."""
    raw = pd.read_excel(SCORING_MATRIX_XLSX, sheet_name="scoring matrix", header=None)
    # Header names sit on row 13 cols 3..14; row labels on rows 14..25 col 2
    col_names = [str(v).strip() for v in raw.iloc[13, 3:15].tolist()]
    row_names = [str(v).strip() for v in raw.iloc[14:26, 2].tolist()]
    values = raw.iloc[14:26, 3:15].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    matrix = pd.DataFrame(values, index=row_names, columns=col_names)
    matrix.index.name = "True \\ Predicted"
    return matrix


def assign_stratigraphic_group(
    well_df: pd.DataFrame,
    group_tops_df: pd.DataFrame,
    well_id: str,
) -> pd.DataFrame:
    """Attach a stratigraphic ``GROUP`` column using backward as-of merge on measured depth."""
    out = well_df.copy()
    tops = group_tops_df[group_tops_df["WELL"] == well_id].copy()
    if tops.empty:
        out["GROUP"] = "UNKNOWN"
        return out

    tops = (
        tops[["MD", "GROUP_NAME"]]
        .dropna(subset=["MD"])
        .assign(MD=lambda d: d["MD"].astype(float))
        .sort_values("MD")
        .drop_duplicates(subset=["MD"], keep="last")
        .reset_index(drop=True)
    )

    valid_mask = out["DEPTH_MD"].notna()
    out["GROUP"] = "UNKNOWN"
    if not valid_mask.any():
        return out

    left = (
        out.loc[valid_mask, ["DEPTH_MD"]]
        .assign(_orig_idx=out.index[valid_mask], DEPTH_MD=lambda d: d["DEPTH_MD"].astype(float))
        .sort_values("DEPTH_MD")
    )
    merged = pd.merge_asof(
        left,
        tops,
        left_on="DEPTH_MD",
        right_on="MD",
        direction="backward",
    )
    merged["GROUP_NAME"] = merged["GROUP_NAME"].fillna("UNKNOWN")
    out.loc[merged["_orig_idx"].to_numpy(), "GROUP"] = merged["GROUP_NAME"].to_numpy()
    return out


def _map_lithology_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add standardized nullable Int64 lithology code plus English and Chinese names."""
    col = "FORCE_2020_LITHOFACIES_LITHOLOGY"
    if col in df.columns:
        numeric = pd.to_numeric(df[col], errors="coerce").round()
        df["LITHOLOGY_CODE"] = numeric.astype("Int64")
        en_map = {k: v["en"] for k, v in LITHOLOGY_INFO.items()}
        cn_map = {k: v["cn"] for k, v in LITHOLOGY_INFO.items()}
        df["LITHOLOGY_EN"] = df["LITHOLOGY_CODE"].map(en_map).astype("object")
        df["LITHOLOGY_CN"] = df["LITHOLOGY_CODE"].map(cn_map).astype("object")
    else:
        df["LITHOLOGY_CODE"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
        df["LITHOLOGY_EN"] = pd.Series(pd.NA, index=df.index, dtype="object")
        df["LITHOLOGY_CN"] = pd.Series(pd.NA, index=df.index, dtype="object")
    return df


def attach_sample_id(df: pd.DataFrame, well_id: str | None = None) -> pd.DataFrame:
    """Attach a deterministic, globally unique ``SAMPLE_ID`` traceable to raw LAS rows.

    Format: ``"<WELL>::<LAS_ROW_IDX:06d>"``. If a valid unique ``SAMPLE_ID`` already
    exists, it is preserved untouched.
    """
    out = df.copy()
    if (
        "SAMPLE_ID" in out.columns
        and out["SAMPLE_ID"].notna().all()
        and out["SAMPLE_ID"].nunique() == len(out)
    ):
        if "LAS_ROW_IDX" not in out.columns:
            out["LAS_ROW_IDX"] = np.arange(len(out), dtype=np.int64)
        return out

    if well_id is not None:
        well_series = pd.Series([str(well_id)] * len(out), index=out.index)
    elif "WELL_STR" in out.columns:
        well_series = out["WELL_STR"].astype(str)
    elif "WELL" in out.columns:
        well_series = out["WELL"].astype(str)
    else:
        well_series = pd.Series(["UNKNOWN"] * len(out), index=out.index)

    if "LAS_ROW_IDX" in out.columns and out["LAS_ROW_IDX"].notna().all():
        row_idx = pd.to_numeric(out["LAS_ROW_IDX"], errors="raise").astype(np.int64).to_numpy()
    else:
        # Deterministic per-well 0-based row counter preserving current order
        row_idx = well_series.groupby(well_series, sort=False).cumcount().to_numpy(dtype=np.int64)
        out["LAS_ROW_IDX"] = row_idx

    sids = [f"{w}::{int(i):06d}" for w, i in zip(well_series.to_numpy(), row_idx)]
    if len(set(sids)) != len(sids):
        # Fallback if duplicate LAS_ROW_IDX existed within the same well
        row_idx = well_series.groupby(well_series, sort=False).cumcount().to_numpy(dtype=np.int64)
        out["LAS_ROW_IDX"] = row_idx
        sids = [f"{w}::{int(i):06d}" for w, i in zip(well_series.to_numpy(), row_idx)]
    out["SAMPLE_ID"] = sids
    return out


def load_single_well(
    well_id_or_path: str | Path,
    group_tops_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Read one FORCE 2020 ``.las`` file into a clean, depth-sorted DataFrame."""
    if isinstance(well_id_or_path, Path):
        path = well_id_or_path
    else:
        candidate = Path(well_id_or_path)
        path = candidate if candidate.exists() else find_well_las_path(str(well_id_or_path))

    well_id = well_id_from_path(path)
    las = lasio.read(path)
    df = las.df().reset_index()
    # Record original LAS row index BEFORE any sorting so SAMPLE_ID traces back exactly
    raw_row_idx = np.arange(len(df), dtype=np.int64)

    # Keep known extended columns when present, plus normalize DEPTH_MD
    keep_cols = [c for c in EXTENDED_CURVES if c in df.columns]
    df = df[keep_cols].copy()
    df["LAS_ROW_IDX"] = raw_row_idx

    if "DEPTH_MD" in df.columns and "DEPT" in df.columns:
        df["DEPTH_MD"] = pd.to_numeric(df["DEPTH_MD"], errors="coerce").fillna(
            pd.to_numeric(df["DEPT"], errors="coerce")
        )
    elif "DEPT" in df.columns:
        df["DEPTH_MD"] = pd.to_numeric(df["DEPT"], errors="coerce")
    elif "DEPTH_MD" in df.columns:
        df["DEPTH_MD"] = pd.to_numeric(df["DEPTH_MD"], errors="coerce")

    df = df.sort_values("DEPTH_MD", kind="mergesort").reset_index(drop=True)
    df["WELL"] = well_id
    df = attach_sample_id(df, well_id=well_id)

    if "FORCE_2020_LITHOFACIES_CONFIDENCE" in df.columns:
        df["CONFIDENCE"] = pd.to_numeric(df["FORCE_2020_LITHOFACIES_CONFIDENCE"], errors="coerce")

    df = _map_lithology_labels(df)

    if group_tops_df is not None:
        df = assign_stratigraphic_group(df, group_tops_df, well_id)

    return df


def build_or_load_dataset_cache(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build or load cached per-well QC summary and combined labeled DataFrame.

    Returns
    -------
    well_summary_df : pd.DataFrame
        One row per well (118 wells) with spatial coordinates, curve coverage, and QC flags.
    all_labeled_df : pd.DataFrame
        All labeled depth samples concatenated across 118 wells (compact float32 curves).
    """
    if (
        not force
        and SUMMARY_CACHE_PATH.exists()
        and LABELED_CACHE_PATH.exists()
        and CURVE_COVERAGE_CACHE_PATH.exists()
    ):
        well_summary_df = pd.read_csv(SUMMARY_CACHE_PATH)
        all_labeled_df = pd.read_pickle(LABELED_CACHE_PATH)
        return well_summary_df, all_labeled_df

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    group_tops = load_lithostratigraphy(level="group")
    las_files = list_las_files()

    summary_rows: list[dict] = []
    labeled_chunks: list[pd.DataFrame] = []
    well_presence_counts: dict[str, int] = {c: 0 for c in COVERAGE_CURVES}

    compact_curve_cols = [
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
        "CONFIDENCE",
    ]

    for path in las_files:
        well_id = well_id_from_path(path)
        las = lasio.read(path)
        raw_df = las.df().reset_index()
        raw_df["LAS_ROW_IDX"] = np.arange(len(raw_df), dtype=np.int64)
        mnemonics = [c.mnemonic for c in las.curves]
        for c in COVERAGE_CURVES:
            if c in mnemonics:
                well_presence_counts[c] += 1

        # Build normalized DataFrame
        if "DEPTH_MD" in raw_df.columns and "DEPT" in raw_df.columns:
            depth_md = pd.to_numeric(raw_df["DEPTH_MD"], errors="coerce").fillna(
                pd.to_numeric(raw_df["DEPT"], errors="coerce")
            )
        elif "DEPT" in raw_df.columns:
            depth_md = pd.to_numeric(raw_df["DEPT"], errors="coerce")
        else:
            depth_md = pd.to_numeric(raw_df.get("DEPTH_MD"), errors="coerce")

        raw_df["DEPTH_MD"] = depth_md
        raw_df["WELL"] = well_id
        raw_df = attach_sample_id(raw_df, well_id=well_id)
        if "FORCE_2020_LITHOFACIES_CONFIDENCE" in raw_df.columns:
            raw_df["CONFIDENCE"] = pd.to_numeric(
                raw_df["FORCE_2020_LITHOFACIES_CONFIDENCE"], errors="coerce"
            )
        else:
            raw_df["CONFIDENCE"] = np.nan

        raw_df = _map_lithology_labels(raw_df)
        labeled = raw_df[raw_df["LITHOLOGY_CODE"].notna()].copy()

        # Assign stratigraphic group on labeled samples
        labeled = assign_stratigraphic_group(labeled, group_tops, well_id)

        # Compute per-well QC summary
        row: dict[str, object] = {
            "well_id": well_id,
            "file": path.name,
            "well_header": str(las.well.WELL.value) if "WELL" in las.well else "",
            "n_rows": int(len(raw_df)),
            "labeled_rows": int(len(labeled)),
            "depth_min": float(raw_df["DEPTH_MD"].min()),
            "depth_max": float(raw_df["DEPTH_MD"].max()),
            "labeled_depth_min": float(labeled["DEPTH_MD"].min()) if len(labeled) else np.nan,
            "labeled_depth_max": float(labeled["DEPTH_MD"].max()) if len(labeled) else np.nan,
            "x_loc": float(raw_df["X_LOC"].dropna().median()) if "X_LOC" in raw_df.columns and raw_df["X_LOC"].notna().any() else np.nan,
            "y_loc": float(raw_df["Y_LOC"].dropna().median()) if "Y_LOC" in raw_df.columns and raw_df["Y_LOC"].notna().any() else np.nan,
            "n_curves": int(len(mnemonics)),
            "n_lith_classes": int(labeled["LITHOLOGY_CODE"].nunique()) if len(labeled) else 0,
            "dominant_lith_cn": str(labeled["LITHOLOGY_CN"].mode().iloc[0]) if len(labeled) else "",
        }

        core_cov_vals = []
        for c in CORE_CURVES:
            cov = float(labeled[c].notna().mean()) if (c in labeled.columns and len(labeled)) else 0.0
            row[f"{c}_cov"] = round(cov, 4)
            core_cov_vals.append(cov)
        row["avg_core_cov"] = round(float(np.mean(core_cov_vals)), 4)

        # Physical outlier counts within labeled samples
        for c, (low, high) in PHYSICAL_QC_BOUNDS.items():
            if c in labeled.columns:
                vals = pd.to_numeric(labeled[c], errors="coerce")
                row[f"{c}_oob"] = int(((vals < low) | (vals > high)).sum())
            else:
                row[f"{c}_oob"] = 0
        summary_rows.append(row)

        # Pack compact float32 chunk for all_wells_labeled.pkl (preserving traceable SAMPLE_ID)
        chunk = pd.DataFrame(index=labeled.index)
        chunk["SAMPLE_ID"] = labeled["SAMPLE_ID"].astype(str)
        chunk["LAS_ROW_IDX"] = labeled["LAS_ROW_IDX"].astype("int64")
        chunk["WELL"] = well_id
        for c in compact_curve_cols:
            if c in labeled.columns:
                chunk[c] = pd.to_numeric(labeled[c], errors="coerce").astype("float32")
            else:
                chunk[c] = np.float32(np.nan)
        chunk["LITHOLOGY_CODE"] = labeled["LITHOLOGY_CODE"].astype("int32")
        chunk["GROUP"] = labeled["GROUP"].astype("category")
        labeled_chunks.append(chunk)

    well_summary_df = pd.DataFrame(summary_rows).sort_values("well_id").reset_index(drop=True)
    all_labeled_df = pd.concat(labeled_chunks, ignore_index=True)
    all_labeled_df["WELL"] = all_labeled_df["WELL"].astype("category")
    all_labeled_df["GROUP"] = all_labeled_df["GROUP"].astype("category")

    # Save curve coverage summary table (well-level and sample-level)
    cov_rows = []
    n_wells = len(well_summary_df)
    n_samples = len(all_labeled_df)
    for c in COVERAGE_CURVES:
        well_pct = well_presence_counts[c] / n_wells * 100.0
        sample_pct = float(all_labeled_df[c].notna().mean() * 100.0) if c in all_labeled_df.columns else 0.0
        oob_pct = 0.0
        if c in PHYSICAL_QC_BOUNDS and c in all_labeled_df.columns:
            low, high = PHYSICAL_QC_BOUNDS[c]
            s = all_labeled_df[c].dropna()
            if len(s):
                oob_pct = float(((s < low) | (s > high)).mean() * 100.0)
        cov_rows.append(
            {
                "curve": c,
                "wells_with_curve": well_presence_counts[c],
                "well_coverage_pct": round(well_pct, 2),
                "sample_coverage_pct": round(sample_pct, 2),
                "oob_pct_of_valid": round(oob_pct, 4),
            }
        )
    cov_df = pd.DataFrame(cov_rows)

    well_summary_df.to_csv(SUMMARY_CACHE_PATH, index=False, encoding="utf-8-sig")
    cov_df.to_csv(CURVE_COVERAGE_CACHE_PATH, index=False, encoding="utf-8-sig")
    all_labeled_df.to_pickle(LABELED_CACHE_PATH)

    return well_summary_df, all_labeled_df


def load_curve_coverage_summary() -> pd.DataFrame:
    """Load cached curve coverage table created by ``build_or_load_dataset_cache``."""
    return pd.read_csv(CURVE_COVERAGE_CACHE_PATH)
