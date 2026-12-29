"""V2.2 ablation partition, SHETLAND confusion scope, and artifact verification tests."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ablation_v2_2 import (
    ABLATION_GROUPS,
    CLASTIC_3CLASS_CODES,
    NON_EVAPORITE_10CLASS_CODES,
    compute_auxiliary_f1_metrics,
    compute_binary_sandstone_confusion,
)
from src.config import (
    LIMESTONE_CODE,
    OOF_PREDICTIONS_V2_PATH,
    SAND_SHALE_CODE,
    SANDSTONE_CODE,
    SHALE_CODE,
    V2_2_FIGURES_DIR,
    V2_2_MODELS_DIR,
    V2_2_OOF_PATH,
)


def test_ablation_feature_groups_and_d_vs_e_isolation() -> None:
    """Verify exact 5-group feature counts and that E \\ D == {'GROUP_CODE'}."""
    assert len(ABLATION_GROUPS["A"]) == 10
    assert len(ABLATION_GROUPS["B"]) == 15
    assert len(ABLATION_GROUPS["C"]) == 22
    assert len(ABLATION_GROUPS["D"]) == 27
    assert len(ABLATION_GROUPS["E"]) == 28
    assert set(ABLATION_GROUPS["E"]) - set(ABLATION_GROUPS["D"]) == {"GROUP_CODE"}
    assert "GROUP_CODE" not in ABLATION_GROUPS["A"]
    assert "GROUP_CODE" not in ABLATION_GROUPS["B"]
    assert "GROUP_CODE" not in ABLATION_GROUPS["C"]
    assert "GROUP_CODE" not in ABLATION_GROUPS["D"]
    assert len(CLASTIC_3CLASS_CODES) == 3
    assert len(NON_EVAPORITE_10CLASS_CODES) == 10


def test_shetland_interior_confusion_excludes_non_shetland_rows() -> None:
    """SHETLAND interior binary confusion MUST exclude rows outside SHETLAND GP."""
    df = pd.DataFrame(
        {
            "WELL": ["W1"] * 4 + ["W2"] * 2 + ["W3"] * 2,
            "GROUP": ["SHETLAND GP."] * 6 + ["ROGALAND GP."] * 2,
            "TRUE_CODE": [
                SANDSTONE_CODE, SANDSTONE_CODE, LIMESTONE_CODE, SHALE_CODE,
                LIMESTONE_CODE, LIMESTONE_CODE,
                SANDSTONE_CODE, SHALE_CODE,
            ],
            "PRED_X": [
                SANDSTONE_CODE, SHALE_CODE, SANDSTONE_CODE, LIMESTONE_CODE,
                LIMESTONE_CODE, SANDSTONE_CODE,
                SANDSTONE_CODE, SANDSTONE_CODE,
            ],
        }
    )
    res = compute_binary_sandstone_confusion(df, "PRED_X", "shetland_interior_all", group_filter="SHETLAND GP.")
    assert res["n_wells"] == 2
    assert res["n_eval"] == 6
    assert res["tp"] == 1
    assert res["fn"] == 1
    assert res["fp"] == 2
    assert res["tn"] == 2
    assert math.isclose(res["precision"], 1 / 3, rel_tol=1e-9)
    assert math.isclose(res["recall"], 0.5, rel_tol=1e-9)
    assert math.isclose(res["fpr"], 0.5, rel_tol=1e-9)
    assert math.isclose(res["fdr"], 2 / 3, rel_tol=1e-9)
    assert math.isclose(res["balanced_accuracy"], 0.5, rel_tol=1e-9)

    # Zero-sand well (W2 only): recall and balanced_accuracy must be NaN, not 0
    res_z = compute_binary_sandstone_confusion(df, "PRED_X", "zero", group_filter="SHETLAND GP.", well_filter={"W2"})
    assert res_z["n_true_sand"] == 0
    assert math.isnan(res_z["recall"])
    assert math.isnan(res_z["balanced_accuracy"])
    assert math.isclose(res_z["fpr"], 0.5, rel_tol=1e-9)


def test_auxiliary_f1_metrics_hand_calculated() -> None:
    """3-class clastic and 10-class non-evaporite auxiliary F1 must match exact values."""
    y_true = np.array([SANDSTONE_CODE, SAND_SHALE_CODE, SHALE_CODE, 88000, 86000])
    y_pred = np.array([SANDSTONE_CODE, SHALE_CODE, SHALE_CODE, 88000, 86000])
    # Sandstone F1=1.0, Sand/Shale F1=0.0, Shale F1=2/3; Halite & Anhydrite F1=1.0 (excluded from 10-class)
    aux = compute_auxiliary_f1_metrics(y_true, y_pred)
    assert math.isclose(aux["clastic_3class_macro_f1"], (1.0 + 0.0 + 2 / 3) / 3.0, rel_tol=1e-9)
    assert math.isclose(aux["non_evaporite_10class_macro_f1"], (1.0 + 0.0 + 2 / 3) / 10.0, rel_tol=1e-9)


def test_v2_2_persisted_oof_models_and_figures_integrity() -> None:
    """Verify V2.2 OOF aligns 100% with V2.1.1 A/E, plus 15 B/C/D models and 9 figures."""
    assert V2_2_OOF_PATH.exists(), f"Missing V2.2 OOF file: {V2_2_OOF_PATH}"
    oof_ab = pd.read_parquet(V2_2_OOF_PATH).sort_values("SAMPLE_ID").reset_index(drop=True)
    oof_v2 = pd.read_parquet(OOF_PREDICTIONS_V2_PATH).sort_values("SAMPLE_ID").reset_index(drop=True)

    assert len(oof_ab) == len(oof_v2) == 1431383
    assert oof_ab["SAMPLE_ID"].nunique() == len(oof_ab)
    np.testing.assert_array_equal(oof_ab["PRED_A"].to_numpy(), oof_v2["PRED_XGB_RAW"].to_numpy())
    np.testing.assert_array_equal(oof_ab["PRED_E"].to_numpy(), oof_v2["PRED_XGB_GEO"].to_numpy())
    for g in ("A", "B", "C", "D", "E"):
        assert oof_ab[f"PRED_{g}"].notna().all()
        assert oof_ab[f"PENALTY_{g}"].notna().all()

    for g in ("B", "C", "D"):
        for k in range(5):
            assert (V2_2_MODELS_DIR / f"xgb_{g}_fold{k}.json").exists()
            assert (V2_2_MODELS_DIR / f"xgb_{g}_fold{k}_meta.json").exists()

    pngs = sorted(V2_2_FIGURES_DIR.glob("*.png"))
    assert len(pngs) == 9
