#!/usr/bin/env python3
"""Reproduce principal and R1 sensitivity survival, calibration, and reclassification analyses.

Implements the complete statistical evaluation pipeline for mSPACE, mSPACE-T2FS, mSPACE-Auto,
the 5-variable Clinical comparator, and 2018 FIGO staging (both binary III-IVA vs IB3-IIB and
granular 8-stage IB3 through IVA):
1. 60-month truncated Harrell's C-index (lifelines concordance rule) with 500-resample (center-stratified)
   paired bootstrap percentile 95% CIs, two-sided normal-theory Wald P-values, and full-precision
   Holm-Bonferroni multiplicity adjustment across primary clinical and binary FIGO comparators;
2. Time-dependent cumulative/dynamic ROC AUC at 36 months (inverse-probability-of-censoring weighted);
3. Calibration slope, 3-year Observed-to-Expected (O:E) ratio with 95% CIs, cumulative-hazard
   calibration offset (gamma_0), and local calibration bands around the 15% and 30% cutoffs;
4. Both Cohort-wide IPCW and Subgroup-KM censoring-adjusted 3-year Decision Curve Analysis (DCA)
   net benefit across 15%, 25%, 30%, and 35% thresholds for mSPACE, Clinical, and Binary FIGO;
5. Clinically interpretable 3x3 risk reclassification tables at 15% and 30% 3-year risk thresholds
   with observed 3-year Kaplan-Meier failure rates (exact Clopper-Pearson upper bounds for zero-event
   cells with follow-up through 36 months) and 3-year categorical NRI;
6. 3x3 risk-stratum migration matrix between manual mSPACE and automated mSPACE-Auto tracking
   crossings of the 30% high-risk boundary;
7. Granular 8-stage 2018 FIGO (IB3, IIA, IIB, IIIA, IIIB, IIIC1, IIIC2, IVA) comparison (500 resamples);
8. Calendar-era (2018-2021 vs 2022-2025) interaction and post-baseline RT-delivery adjusted Cox models;
9. Optional locked training-cohort hemoglobin regression imputation (--impute-missing-hb, Supplementary Table 8);
10. Strictly separated exploratory intercept-only baseline-hazard updating S_{0,recal}(36) = S_0(36)^alpha.

Usage:
    python scripts/reproduce_principal_and_r1_analyses.py --csv path/to/cohort_dataset.csv --out results/
    python scripts/reproduce_principal_and_r1_analyses.py --csv path/to/raw_with_missing_hb.csv --out results/ --impute-missing-hb
    python scripts/reproduce_principal_and_r1_analyses.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

from mspace_msh import load_locked_parameters

RISK_TIERS_CODE = ("Low_<15%", "Intermediate_15-30%", "High_>=30%")
FIGO_8_STAGES = ("IB3", "IIA", "IIB", "IIIA", "IIIB", "IIIC1", "IIIC2", "IVA")
FIGO_STAGE_II_MAX = {"IB3", "IIA", "IIA1", "IIA2", "IIB"}
FIGO_STAGE_III_IVA = {"IIIA", "IIIB", "IIIC", "IIIC1", "IIIC2", "IVA"}
VALID_ALL_FIGO_TOKENS = FIGO_STAGE_II_MAX | FIGO_STAGE_III_IVA

_BINARY_FIGO_LOW_TOKENS = {
    "0", "0.0", "IB3-IIB", "IB3–IIB", "STAGE_IB3_IIB", "STAGE IB3-IIB", "STAGE IB3–IIB",
    "IB3", "IIA", "IIA1", "IIA2", "IIB", "STAGE IB3", "STAGE IIA", "STAGE IIB",
}
_BINARY_FIGO_HIGH_TOKENS = {
    "1", "1.0", "III-IVA", "III–IVA", "STAGE_III_IVA", "STAGE III-IVA", "STAGE III–IVA",
    "III", "IIIA", "IIIB", "IIIC", "IIIC1", "IIIC2", "IVA",
    "STAGE III", "STAGE IIIA", "STAGE IIIB", "STAGE IIIC", "STAGE IIIC1", "STAGE IIIC2", "STAGE IVA",
}


def assign_risk_tier(prob_3yr: np.ndarray) -> np.ndarray:
    """Assign 3-year predicted probabilities to Low (<15%), Intermediate (15-<30%), or High (>=30%)."""
    p = np.asarray(prob_3yr, dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite 3-year predicted risk values encountered before risk-stratum assignment.")
    if np.any((p < -1e-9) | (p > 1.0 + 1e-9)):
        raise ValueError("3-year predicted risk probabilities must lie within [0.0, 1.0].")
    return np.where(p < 0.15, "Low_<15%", np.where(p < 0.30, "Intermediate_15-30%", "High_>=30%"))


def holm_bonferroni_adjust(p_map: Dict[str, float], round_digits: Optional[int] = 4) -> Dict[str, float]:
    """Apply full-precision step-down Holm-Bonferroni adjustment, rounding only at final output."""
    valid = [(k, float(v)) for k, v in p_map.items() if not math.isnan(float(v))]
    out = {k: float("nan") for k in p_map}
    if not valid:
        return out
    valid.sort(key=lambda kv: kv[1])
    m = len(valid)
    running_max = 0.0
    for idx, (k, p_raw) in enumerate(valid):
        adj = min(1.0, p_raw * (m - idx))
        running_max = max(running_max, adj)
        out[k] = round(running_max, round_digits) if round_digits is not None else float(running_max)
    return out


def _parse_t_category(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    if series.isna().any():
        raise ValueError("Missing values detected in 'clinical_t_stage_3cat'.")
    vals = series.astype(str).str.strip().str.replace("–", "-", regex=False)
    allowed = {"T1b3-T2b", "T3", "T4"}
    bad = sorted(set(vals) - allowed)
    if bad:
        raise ValueError(f"Invalid 'clinical_t_stage_3cat' values {bad}; expected {sorted(allowed)}.")
    return (vals == "T3").astype(float).to_numpy(), (vals == "T4").astype(float).to_numpy()


def _parse_nodal_status(series: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    if series.isna().any():
        raise ValueError("Missing values detected in 'lymph_node_status'.")
    vals = series.astype(str).str.strip().str.replace("–", "-", regex=False)
    neg_set = {"NEGATIVE", "N0", "NODE-NEGATIVE", "NODE_NEGATIVE"}
    pel_set = {"PELVIC", "PELVIC_POSITIVE", "PELVIC-POSITIVE", "PELVIC N+"}
    par_set = {"PARA-AORTIC", "PARAAORTIC", "PARAAORTIC_POSITIVE", "PARA-AORTIC_POSITIVE", "PARA_AORTIC", "PARA-AORTIC N+"}
    up = vals.str.upper()
    bad = sorted(set(up) - (neg_set | pel_set | par_set))
    if bad:
        raise ValueError(
            f"Invalid 'lymph_node_status' values {bad}; expected Negative, Pelvic/Pelvic_positive, or Para-aortic/Paraaortic_positive."
        )
    return up.isin(pel_set).astype(float).to_numpy(), up.isin(par_set).astype(float).to_numpy()


def _parse_histology_nonscc(series: pd.Series) -> np.ndarray:
    if series.isna().any():
        raise ValueError("Missing values detected in 'histology'.")
    up = series.astype(str).str.strip().str.replace("–", "-", regex=False).str.upper()
    scc_set = {"SCC", "SQUAMOUS", "SQUAMOUS CELL CARCINOMA"}
    nonscc_set = {"NON_SCC", "NON-SCC", "NONSQUAMOUS", "NON-SQUAMOUS", "ADENOCARCINOMA", "ADENOSQUAMOUS", "ADENOSQUAMOUS CARCINOMA"}
    bad = sorted(set(up) - (scc_set | nonscc_set))
    if bad:
        raise ValueError(f"Invalid 'histology' values {bad}; expected Squamous/SCC or Nonsquamous/Non_SCC/Adenocarcinoma/Adenosquamous.")
    return up.isin(nonscc_set).astype(float).to_numpy()


def _normalize_figo_8stage_series(series: pd.Series) -> pd.Series:
    """Normalize 2018 FIGO stage strings (case-insensitive; IIA1/IIA2 -> IIA; IIIC -> IIIC1) and validate against 8-stage schema."""
    if series.isna().any():
        raise ValueError("Missing values detected in 'figo_2018_stage'.")
    raw = series.astype(str).str.strip().str.upper()
    bad = sorted(set(raw) - VALID_ALL_FIGO_TOKENS)
    if bad:
        raise ValueError(f"Invalid 'figo_2018_stage' values {bad}; expected {sorted(VALID_ALL_FIGO_TOKENS)}.")
    return raw.replace({"IIA1": "IIA", "IIA2": "IIA", "IIIC": "IIIC1"})


def _parse_figo_binary_iii_iva(
    df: pd.DataFrame,
    i_t3: np.ndarray,
    i_t4: np.ndarray,
    i_pelvic: np.ndarray,
    i_para: np.ndarray,
) -> np.ndarray:
    if "figo_binary_iii_iva" in df.columns:
        v = pd.to_numeric(df["figo_binary_iii_iva"], errors="coerce").to_numpy(float)
        if not np.all(np.isin(v, [0.0, 1.0])):
            raise ValueError("Column 'figo_binary_iii_iva' must contain only 0 or 1.")
        return v
    if "figo_2018_stage" in df.columns:
        st = _normalize_figo_8stage_series(df["figo_2018_stage"])
        return st.isin(FIGO_STAGE_III_IVA).astype(float).to_numpy()
    if "figo_binary_group" in df.columns:
        if df["figo_binary_group"].isna().any():
            raise ValueError("Missing values detected in 'figo_binary_group'.")
        up = df["figo_binary_group"].astype(str).str.strip().str.upper()
        bad = sorted(set(up) - (_BINARY_FIGO_LOW_TOKENS | _BINARY_FIGO_HIGH_TOKENS))
        if bad:
            raise ValueError(
                f"Invalid 'figo_binary_group' values {bad}; expected IB3-IIB / Stage_IB3_IIB or III-IVA / Stage_III_IVA (or valid 2018 FIGO stages IB3..IVA)."
            )
        return up.isin(_BINARY_FIGO_HIGH_TOKENS).astype(float).to_numpy()
    return ((i_t3 + i_t4 + i_pelvic + i_para) > 0).astype(float)


def _parse_accrual_era_late(series: pd.Series) -> np.ndarray:
    """Map accrual era labels ('2018-2021' vs '2022-2025') or integer years (2018..2025) to {0.0, 1.0}."""
    if series.isna().any():
        raise ValueError("Missing values detected in accrual/calendar era column.")
    out = np.empty(len(series), dtype=float)
    for idx, raw in enumerate(series):
        s = str(raw).strip().replace("–", "-")
        if s in ("2018-2021", "Early_2018_2021"):
            out[idx] = 0.0
        elif s in ("2022-2025", "Late_2022_2025"):
            out[idx] = 1.0
        else:
            try:
                yr = int(float(s))
            except ValueError as exc:
                raise ValueError(f"Unrecognized calendar_era value {raw!r}; expected '2018-2021', '2022-2025', or year 2018..2025.") from exc
            if 2018 <= yr <= 2021:
                out[idx] = 0.0
            elif 2022 <= yr <= 2025:
                out[idx] = 1.0
            else:
                raise ValueError(f"Calendar year {yr} outside study accrual period 2018-2025.")
    return out


def impute_missing_hemoglobin_from_training_equation(df_in: pd.DataFrame) -> pd.DataFrame:
    """Apply the locked Supplementary Table 8 training-cohort OLS imputation equation for missing baseline Hb.

    Hb [g/dL] = 13.5103 - 0.0096 * Age [y] - 0.1542 * Diameter [cm] - 0.2979 * I(Stage III-IVA) - 0.1216 * I(Nonsquamous)
    """
    df = df_in.copy()
    if "hemoglobin_g_dl" not in df.columns:
        raise ValueError("Column 'hemoglobin_g_dl' is required.")
    hb = pd.to_numeric(df["hemoglobin_g_dl"], errors="coerce")
    miss = hb.isna()
    if not miss.any():
        return df

    age_col = next((c for c in ("age_years", "age") if c in df.columns), None)
    if age_col is None:
        raise ValueError("Missing hemoglobin imputation requires 'age_years' (or 'age') column per Supplementary Table 8.")
    age = pd.to_numeric(df[age_col], errors="coerce").to_numpy(float)
    diam = pd.to_numeric(df["tumor_max_diameter_cm"], errors="coerce").to_numpy(float)
    if not (np.all(np.isfinite(age[miss])) and np.all(np.isfinite(diam[miss])) and np.all(diam[miss] > 0)):
        raise ValueError("Age and positive tumor_max_diameter_cm must be complete to impute missing hemoglobin.")

    i_t3, i_t4 = _parse_t_category(df["clinical_t_stage_3cat"]) if "clinical_t_stage_3cat" in df.columns else (np.zeros(len(df)), np.zeros(len(df)))
    i_pel, i_par = _parse_nodal_status(df["lymph_node_status"]) if "lymph_node_status" in df.columns else (np.zeros(len(df)), np.zeros(len(df)))
    i_nonscc = _parse_histology_nonscc(df["histology"])
    i_stage34 = _parse_figo_binary_iii_iva(df, i_t3, i_t4, i_pel, i_par)

    hb_imp = 13.5103 - 0.0096 * age - 0.1542 * diam - 0.2979 * i_stage34 - 0.1216 * i_nonscc
    hb_out = hb.to_numpy(float)
    hb_out[miss.to_numpy()] = np.round(hb_imp[miss.to_numpy()], 4)
    df["hemoglobin_g_dl"] = hb_out
    return df


def ensure_locked_model_columns(df_in: pd.DataFrame, impute_missing_hb: bool = False) -> pd.DataFrame:
    """Validate predictors and compute locked mSPACE, Clinical, Binary FIGO, and available streamlined model scores."""
    df = impute_missing_hemoglobin_from_training_equation(df_in) if impute_missing_hb else df_in.copy()
    params = load_locked_parameters()
    models = params["models"]

    for req_col in ("pfs_time_months", "pfs_event", "clinical_t_stage_3cat", "lymph_node_status", "histology", "tumor_max_diameter_cm", "hemoglobin_g_dl", "mshscore"):
        if req_col not in df.columns:
            raise ValueError(f"Required column '{req_col}' is missing from input DataFrame.")

    pfs_t = pd.to_numeric(df["pfs_time_months"], errors="coerce").to_numpy(float)
    pfs_e_raw = pd.to_numeric(df["pfs_event"], errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(pfs_t)) or np.any(pfs_t < 0.0):
        raise ValueError("Column 'pfs_time_months' must be finite and non-negative.")
    if not np.all(np.isin(pfs_e_raw, [0.0, 1.0])):
        raise ValueError("Column 'pfs_event' must contain binary event indicators (0 or 1).")
    df["pfs_time_months"] = pfs_t
    df["pfs_event"] = pfs_e_raw.astype(int)

    i_t3, i_t4 = _parse_t_category(df["clinical_t_stage_3cat"])
    i_pelvic, i_para = _parse_nodal_status(df["lymph_node_status"])
    i_nonscc = _parse_histology_nonscc(df["histology"])

    diam = pd.to_numeric(df["tumor_max_diameter_cm"], errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(diam)) or np.any(diam <= 0.0):
        raise ValueError("Column 'tumor_max_diameter_cm' must contain finite positive values (> 0).")

    hb = pd.to_numeric(df["hemoglobin_g_dl"], errors="coerce").to_numpy(float)
    if np.isnan(hb).any():
        raise ValueError(
            f"Detected {int(np.isnan(hb).sum())} missing 'hemoglobin_g_dl' values. "
            "Supply an already-imputed analytic CSV or pass --impute-missing-hb (impute_missing_hb=True) "
            "to apply the locked Supplementary Table 8 training regression equation."
        )
    if not np.all(np.isfinite(hb)) or np.any(hb <= 0.0):
        raise ValueError("Column 'hemoglobin_g_dl' must contain finite positive values (> 0).")

    msh3 = pd.to_numeric(df["mshscore"], errors="coerce").to_numpy(float)
    if not np.all(np.isfinite(msh3)) or np.any((msh3 < 0.0) | (msh3 > 2.25)):
        raise ValueError("Column 'mshscore' must contain finite values within [0.0, 2.25].")

    df["tumor_max_diameter_cm"] = diam
    df["hemoglobin_g_dl"] = hb
    df["mshscore"] = msh3

    def _eval_spec(mkey: str, msh_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sp = models[mkey]
        b = sp["coefficients"]
        z = np.zeros_like(msh_vec) if mkey == "Clinical" else (msh_vec - float(sp["msh_mean"])) / float(sp["msh_sd"])
        eta = (
            float(sp["centering_constant"])
            + float(b["T3"]) * i_t3
            + float(b["T4"]) * i_t4
            + float(b["Pelvic"]) * i_pelvic
            + float(b["ParaAortic"]) * i_para
            + float(b["Diameter"]) * diam
            + float(b["Nonsquamous"]) * i_nonscc
            + float(b["Hemoglobin"]) * hb
            + float(b["MSH_per_SD"]) * z
        )
        s0_36 = float(sp["baseline_survival_S0"]["36"])
        risk3 = 1.0 - np.power(s0_36, np.exp(eta))
        return eta, risk3

    model_specs_to_populate: List[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, np.ndarray]] = [
        ("mspace", ("mspace_lp_locked", "mspace_model_lp"), ("mspace_risk3y_locked", "mspace_pred_risk_3y_locked", "mspace_pred_risk_3y"), "mSPACE", msh3),
        ("clinical", ("clin_lp_locked", "clin_model_lp"), ("clin_pred_risk_3y_locked", "clin_pred_risk_3y"), "Clinical", msh3),
    ]

    # Streamlined mSPACE-T2FS: never silently substitute 3-sequence manual MSHscore if T2FS feature is absent
    t2_lp_cols = ("mspace_t2fs_lp_locked", "_eta_t2")
    if "moran_i_t2fs" in df.columns or "mshscore_t2fs" in df.columns or any(c in df.columns for c in t2_lp_cols):
        if "mshscore_t2fs" in df.columns:
            msh_t2 = pd.to_numeric(df["mshscore_t2fs"], errors="coerce").to_numpy(float)
        elif "moran_i_t2fs" in df.columns:
            moran_t2 = pd.to_numeric(df["moran_i_t2fs"], errors="coerce").to_numpy(float)
            if not np.all(np.isfinite(moran_t2)) or np.any((moran_t2 < -1.0) | (moran_t2 > 1.0)):
                raise ValueError("Column 'moran_i_t2fs' must contain finite Moran's I values in [-1.0, 1.0].")
            msh_t2 = 1.0 - moran_t2
        else:
            msh_t2 = np.zeros_like(msh3)
        if not np.all(np.isfinite(msh_t2)) or np.any((msh_t2 < 0.0) | (msh_t2 > 2.25)):
            raise ValueError("T2FS heterogeneity score must be finite within [0.0, 2.25].")
        model_specs_to_populate.append(("mspace_t2fs", t2_lp_cols, ("mspace_t2fs_risk3y_locked",), "mSPACE-T2FS", msh_t2))

    # Streamlined mSPACE-Auto: never silently substitute manual MSHscore if automated mask score is absent
    auto_lp_cols = ("mspace_auto_lp_locked",)
    if "mshscore_auto" in df.columns or any(c in df.columns for c in auto_lp_cols):
        if "mshscore_auto" in df.columns:
            msh_auto = pd.to_numeric(df["mshscore_auto"], errors="coerce").to_numpy(float)
            if not np.all(np.isfinite(msh_auto)) or np.any((msh_auto < 0.0) | (msh_auto > 2.25)):
                raise ValueError("Column 'mshscore_auto' must contain finite values within [0.0, 2.25].")
        else:
            msh_auto = np.zeros_like(msh3)
        model_specs_to_populate.append(("mspace_auto", auto_lp_cols, ("mspace_auto_risk3y_locked",), "mSPACE-Auto", msh_auto))

    for prefix, src_lp_candidates, src_r3_candidates, mkey, mvec in model_specs_to_populate:
        eta_calc, r3_calc = _eval_spec(mkey, mvec)
        lp_found = next((c for c in src_lp_candidates if c in df.columns), None)
        r3_found = next((c for c in src_r3_candidates if c in df.columns), None)
        lp_vec = pd.to_numeric(df[lp_found], errors="coerce").to_numpy(float) if lp_found else eta_calc
        if not np.all(np.isfinite(lp_vec)):
            raise ValueError(f"Non-finite linear predictor values in '{prefix}_lp'.")
        r3_vec = (
            pd.to_numeric(df[r3_found], errors="coerce").to_numpy(float)
            if r3_found
            else (1.0 - np.power(float(models[mkey]["baseline_survival_S0"]["36"]), np.exp(lp_vec)) if lp_found else r3_calc)
        )
        df[f"{prefix}_lp"] = lp_vec
        df[f"{prefix}_risk3y"] = r3_vec
        df[f"{prefix}_tier"] = assign_risk_tier(r3_vec)

    df["figo_binary_iii_iva"] = _parse_figo_binary_iii_iva(df, i_t3, i_t4, i_pelvic, i_para)

    # Populate Training-locked 3-year predicted risk for Binary FIGO (never touch test outcomes when Training rows are absent)
    locked_bin_figo = params.get("training_binary_figo_risk3y", {"IB3_IIB": 0.1445, "III_IVA": 0.3627})
    r_low_locked = float(locked_bin_figo.get("IB3_IIB", 0.1445))
    r_high_locked = float(locked_bin_figo.get("III_IVA", 0.3627))
    if "cohort_3way" in df.columns and int((df["cohort_3way"] == "Training").sum()) >= 10:
        ref_df = df[df["cohort_3way"] == "Training"]
        r_low = km_horizon_risk_with_ci(
            ref_df.loc[ref_df["figo_binary_iii_iva"] == 0.0, "pfs_time_months"].to_numpy(float),
            ref_df.loc[ref_df["figo_binary_iii_iva"] == 0.0, "pfs_event"].to_numpy(int),
            36.0,
        )["risk_raw"]
        r_high = km_horizon_risk_with_ci(
            ref_df.loc[ref_df["figo_binary_iii_iva"] == 1.0, "pfs_time_months"].to_numpy(float),
            ref_df.loc[ref_df["figo_binary_iii_iva"] == 1.0, "pfs_event"].to_numpy(int),
            36.0,
        )["risk_raw"]
        r_low_f = float(r_low) if not math.isnan(float(r_low)) else r_low_locked
        r_high_f = float(r_high) if not math.isnan(float(r_high)) else r_high_locked
    else:
        r_low_f, r_high_f = r_low_locked, r_high_locked
    df["figo_binary_risk3y"] = np.where(df["figo_binary_iii_iva"].to_numpy(float) > 0.5, r_high_f, r_low_f)

    return df


def harrell_c_index_60m(time: np.ndarray, event: np.ndarray, score: np.ndarray) -> float:
    """Compute 60-month truncated Harrell's concordance index matching lifelines.utils.concordance_index."""
    t_arr = np.asarray(time, dtype=float)
    e_arr = np.asarray(event, dtype=int)
    s_arr = np.asarray(score, dtype=float)
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(s_arr))):
        raise ValueError("Non-finite survival time or risk score passed to harrell_c_index_60m.")
    e60 = np.where(t_arr > 60.0, 0, e_arr)
    t60 = np.minimum(t_arr, 60.0)
    if int(e60.sum()) == 0:
        return float("nan")
    try:
        return float(concordance_index(t60, -s_arr, e60))
    except ZeroDivisionError:
        return float("nan")


def paired_bootstrap_delta_c_index(
    time: np.ndarray,
    event: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    strata: Optional[Sequence] = None,
    n_boot: int = 500,
    seed: int = 20261216,
) -> Dict[str, object]:
    """Paired (optionally center-stratified) 500-resample bootstrap delta C-index (A minus B).

    Preserves full IEEE-754 float precision in ``p_value_raw`` so downstream Holm-Bonferroni adjustment
    never suffers pre-rounding drift, alongside 4-decimal rounded ``p_value`` for tabular display.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    sa = np.asarray(score_a, dtype=float)
    sb = np.asarray(score_b, dtype=float)

    ca_pt = harrell_c_index_60m(t, e, sa)
    cb_pt = harrell_c_index_60m(t, e, sb)
    delta_pt = ca_pt - cb_pt

    rng = np.random.default_rng(seed)
    if strata is not None:
        st_arr = np.asarray(strata)
        groups = [np.where(st_arr == u)[0] for u in pd.unique(st_arr)]
    else:
        groups = [np.arange(len(t))]

    ca_bs, cb_bs, d_bs = [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        if e[idx].sum() < 3:
            continue
        ca_b = harrell_c_index_60m(t[idx], e[idx], sa[idx])
        cb_b = harrell_c_index_60m(t[idx], e[idx], sb[idx])
        if not (math.isnan(ca_b) or math.isnan(cb_b)):
            ca_bs.append(ca_b)
            cb_bs.append(cb_b)
            d_bs.append(ca_b - cb_b)

    d_arr = np.asarray(d_bs, dtype=float)
    if len(d_arr) >= 2:
        se_boot = float(np.std(d_arr, ddof=1))
        if se_boot > 1e-12:
            z_wald = abs(delta_pt) / se_boot
            p_wald = float(math.erfc(z_wald / math.sqrt(2.0)))
        else:
            p_wald = 1.0 if abs(delta_pt) <= 1e-12 else 0.0
        ca_ci = [round(float(np.percentile(ca_bs, 2.5)), 3), round(float(np.percentile(ca_bs, 97.5)), 3)]
        cb_ci = [round(float(np.percentile(cb_bs, 2.5)), 3), round(float(np.percentile(cb_bs, 97.5)), 3)]
        d_ci = [round(float(np.percentile(d_arr, 2.5)), 3), round(float(np.percentile(d_arr, 97.5)), 3)]
    else:
        se_boot = float("nan")
        p_wald = float("nan")
        ca_ci = [float("nan"), float("nan")]
        cb_ci = [float("nan"), float("nan")]
        d_ci = [float("nan"), float("nan")]

    return {
        "c_index_a": round(ca_pt, 3) if not math.isnan(ca_pt) else float("nan"),
        "c_index_a_ci95": ca_ci,
        "c_index_b": round(cb_pt, 3) if not math.isnan(cb_pt) else float("nan"),
        "c_index_b_ci95": cb_ci,
        "delta_a_minus_b": round(delta_pt, 3) if not math.isnan(delta_pt) else float("nan"),
        "delta_se_boot": round(se_boot, 4) if not math.isnan(se_boot) else float("nan"),
        "delta_ci95": d_ci,
        "p_value_raw": p_wald,
        "p_value": round(p_wald, 4) if not math.isnan(p_wald) else float("nan"),
    }


def _censoring_km_curve(time: np.ndarray, event: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate Kaplan-Meier survival G(u) of the censoring distribution (censoring indicator = 1 - e)."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    order = np.argsort(t)
    ts, cs = t[order], 1 - e[order]
    ut = np.unique(ts[cs == 1])
    g_times, g_vals = [0.0], [1.0]
    g_cur = 1.0
    for u in ut:
        ni = float((ts >= u).sum())
        di = float(((ts == u) & (cs == 1)).sum())
        if ni > 0:
            g_cur *= (1.0 - di / ni)
        g_times.append(float(u))
        g_vals.append(max(g_cur, 1e-4))
    return np.asarray(g_times), np.asarray(g_vals)


def _eval_step_curve(g_t_arr: np.ndarray, g_v_arr: np.ndarray, x: np.ndarray, left_limit: bool = False) -> np.ndarray:
    side = "left" if left_limit else "right"
    pos = np.clip(np.searchsorted(g_t_arr, x, side=side) - 1, 0, len(g_v_arr) - 1)
    return g_v_arr[pos]


def ipcw_cumulative_dynamic_auc(time: np.ndarray, event: np.ndarray, score: np.ndarray, horizon: float = 36.0) -> float:
    """Inverse-probability-of-censoring-weighted (IPCW) cumulative/dynamic time-dependent AUC at horizon t."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    s = np.asarray(score, dtype=float)
    g_t_arr, g_v_arr = _censoring_km_curve(t, e)

    cases = (t <= horizon) & (e == 1)
    controls = t > horizon
    if cases.sum() == 0 or controls.sum() == 0:
        return float("nan")

    w_cases = 1.0 / _eval_step_curve(g_t_arr, g_v_arr, t[cases], left_limit=True)
    w_ctrl = np.full(int(controls.sum()), 1.0 / float(_eval_step_curve(g_t_arr, g_v_arr, np.array([horizon]))[0]))
    s_cases = s[cases]
    s_ctrl = s[controls]

    diff = s_cases[:, None] - s_ctrl[None, :]
    w_pair = w_cases[:, None] * w_ctrl[None, :]
    num = float(np.sum(w_pair * ((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float))))
    den = float(np.sum(w_pair))
    return num / den if den > 0 else float("nan")


def km_horizon_risk_with_ci(time: np.ndarray, event: np.ndarray, horizon: float = 36.0) -> Dict[str, object]:
    """Kaplan-Meier survival and cumulative failure risk at horizon (months) with log-log 95% CI.

    For zero-event cells by ``horizon`` (Supplementary Table 12), uses the exact Clopper-Pearson upper
    bound ``1 - 0.025**(1 / at_risk_at_t)`` strictly among patients remaining under follow-up at ``horizon``;
    if ``at_risk_at_t == 0`` (all subjects censored prior to ``horizon``), returns ``NaN`` rather than a
    spurious finite bound.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    n = len(t)
    if n == 0:
        return {
            "n": 0, "events_total": 0, "events_by_t": 0, "at_risk_at_t": 0,
            "surv_raw": float("nan"), "risk_raw": float("nan"), "se_risk": 0.0,
            "surv_pct": float("nan"), "risk_pct": float("nan"), "risk_ci95_pct": [float("nan"), float("nan")],
        }

    order = np.argsort(t)
    ts, es = t[order], e[order]
    at_risk = int((ts >= horizon).sum())
    ut = np.unique(ts[(es == 1) & (ts <= horizon)])
    s_val, gw = 1.0, 0.0
    for u in ut:
        ni = float((ts >= u).sum())
        di = float(((ts == u) & (es == 1)).sum())
        s_val *= (1.0 - di / ni)
        if ni > di > 0:
            gw += di / (ni * (ni - di))
    se_s = s_val * math.sqrt(gw)
    risk = 1.0 - s_val
    ev_by_t = int(((e == 1) & (t <= horizon)).sum())

    if ev_by_t == 0:
        if at_risk > 0:
            cp_hi = 1.0 - (0.025 ** (1.0 / float(at_risk)))
            r_ci = [0.0, round(100.0 * cp_hi, 1)]
        else:
            s_val = float("nan")
            risk = float("nan")
            r_ci = [float("nan"), float("nan")]
    elif 0.0 < s_val < 1.0 and se_s > 0:
        se_clog = se_s / (s_val * abs(math.log(s_val)))
        s_lo = s_val ** math.exp(1.96 * se_clog)
        s_hi = s_val ** math.exp(-1.96 * se_clog)
        r_ci = [round(100.0 * (1.0 - s_hi), 1), round(100.0 * (1.0 - s_lo), 1)]
    else:
        r_ci = [round(100.0 * risk, 1), round(100.0 * risk, 1)]

    return {
        "n": int(n),
        "events_total": int(e.sum()),
        "events_by_t": ev_by_t,
        "at_risk_at_t": at_risk,
        "surv_raw": s_val,
        "risk_raw": risk,
        "se_risk": se_s,
        "surv_pct": round(100.0 * s_val, 1) if not math.isnan(s_val) else float("nan"),
        "risk_pct": round(100.0 * risk, 1) if not math.isnan(risk) else float("nan"),
        "risk_ci95_pct": r_ci,
    }


def evaluate_cohort(df_sub: pd.DataFrame, lp_col: str = "mspace_lp", pred3y_col: str = "mspace_risk3y") -> Dict[str, object]:
    """Evaluate discrimination, 3-year O:E (95% CI), cumhaz offset gamma_0, slope, and local threshold bands."""
    t = df_sub["pfs_time_months"].to_numpy(float)
    e = df_sub["pfs_event"].to_numpy(int)
    lp = df_sub[lp_col].to_numpy(float)
    pred = df_sub[pred3y_col].to_numpy(float)

    c_idx = harrell_c_index_60m(t, e, lp)
    auc_3y = ipcw_cumulative_dynamic_auc(t, e, lp, 36.0)
    km = km_horizon_risk_with_ci(t, e, 36.0)

    pred_p = max(float(np.mean(pred)), 1e-6)
    obs_raw = float(km["risk_raw"])
    if math.isnan(obs_raw) or km["events_by_t"] == 0:
        oe_val, oe_ci = None, [None, None]
        gamma0_val, gamma0_ci = None, [None, None]
    else:
        obs_p = max(obs_raw, 1e-6)
        se_obs = max(float(km["se_risk"]), 1e-4)
        oe = obs_p / pred_p
        se_log_oe = se_obs / obs_p
        oe_val = round(oe, 2)
        oe_ci = [round(oe * math.exp(-1.96 * se_log_oe), 2), round(oe * math.exp(1.96 * se_log_oe), 2)]
        gamma0 = math.log(-math.log(1.0 - min(obs_p, 0.9999))) - math.log(-math.log(1.0 - min(pred_p, 0.9999)))
        se_gamma0 = se_obs / ((1.0 - min(obs_p, 0.9999)) * abs(math.log(1.0 - min(obs_p, 0.9999))))
        gamma0_val = round(gamma0, 3)
        gamma0_ci = [round(gamma0 - 1.96 * se_gamma0, 3), round(gamma0 + 1.96 * se_gamma0, 3)]

    e60 = np.where(t > 60.0, 0, e)
    if int(e60.sum()) >= 2 and float(np.std(lp)) > 1e-12:
        cph = CoxPHFitter()
        cph.fit(pd.DataFrame({"T": np.minimum(t, 60.0), "E": e60, "lp": lp}), "T", "E")
        slope = float(cph.params_["lp"])
        slope_se = float(cph.standard_errors_["lp"])
        slope_val = round(slope, 2)
        slope_ci = [round(slope - 1.96 * slope_se, 2), round(slope + 1.96 * slope_se, 2)]
    else:
        slope_val, slope_ci = None, [None, None]

    local_bands = {}
    for blbl, lo, hi in [("band_10_to_20pct", 0.10, 0.20), ("band_22p5_to_37p5pct", 0.225, 0.375)]:
        m_b = (pred >= lo) & (pred < hi)
        if int(m_b.sum()) >= 5:
            kb = km_horizon_risk_with_ci(t[m_b], e[m_b], 36.0)
            local_bands[blbl] = {
                "n": int(m_b.sum()),
                "events_3y": kb["events_by_t"],
                "mean_pred_pct": round(100.0 * float(pred[m_b].mean()), 1),
                "obs_3yr_pct": kb["risk_pct"],
                "obs_ci95_pct": kb["risk_ci95_pct"],
            }

    return {
        "n": int(len(df_sub)),
        "events": int(e.sum()),
        "events_3y": km["events_by_t"],
        "c_index_60m": round(c_idx, 3) if not math.isnan(c_idx) else None,
        "auc_36m_ipcw": round(auc_3y, 3) if not math.isnan(auc_3y) else None,
        "obs_3yr_risk_pct": km["risk_pct"] if not math.isnan(float(km["risk_pct"])) else None,
        "obs_3yr_ci95_pct": km["risk_ci95_pct"],
        "mean_pred_3yr_risk_pct": round(100.0 * pred_p, 1),
        "oe_ratio_3yr": oe_val,
        "oe_ci95": oe_ci,
        "cumhaz_offset_gamma0": gamma0_val,
        "cumhaz_offset_ci95": gamma0_ci,
        "calibration_slope": slope_val,
        "calibration_slope_ci95": slope_ci,
        "local_threshold_calibration": local_bands,
    }


def evaluate_reclassification_3x3(
    df_sub: pd.DataFrame,
    ref_tier_col: str = "clinical_tier",
    new_tier_col: str = "mspace_tier",
    strata: Optional[Sequence] = None,
    n_boot: int = 500,
    seed: int = 20261216,
) -> Dict[str, object]:
    """Build 3x3 risk reclassification table at 15%/30% cutoffs with observed 3-year KM risk and categorical NRI."""
    rank_map = {k: i for i, k in enumerate(RISK_TIERS_CODE)}
    r_ref = df_sub[ref_tier_col].map(rank_map).to_numpy(int)
    r_new = df_sub[new_tier_col].map(rank_map).to_numpy(int)
    t = df_sub["pfs_time_months"].to_numpy(float)
    e = df_sub["pfs_event"].to_numpy(int)

    cells = []
    for i, c_lbl in enumerate(RISK_TIERS_CODE):
        for j, m_lbl in enumerate(RISK_TIERS_CODE):
            mask = (r_ref == i) & (r_new == j)
            km_c = km_horizon_risk_with_ci(t[mask], e[mask], 36.0)
            direction = "Upgraded" if j > i else ("Downgraded" if j < i else "Concordant")
            cells.append({
                "reference_tier": c_lbl,
                "new_tier": m_lbl,
                "direction": direction,
                "n": km_c["n"],
                "events_3y": km_c["events_by_t"],
                "events_total": km_c["events_total"],
                "obs_3yr_risk_pct": km_c["risk_pct"],
                "obs_3yr_ci95_pct": km_c["risk_ci95_pct"],
            })

    up_m = r_new > r_ref
    dn_m = r_new < r_ref
    km_up = km_horizon_risk_with_ci(t[up_m], e[up_m], 36.0)
    km_dn = km_horizon_risk_with_ci(t[dn_m], e[dn_m], 36.0)

    def _km_cat_nri(tv: np.ndarray, ev: np.ndarray, rr: np.ndarray, rn: np.ndarray) -> Tuple[float, float, float]:
        ka = km_horizon_risk_with_ci(tv, ev, 36.0)
        r_all = float(ka["risk_raw"])
        if math.isnan(r_all) or ka["events_by_t"] == 0 or r_all >= 1.0:
            return float("nan"), float("nan"), float("nan")
        um, dm = rn > rr, rn < rr
        pu, pd_v = float(um.mean()), float(dm.mean())
        ru = float(km_horizon_risk_with_ci(tv[um], ev[um], 36.0)["risk_raw"]) if um.any() else 0.0
        rd = float(km_horizon_risk_with_ci(tv[dm], ev[dm], 36.0)["risk_raw"]) if dm.any() else 0.0
        ru = 0.0 if math.isnan(ru) else ru
        rd = 0.0 if math.isnan(rd) else rd
        nri_ev = (ru * pu - rd * pd_v) / max(r_all, 1e-6)
        nri_ne = ((1.0 - rd) * pd_v - (1.0 - ru) * pu) / max(1.0 - r_all, 1e-6)
        return nri_ev, nri_ne, nri_ev + nri_ne

    nri_e, nri_ne, _ = _km_cat_nri(t, e, r_ref, r_new)
    rng = np.random.default_rng(seed)
    if strata is not None:
        st_arr = np.asarray(strata)
        groups = [np.where(st_arr == u)[0] for u in pd.unique(st_arr)]
    else:
        groups = [np.arange(len(t))]

    bs_tot = []
    if not math.isnan(nri_e):
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
            if e[idx].sum() >= 3:
                _, _, tot_b = _km_cat_nri(t[idx], e[idx], r_ref[idx], r_new[idx])
                if not math.isnan(tot_b):
                    bs_tot.append(tot_b)

    return {
        "n": int(len(t)),
        "upgraded_summary": {"n": km_up["n"], "events_3y": km_up["events_by_t"], "obs_3yr_risk_pct": km_up["risk_pct"], "ci95": km_up["risk_ci95_pct"]},
        "downgraded_summary": {"n": km_dn["n"], "events_3y": km_dn["events_by_t"], "obs_3yr_risk_pct": km_dn["risk_pct"], "ci95": km_dn["risk_ci95_pct"]},
        "concordant_n": int((r_new == r_ref).sum()),
        "categorical_nri_3yr": {
            "event_nri": round(nri_e, 3) if not math.isnan(nri_e) else None,
            "nonevent_nri": round(nri_ne, 3) if not math.isnan(nri_ne) else None,
            "total_nri": round(round(nri_e, 3) + round(nri_ne, 3), 3) if not (math.isnan(nri_e) or math.isnan(nri_ne)) else None,
            "ci95": [round(float(np.percentile(bs_tot, 2.5)), 3), round(float(np.percentile(bs_tot, 97.5)), 3)] if len(bs_tot) >= 2 else [None, None],
        },
        "cells_3x3": cells,
    }


def evaluate_manual_vs_auto_migration_3x3(
    df_sub: pd.DataFrame,
    manual_tier_col: str = "mspace_tier",
    auto_tier_col: str = "mspace_auto_tier",
) -> Dict[str, object]:
    """3x3 risk-stratum migration between manual mSPACE and automated mSPACE-Auto tracking 30% crossings."""
    rank_map = {k: i for i, k in enumerate(RISK_TIERS_CODE)}
    r_m = df_sub[manual_tier_col].map(rank_map).to_numpy(int)
    r_a = df_sub[auto_tier_col].map(rank_map).to_numpy(int)
    n = len(r_m)
    mat = np.zeros((3, 3), dtype=int)
    for i in range(3):
        for j in range(3):
            mat[i, j] = int(((r_m == i) & (r_a == j)).sum())

    row_m = mat.sum(axis=1) / max(n, 1)
    col_m = mat.sum(axis=0) / max(n, 1)
    exp_mat = np.outer(row_m, col_m) * n
    w_q = np.array([[(i - j) ** 2 / 4.0 for j in range(3)] for i in range(3)], dtype=float)
    num = float(np.sum(w_q * mat))
    den = float(np.sum(w_q * exp_mat))
    kappa_w = 1.0 - (num / den) if den > 0 else 1.0

    up_30 = int(((r_m < 2) & (r_a == 2)).sum())
    dn_30 = int(((r_m == 2) & (r_a < 2)).sum())
    two_tier = int((np.abs(r_m - r_a) == 2).sum())
    exact_n = int(np.trace(mat))

    return {
        "n": int(n),
        "matrix_3x3_low_int_high": mat.tolist(),
        "exact_agreement_n": exact_n,
        "exact_agreement_pct": round(100.0 * exact_n / max(n, 1), 1),
        "quadratic_weighted_kappa": round(kappa_w, 2),
        "crossing_30pct_upward_n": up_30,
        "crossing_30pct_downward_n": dn_30,
        "crossing_30pct_total_n": up_30 + dn_30,
        "crossing_30pct_total_pct": round(100.0 * (up_30 + dn_30) / max(n, 1), 1),
        "two_tier_low_high_jumps_n": two_tier,
    }


def evaluate_granular_8stage_figo(df: pd.DataFrame, n_boot: int = 500, seed: int = 20261216) -> Dict[str, object]:
    """Fit granular 8-stage 2018 FIGO (IB3-IVA) Cox model in Training and compare against locked mSPACE (500 resamples)."""
    if "figo_2018_stage" not in df.columns or "cohort_3way" not in df.columns:
        return {}
    df_norm = df.copy()
    df_norm["_figo8_norm"] = _normalize_figo_8stage_series(df_norm["figo_2018_stage"])
    tr = df_norm[df_norm["cohort_3way"] == "Training"].copy()
    if len(tr) < 20:
        return {}

    present_stages = [stg for stg in FIGO_8_STAGES[1:] if (tr["_figo8_norm"] == stg).sum() >= 1]

    def _design(sub: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({
            "T": np.minimum(sub["pfs_time_months"].to_numpy(float), 60.0),
            "E": np.where(sub["pfs_time_months"].to_numpy(float) > 60.0, 0, sub["pfs_event"].to_numpy(int)),
        })
        st_vec = sub["_figo8_norm"].to_numpy()
        for stg in present_stages:
            out[f"S_{stg}"] = (st_vec == stg).astype(float)
        return out

    cph = CoxPHFitter(penalizer=0.0)
    try:
        cph.fit(_design(tr), duration_col="T", event_col="E")
    except Exception:
        cph = CoxPHFitter(penalizer=1e-4)
        cph.fit(_design(tr), duration_col="T", event_col="E")

    cohort_masks = [
        ("Training", df_norm["cohort_3way"] == "Training"),
        ("Internal_Test", df_norm["cohort_3way"] == "Internal_Test"),
        ("External_Test", df_norm["cohort_3way"] == "External_Test"),
        ("Pooled_Test", df_norm["cohort_3way"].isin(["Internal_Test", "External_Test"])),
    ]
    out_res = {}
    for cname, mask in cohort_masks:
        sub = df_norm[mask]
        if len(sub) < 10:
            continue
        X_s = _design(sub).drop(columns=["T", "E"])
        lp_figo8 = X_s.to_numpy(float) @ cph.params_.reindex(X_s.columns).to_numpy(float)
        strata = sub["center"].to_numpy() if ("center" in sub.columns and cname in ("External_Test", "Pooled_Test") and sub["center"].nunique() > 1) else None
        out_res[cname] = paired_bootstrap_delta_c_index(
            sub["pfs_time_months"].to_numpy(float),
            sub["pfs_event"].to_numpy(int),
            sub["mspace_lp"].to_numpy(float),
            lp_figo8,
            strata=strata,
            n_boot=n_boot,
            seed=seed,
        )
    return out_res


def evaluate_era_and_rt_sensitivity_cox(df: pd.DataFrame) -> Dict[str, object]:
    """Calendar-era stratification (2018-2021 vs 2022-2025) and RT-delivery adjusted Cox models (Supplementary Table 1B & 1C)."""
    out: Dict[str, object] = {}
    d = df.copy()
    d["msh_z"] = (d["mshscore"].to_numpy(float) - 0.4107) / 0.0626

    if "mri_field_strength" in d.columns:
        d["is_3t"] = d["mri_field_strength"].astype(str).str.contains("3").astype(float)
    if "b_value_high" in d.columns:
        d["is_b1000"] = (pd.to_numeric(d["b_value_high"], errors="coerce").fillna(800.0) >= 950.0).astype(float)
    elif "b_protocol" in d.columns:
        d["is_b1000"] = (d["b_protocol"].astype(str).str.strip().str.lower() == "b1000").astype(float)
    elif "scanner_id" in d.columns:
        d["is_b1000"] = d["scanner_id"].astype(str).str.split("_").str[0].isin(["S2", "S3", "S5", "S7"]).astype(float)

    if "cisplatin_lt5_cycles" in d.columns and "platinum_lt_5cycles" not in d.columns:
        d["platinum_lt_5cycles"] = pd.to_numeric(d["cisplatin_lt5_cycles"], errors="coerce").astype(float)

    def _add_local_center_dummies(sub_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        out_df = sub_df.copy()
        c_cols: List[str] = []
        if "center" in out_df.columns and out_df["center"].nunique() > 1:
            cd = pd.get_dummies(out_df["center"].astype(str), prefix="center", drop_first=True).astype(float)
            for ccol in cd.columns:
                if cd[ccol].nunique() > 1:
                    out_df[ccol] = cd[ccol]
                    c_cols.append(ccol)
        return out_df, c_cols

    def _fit_cox_robust(fit_df: pd.DataFrame) -> CoxPHFitter:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for pen in (0.0, 1e-4, 1e-2):
                try:
                    cph_try = CoxPHFitter(penalizer=pen)
                    cph_try.fit(fit_df, duration_col="pfs_time_months", event_col="pfs_event")
                    if np.all(np.isfinite(cph_try.params_.to_numpy(float))):
                        return cph_try
                except Exception:
                    continue
        cph_fb = CoxPHFitter(penalizer=0.05)
        cph_fb.fit(fit_df, duration_col="pfs_time_months", event_col="pfs_event")
        return cph_fb

    era_col = next((c for c in ("calendar_era", "accrual_era") if c in d.columns), None)
    if era_col is not None:
        d["is_late_era"] = _parse_accrual_era_late(d[era_col])
        era_strata_out = {}
        for elbl, eval_v in [("2018-2021", 0.0), ("2022-2025", 1.0)]:
            sub_e, c_cols_e = _add_local_center_dummies(d[d["is_late_era"] == eval_v])
            if len(sub_e) >= 15 and int(sub_e["pfs_event"].sum()) >= 5:
                covs_e = ["msh_z", "clinical_lp", *c_cols_e]
                cph_e = _fit_cox_robust(sub_e[["pfs_time_months", "pfs_event", *covs_e]])
                b_m, se_m = float(cph_e.params_["msh_z"]), float(cph_e.standard_errors_["msh_z"])
                era_strata_out[elbl] = {
                    "n": int(len(sub_e)),
                    "events": int(sub_e["pfs_event"].sum()),
                    "msh_hr_per_sd": round(math.exp(b_m), 2),
                    "ci95": [round(math.exp(b_m - 1.96 * se_m), 2), round(math.exp(b_m + 1.96 * se_m), 2)],
                    "p_value": float(cph_e.summary.loc["msh_z", "p"]),
                }
        out["panel_b_by_accrual_era"] = era_strata_out

        d_int, c_cols_int = _add_local_center_dummies(d)
        d_int["msh_x_era"] = d_int["msh_z"] * d_int["is_late_era"]
        covs_int = ["msh_z", "clinical_lp", "is_late_era", "msh_x_era", *c_cols_int]
        cph_i = _fit_cox_robust(d_int[["pfs_time_months", "pfs_event", *covs_int]])
        out["p_interaction_era_x_mshscore"] = round(float(cph_i.summary.loc["msh_x_era", "p"]), 3)

    # Panel C: Exploratory post-baseline RT + era + protocol + center adjusted multivariable Cox models (Supplementary Table 1C)
    cand_rt = ["is_late_era", "ott_gt_56d", "rt_interruption_gt_7d", "igabt_completed", "platinum_lt_5cycles", "is_3t", "is_b1000"]
    avail_rt = [c for c in cand_rt if c in d.columns]
    if avail_rt:
        panel_c: Dict[str, object] = {}
        cohort_slices = [("Entire_Cohort", d)]
        if "cohort_3way" in d.columns:
            cohort_slices.extend([
                ("Training", d[d["cohort_3way"] == "Training"]),
                ("Internal_Test", d[d["cohort_3way"] == "Internal_Test"]),
                ("External_Test", d[d["cohort_3way"] == "External_Test"]),
                ("Pooled_Test", d[d["cohort_3way"].isin(["Internal_Test", "External_Test"])]),
            ])
        for sname, sub_raw in cohort_slices:
            if len(sub_raw) < 20 or int(sub_raw["pfs_event"].sum()) < 8:
                continue
            sub_d, c_cols_rt = _add_local_center_dummies(sub_raw)
            non_const = [c for c in avail_rt if sub_d[c].nunique() > 1]
            # Drop is_b1000 when collinear/identical with 3.0-T field strength (e.g., Center 1 Training & Internal Test; Supp. Table 1C)
            if "is_3t" in non_const and "is_b1000" in non_const:
                if np.array_equal(sub_d["is_3t"].to_numpy(float), sub_d["is_b1000"].to_numpy(float)):
                    non_const.remove("is_b1000")
            active_covs = ["msh_z", "clinical_lp", *non_const, *c_cols_rt]
            cph_rt = _fit_cox_robust(sub_d[["pfs_time_months", "pfs_event", *active_covs]])
            b_m, se_m = float(cph_rt.params_["msh_z"]), float(cph_rt.standard_errors_["msh_z"])
            panel_c[sname] = {
                "n": int(len(sub_d)),
                "events": int(sub_d["pfs_event"].sum()),
                "msh_hr_per_sd": round(math.exp(b_m), 2),
                "ci95": [round(math.exp(b_m - 1.96 * se_m), 2), round(math.exp(b_m + 1.96 * se_m), 2)],
                "p_value": float(cph_rt.summary.loc["msh_z", "p"]),
                "covariates_included": active_covs,
            }
        out["panel_c_rt_and_era_adjusted_cohorts"] = panel_c
    return out


def censoring_adjusted_dca_3yr(
    time: np.ndarray,
    event: np.ndarray,
    pred_risk_3y: np.ndarray,
    thresholds: Sequence[float] = (0.15, 0.25, 0.30, 0.35),
) -> Dict[str, Dict[str, float]]:
    """Compute both Cohort-wide IPCW and Subgroup-KM censoring-adjusted 3-year Decision Curve Analysis net benefit."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    p = np.asarray(pred_risk_3y, dtype=float)
    n = max(len(t), 1)

    g_t_arr, g_v_arr = _censoring_km_curve(t, e)
    g_36 = float(_eval_step_curve(g_t_arr, g_v_arr, np.array([36.0]))[0])
    km_all = km_horizon_risk_with_ci(t, e, 36.0)
    if math.isnan(float(km_all["risk_raw"])) or (int((t > 36.0).sum()) == 0 and int(((t <= 36.0) & (e == 1)).sum()) == 0):
        return {
            f"pt_{int(round(100*pt))}pct": {
                "nb_model_ipcw": float("nan"),
                "nb_treat_all_ipcw": float("nan"),
                "nb_model_km": float("nan"),
                "nb_treat_all_km": float("nan"),
                "prop_screen_positive_pct": round(100.0 * float((p >= pt).mean()), 1) if len(p) else float("nan"),
            }
            for pt in thresholds
        }
    r_all_km = float(km_all["risk_raw"])

    cases_36 = (t <= 36.0) & (e == 1)
    w_cases_all = np.zeros(len(t), dtype=float)
    if cases_36.any():
        w_cases_all[cases_36] = 1.0 / _eval_step_curve(g_t_arr, g_v_arr, t[cases_36], left_limit=True)
    tp_all_ipcw = float(np.sum(w_cases_all)) / float(n)
    fp_all_ipcw = float(np.sum(t > 36.0) / g_36) / float(n)

    out = {}
    for pt in thresholds:
        pos = p >= pt
        prop_pos = float(pos.mean())
        w = pt / (1.0 - pt)

        if int(pos.sum()) > 0:
            tp_ipcw = float(np.sum(w_cases_all[pos])) / float(n)
            fp_ipcw = float(np.sum(pos & (t > 36.0)) / g_36) / float(n)
            r_pos_raw = float(km_horizon_risk_with_ci(t[pos], e[pos], 36.0)["risk_raw"])
            r_pos_km = r_pos_raw if not math.isnan(r_pos_raw) else 0.0
            tp_km = r_pos_km * prop_pos
            fp_km = (1.0 - r_pos_km) * prop_pos
        else:
            tp_ipcw, fp_ipcw, tp_km, fp_km = 0.0, 0.0, 0.0, 0.0

        nb_ipcw = tp_ipcw - fp_ipcw * w
        nb_all_ipcw = tp_all_ipcw - fp_all_ipcw * w
        nb_km = tp_km - fp_km * w
        nb_all_km = r_all_km - (1.0 - r_all_km) * w

        out[f"pt_{int(round(100*pt))}pct"] = {
            "nb_model_ipcw": round(nb_ipcw, 3),
            "nb_treat_all_ipcw": round(nb_all_ipcw, 3),
            "nb_model_km": round(nb_km, 3),
            "nb_treat_all_km": round(nb_all_km, 3),
            "prop_screen_positive_pct": round(100.0 * prop_pos, 1),
        }
    return out


def evaluate_exploratory_baseline_hazard_recalibration(
    df_sub: pd.DataFrame,
    pred3y_col: str = "mspace_risk3y",
    s0_36_locked: float = 0.8123,
) -> Dict[str, object]:
    """Strictly separated exploratory intercept-only baseline-hazard updating S_{0,recal}(36) = S_0(36)^alpha."""
    t = df_sub["pfs_time_months"].to_numpy(float)
    e = df_sub["pfs_event"].to_numpy(int)
    p_locked = np.clip(df_sub[pred3y_col].to_numpy(float), 1e-6, 0.999999)
    s_ind = 1.0 - p_locked

    obs_risk = float(km_horizon_risk_with_ci(t, e, 36.0)["risk_raw"])
    if math.isnan(obs_risk) or obs_risk <= 0.0 or obs_risk >= 1.0:
        return {
            "s0_36_locked": s0_36_locked,
            "recalibration_factor_alpha": None,
            "s0_36_recalibrated": None,
            "locked_mean_pred_pct": round(100.0 * float(p_locked.mean()), 1) if len(p_locked) else None,
            "post_recal_mean_pred_pct": None,
            "post_recal_oe_ratio": None,
        }
    lo_a, hi_a = 0.05, 10.0
    for _ in range(70):
        mid = 0.5 * (lo_a + hi_a)
        mean_r = float(np.mean(1.0 - np.power(s_ind, mid)))
        if mean_r > obs_risk:
            hi_a = mid
        else:
            lo_a = mid
    alpha = round(0.5 * (lo_a + hi_a), 3)
    s0_recal = round(s0_36_locked ** alpha, 4)
    p_recal = 1.0 - np.power(s_ind, alpha)

    p_crit_30 = 1.0 - (0.70 ** (1.0 / alpha))
    p_crit_15 = 1.0 - (0.85 ** (1.0 / alpha))

    tier_pre = assign_risk_tier(p_locked)
    tier_post = assign_risk_tier(p_recal)
    n_high_pre = max(int((tier_pre == "High_>=30%").sum()), 1)
    n_int_pre = max(int((tier_pre == "Intermediate_15-30%").sum()), 1)
    down_30_n = int(((tier_pre == "High_>=30%") & (tier_post != "High_>=30%")).sum())
    down_15_n = int(((tier_pre == "Intermediate_15-30%") & (tier_post == "Low_<15%")).sum())
    shift_30_n = down_30_n + int(((tier_pre != "High_>=30%") & (tier_post == "High_>=30%")).sum())
    shift_15_n = down_15_n + int(((tier_pre == "Low_<15%") & (tier_post == "Intermediate_15-30%")).sum())

    return {
        "s0_36_locked": s0_36_locked,
        "recalibration_factor_alpha": alpha,
        "s0_36_recalibrated": s0_recal,
        "locked_mean_pred_pct": round(100.0 * float(p_locked.mean()), 1),
        "post_recal_mean_pred_pct": round(100.0 * float(p_recal.mean()), 1),
        "post_recal_oe_ratio": round(obs_risk / max(float(p_recal.mean()), 1e-6), 2),
        "exact_old_risk_band_crossing_30pct": [30.0, round(100.0 * p_crit_30, 2)],
        "exact_old_risk_band_crossing_15pct": [15.0, round(100.0 * p_crit_15, 2)],
        "shifted_across_30pct_n": shift_30_n,
        "shifted_across_30pct_pct_of_cohort": round(100.0 * shift_30_n / max(len(df_sub), 1), 1),
        "downgraded_from_high_pct_of_high": round(100.0 * down_30_n / n_high_pre, 1),
        "shifted_across_15pct_n": shift_15_n,
        "shifted_across_15pct_pct_of_cohort": round(100.0 * shift_15_n / max(len(df_sub), 1), 1),
        "downgraded_from_int_pct_of_int": round(100.0 * down_15_n / n_int_pre, 1),
        "dca_locked_pre_recal": censoring_adjusted_dca_3yr(t, e, p_locked),
        "dca_exploratory_post_recal": censoring_adjusted_dca_3yr(t, e, p_recal),
    }


def _evaluate_cohort_slice(
    part: pd.DataFrame,
    strata: Optional[np.ndarray],
    n_boot: int,
    seed: int,
) -> Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]:
    t_p = part["pfs_time_months"].to_numpy(float)
    e_p = part["pfs_event"].to_numpy(int)

    cohort_metrics: Dict[str, object] = {
        "mSPACE": evaluate_cohort(part, "mspace_lp", "mspace_risk3y"),
        "Clinical": evaluate_cohort(part, "clinical_lp", "clinical_risk3y"),
    }
    if "mspace_t2fs_lp" in part.columns:
        cohort_metrics["mSPACE_T2FS"] = evaluate_cohort(part, "mspace_t2fs_lp", "mspace_t2fs_risk3y")
    if "mspace_auto_lp" in part.columns:
        cohort_metrics["mSPACE_Auto"] = evaluate_cohort(part, "mspace_auto_lp", "mspace_auto_risk3y")

    dca_metrics = {
        "mSPACE": censoring_adjusted_dca_3yr(t_p, e_p, part["mspace_risk3y"].to_numpy(float)),
        "Clinical": censoring_adjusted_dca_3yr(t_p, e_p, part["clinical_risk3y"].to_numpy(float)),
        "Binary_FIGO": censoring_adjusted_dca_3yr(t_p, e_p, part["figo_binary_risk3y"].to_numpy(float)),
    }

    cmp_clin = paired_bootstrap_delta_c_index(
        t_p, e_p, part["mspace_lp"].to_numpy(float), part["clinical_lp"].to_numpy(float),
        strata=strata, n_boot=n_boot, seed=seed,
    )
    cmp_figo2 = paired_bootstrap_delta_c_index(
        t_p, e_p, part["mspace_lp"].to_numpy(float), part["figo_binary_iii_iva"].to_numpy(float),
        strata=strata, n_boot=n_boot, seed=seed,
    )
    # Full-precision unrounded Wald P-values fed into Holm-Bonferroni; round only at final output
    raw_primary = {
        "mSPACE_vs_Clinical": float(cmp_clin["p_value_raw"]),
        "mSPACE_vs_Binary_FIGO": float(cmp_figo2["p_value_raw"]),
    }
    holm_raw = holm_bonferroni_adjust(raw_primary, round_digits=None)
    holm_4dp = holm_bonferroni_adjust(raw_primary, round_digits=4)
    cmp_clin["p_value_holm_primary_raw"] = holm_raw["mSPACE_vs_Clinical"]
    cmp_clin["p_value_holm_primary"] = holm_4dp["mSPACE_vs_Clinical"]
    cmp_figo2["p_value_holm_primary_raw"] = holm_raw["mSPACE_vs_Binary_FIGO"]
    cmp_figo2["p_value_holm_primary"] = holm_4dp["mSPACE_vs_Binary_FIGO"]

    paired_deltas: Dict[str, object] = {
        "mSPACE_vs_Clinical": cmp_clin,
        "mSPACE_vs_Binary_FIGO": cmp_figo2,
    }
    if "mspace_t2fs_lp" in part.columns:
        paired_deltas["mSPACE_T2FS_vs_mSPACE"] = paired_bootstrap_delta_c_index(
            t_p, e_p, part["mspace_t2fs_lp"].to_numpy(float), part["mspace_lp"].to_numpy(float),
            strata=strata, n_boot=n_boot, seed=seed,
        )
    if "mspace_auto_lp" in part.columns:
        paired_deltas["mSPACE_Auto_vs_mSPACE"] = paired_bootstrap_delta_c_index(
            t_p, e_p, part["mspace_auto_lp"].to_numpy(float), part["mspace_lp"].to_numpy(float),
            strata=strata, n_boot=n_boot, seed=seed,
        )

    return cohort_metrics, dca_metrics, paired_deltas


def run_full_reproduction_pipeline(
    df_raw: pd.DataFrame,
    n_boot: int = 500,
    seed: int = 20261216,
    impute_missing_hb: bool = False,
) -> Dict[str, object]:
    """Execute complete principal and R1 sensitivity survival analysis pipeline on a cohort DataFrame."""
    df = ensure_locked_model_columns(df_raw, impute_missing_hb=impute_missing_hb)
    params = load_locked_parameters()
    report: Dict[str, object] = {
        "version": params["version"],
        "model_family": params["model_family"],
        "cohorts": {},
        "paired_delta_c_index": {},
        "reclassification_15_30": {},
        "dca_3yr": {},
    }

    cohort_col = "cohort_3way" if "cohort_3way" in df.columns else None
    groups = list(df.groupby(cohort_col)) if cohort_col else [("All", df)]
    for cname, part in groups:
        key = str(cname)
        strata = part["center"].to_numpy() if ("center" in part.columns and key == "External_Test" and part["center"].nunique() > 1) else None
        cm, dm, pd_m = _evaluate_cohort_slice(part, strata=strata, n_boot=n_boot, seed=seed)
        report["cohorts"][key] = cm
        report["dca_3yr"][key] = dm
        report["paired_delta_c_index"][key] = pd_m
        if key != "Training":
            report["reclassification_15_30"][key] = evaluate_reclassification_3x3(
                part, "clinical_tier", "mspace_tier", strata=strata, n_boot=n_boot, seed=seed
            )

    if cohort_col and set(df[cohort_col]).issuperset({"Internal_Test", "External_Test"}):
        pooled = df[df[cohort_col].isin(["Internal_Test", "External_Test"])]
        p_strata = pooled["center"].to_numpy() if ("center" in pooled.columns and pooled["center"].nunique() > 1) else None
        cm_p, dm_p, pd_p = _evaluate_cohort_slice(pooled, strata=p_strata, n_boot=n_boot, seed=seed)
        report["cohorts"]["Pooled_Test"] = cm_p
        report["dca_3yr"]["Pooled_Test"] = dm_p
        report["paired_delta_c_index"]["Pooled_Test"] = pd_p
        report["reclassification_15_30"]["Pooled_Test"] = evaluate_reclassification_3x3(
            pooled, "clinical_tier", "mspace_tier", strata=p_strata, n_boot=n_boot, seed=seed
        )
        if "mspace_auto_tier" in pooled.columns:
            report["manual_vs_auto_migration_pooled"] = evaluate_manual_vs_auto_migration_3x3(pooled)
        in_test = df[df[cohort_col] == "Internal_Test"]
        report["exploratory_internal_test_recalibration"] = evaluate_exploratory_baseline_hazard_recalibration(in_test, "mspace_risk3y")

    report["granular_8stage_figo"] = evaluate_granular_8stage_figo(df, n_boot=n_boot, seed=seed)
    report["era_and_rt_sensitivity"] = evaluate_era_and_rt_sensitivity_cox(df)
    return report


def generate_synthetic_cohort_for_selftest(n: int = 300, seed: int = 20261216) -> pd.DataFrame:
    """Create a deterministic synthetic three-cohort dataset for automated pipeline verification."""
    rng = np.random.default_rng(seed)
    n_tr = max(int(round(0.44 * n)), 10)
    n_in = max(int(round(0.24 * n)), 10)
    n_ex = max(n - n_tr - n_in, 10)
    n = n_tr + n_in + n_ex
    cohorts = np.array(["Training"] * n_tr + ["Internal_Test"] * n_in + ["External_Test"] * n_ex)
    centers = np.where(cohorts != "External_Test", "Center_1", np.where(np.arange(n) < (n - max(n_ex // 4, 5)), "Center_2", "Center_3"))
    figo8 = rng.choice(list(FIGO_8_STAGES), size=n, p=[0.08, 0.08, 0.24, 0.06, 0.13, 0.28, 0.08, 0.05])
    t_cat = np.where(np.isin(figo8, ["IIIA", "IIIB"]), "T3", np.where(figo8 == "IVA", "T4", "T1b3-T2b"))
    ln_cat = np.where(figo8 == "IIIC1", "Pelvic", np.where(figo8 == "IIIC2", "Para-aortic", "Negative"))
    diam = np.clip(rng.normal(5.2, 1.3, size=n), 2.5, 9.5)
    age = np.round(np.clip(rng.normal(55.0, 9.0, size=n), 28.0, 79.0), 1)
    hb = np.clip(rng.normal(12.0, 1.5, size=n), 8.0, 15.8)
    hist = rng.choice(["SCC", "Adenocarcinoma"], size=n, p=[0.88, 0.12])
    msh = np.clip(rng.normal(0.415, 0.062, size=n), 0.26, 0.59)
    moran_t2 = np.clip(1.0 - (msh + rng.normal(0.10, 0.02, size=n)), 0.18, 0.82)
    msh_auto = np.clip(msh + rng.normal(0.002, 0.018, size=n), 0.25, 0.60)

    is_3t = rng.binomial(1, 0.64, size=n)
    # Match Center 1 protocol structure (3.0T == b1000 in Center 1; mixed in Centers 2-3)
    b_val = np.where(centers == "Center_1", np.where(is_3t == 1, 1000, 800), rng.choice([800, 1000], size=n, p=[0.45, 0.55]))

    lin_haz = 0.85 * ((msh - 0.4107) / 0.0626) + 0.25 * (diam - 5.2) + 0.55 * (ln_cat != "Negative")
    surv_u = rng.uniform(0.01, 0.99, size=n)
    t_event = -np.log(surv_u) / (0.0065 * np.exp(lin_haz))
    t_cens = rng.uniform(38.0, 72.0, size=n)
    pfs_time = np.round(np.minimum(t_event, t_cens), 2)
    pfs_event = (t_event <= t_cens).astype(int)

    return pd.DataFrame({
        "patient_id": [f"SYN_{i:04d}" for i in range(n)],
        "cohort_3way": cohorts,
        "center": centers,
        "age_years": age,
        "figo_2018_stage": figo8,
        "clinical_t_stage_3cat": t_cat,
        "lymph_node_status": ln_cat,
        "tumor_max_diameter_cm": diam,
        "hemoglobin_g_dl": hb,
        "histology": hist,
        "mshscore": msh,
        "moran_i_t2fs": moran_t2,
        "mshscore_auto": msh_auto,
        "mri_field_strength": np.where(is_3t == 1, "3.0T", "1.5T"),
        "b_value_high": b_val,
        "calendar_era": rng.choice(["2018-2021", "2022-2025"], size=n, p=[0.65, 0.35]),
        "ott_gt_56d": rng.binomial(1, 0.26, size=n),
        "rt_interruption_gt_7d": rng.binomial(1, 0.22, size=n),
        "igabt_completed": rng.binomial(1, 0.97, size=n),
        "platinum_lt_5cycles": rng.binomial(1, 0.25, size=n),
        "pfs_time_months": pfs_time,
        "pfs_event": pfs_event,
    })


def main():
    parser = argparse.ArgumentParser(description="Reproduce mSPACE principal and R1 sensitivity survival analyses.")
    parser.add_argument("--csv", type=Path, default=None, help="Path to patient-level CSV dataset.")
    parser.add_argument("--out", type=Path, default=None, help="Output directory for JSON/CSV summaries.")
    parser.add_argument("--n-boot", type=int, default=500, help="Number of bootstrap resamples (default: 500).")
    parser.add_argument(
        "--impute-missing-hb",
        action="store_true",
        help="Impute missing baseline hemoglobin_g_dl via the locked Supplementary Table 8 training regression equation.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run 500-resample synthetic end-to-end verification test.")
    args = parser.parse_args()

    if args.self_test:
        df_syn = generate_synthetic_cohort_for_selftest(n=300, seed=20261216)
        rep = run_full_reproduction_pipeline(df_syn, n_boot=500, seed=20261216)
        assert "Pooled_Test" in rep["reclassification_15_30"]
        assert "Pooled_Test" in rep["paired_delta_c_index"]
        assert "mSPACE_vs_Binary_FIGO" in rep["paired_delta_c_index"]["Pooled_Test"]
        assert "Binary_FIGO" in rep["dca_3yr"]["Pooled_Test"]
        assert "Pooled_Test" in rep["granular_8stage_figo"]
        ext_cmp = rep["paired_delta_c_index"]["External_Test"]["mSPACE_vs_Clinical"]
        assert "p_value_holm_primary" in ext_cmp and "p_value_holm_primary_raw" in ext_cmp
        assert "is_b1000" not in rep["era_and_rt_sensitivity"]["panel_c_rt_and_era_adjusted_cohorts"]["Training"]["covariates_included"]
        assert "is_b1000" in rep["era_and_rt_sensitivity"]["panel_c_rt_and_era_adjusted_cohorts"]["External_Test"]["covariates_included"]
        assert abs(rep["exploratory_internal_test_recalibration"]["post_recal_oe_ratio"] - 1.0) <= 0.02
        print("Self-test PASSED cleanly (n=300, n_boot=500). Keys verified:", list(rep.keys()))
        return

    if args.csv is None or args.out is None:
        parser.error("Both --csv and --out are required unless --self-test is specified.")

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    report = run_full_reproduction_pipeline(df, n_boot=args.n_boot, seed=20261216, impute_missing_hb=args.impute_missing_hb)
    out_file = args.out / "reproduction_summary.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved complete principal and R1 reproduction summary to", out_file)


if __name__ == "__main__":
    main()
