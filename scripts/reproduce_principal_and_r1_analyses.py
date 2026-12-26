"""Principal and R1 sensitivity survival analysis pipeline for mSPACE.

Implements the exact statistical evaluation methods described in the Methods section:
1. Locked mSPACE, mSPACE-T2FS, mSPACE-Auto, and 5-variable Clinical model linear predictors and 3-year risks;
2. 60-month truncated Harrell's C-index, 500-resample (center-stratified externally) paired bootstrap delta
   C-index with percentile 95% CIs, two-sided normal-theory Wald P-values derived from paired bootstrap
   standard errors, Holm-Bonferroni adjustment across the primary Clinical and Binary FIGO benchmarks in
   each validation cohort, and IPCW cumulative/dynamic 3-year time-dependent ROC/AUC;
3. 3-year Kaplan-Meier observed risk (with Clopper-Pearson exact upper bound where 36-month events = 0),
   probability O:E ratio (delta-method log-scale 95% CI), aggregate complementary log-log cumulative-hazard
   calibration offset (gamma_0, 95% CI), Cox calibration slope (95% CI), and local threshold-neighborhood
   calibration bands (10-<20% and 22.5-<37.5%);
4. 3x3 categorical risk-reclassification matrices and censoring-adjusted 3-year categorical NRI (95% CI) at
   the 15% and 30% thresholds, plus 3x3 manual mSPACE versus automated mSPACE-Auto risk migration
   (quadratic weighted Cohen's kappa and 30% threshold crossing frequencies);
5. Granular 8-stage 2018 FIGO (IB3-IVA) Cox comparison (500 bootstrap resamples across Training, Internal,
   External, and Pooled validation cohorts), calendar accrual era (2018-2021 versus 2022-2025) stratification
   and MSHscore-by-era interaction test, and exploratory post-baseline radiotherapy-delivery adjusted
   multivariable Cox models matching Supplementary Table 1 (Panels B and C);
6. Strictly separated exploratory multiplicative baseline-hazard updating S_{0,recal}(36) = S_0(36)^alpha,
   exact half-open threshold-crossing risk intervals,high/intermediate stratum downgrade proportions, and
   pre/post-recalibration 3-year IPCW & Kaplan-Meier censoring-adjusted decision curve net benefit.

Usage:
    python scripts/reproduce_principal_and_r1_analyses.py --csv path/to/cohort_dataset.csv --out results/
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

from mspace_msh import load_locked_parameters

RISK_TIERS_CODE = ("Low_<15%", "Intermediate_15-30%", "High_>=30%")
FIGO_8_STAGES = ("IB3", "IIA", "IIB", "IIIA", "IIIB", "IIIC1", "IIIC2", "IVA")
FIGO_STAGE_II_MAX = {"IB3", "IIA", "IIA1", "IIA2", "IIB"}


def assign_risk_tier(prob_3yr: np.ndarray) -> np.ndarray:
    """Assign 3-year predicted probabilities to Low (<15%), Intermediate (15-<30%), or High (>=30%)."""
    p = np.asarray(prob_3yr, dtype=float)
    return np.where(p < 0.15, "Low_<15%", np.where(p < 0.30, "Intermediate_15-30%", "High_>=30%"))


def holm_bonferroni_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
    """Apply step-down Holm-Bonferroni multiplicity adjustment across a family of two-sided P-values."""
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
        out[k] = round(running_max, 4)
    return out


def ensure_locked_model_columns(df_in: pd.DataFrame) -> pd.DataFrame:
    """Compute locked mSPACE, mSPACE-T2FS, mSPACE-Auto, Clinical, and Binary FIGO scores if not pre-populated."""
    df = df_in.copy()
    params = load_locked_parameters()
    models = params["models"]

    t_cat = df["clinical_t_stage_3cat"].astype(str) if "clinical_t_stage_3cat" in df.columns else pd.Series("T1b3-T2b", index=df.index)
    ln_cat = df["lymph_node_status"].astype(str) if "lymph_node_status" in df.columns else pd.Series("Negative", index=df.index)
    hist_cat = df["histology"].astype(str) if "histology" in df.columns else pd.Series("SCC", index=df.index)

    i_t3 = (t_cat == "T3").astype(float).to_numpy()
    i_t4 = (t_cat == "T4").astype(float).to_numpy()
    i_pelvic = ln_cat.str.contains("Pelvic", case=False, na=False).astype(float).to_numpy()
    i_para = ln_cat.str.contains("Para", case=False, na=False).astype(float).to_numpy()
    i_nonscc = (~hist_cat.isin(["SCC", "Squamous"])).astype(float).to_numpy()
    diam = df["tumor_max_diameter_cm"].to_numpy(float)
    hb = df["hemoglobin_g_dl"].to_numpy(float)

    msh3 = df["mshscore"].to_numpy(float)
    msh_t2 = (1.0 - df["moran_i_t2fs"].to_numpy(float)) if "moran_i_t2fs" in df.columns else msh3
    msh_auto = df["mshscore_auto"].to_numpy(float) if "mshscore_auto" in df.columns else msh3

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

    for prefix, src_lp_candidates, src_r3_candidates, mkey, mvec in [
        ("mspace", ("mspace_lp_locked", "mspace_model_lp"), ("mspace_risk3y_locked", "mspace_pred_risk_3y_locked", "mspace_pred_risk_3y"), "mSPACE", msh3),
        ("mspace_t2fs", ("mspace_t2fs_lp_locked", "_eta_t2"), ("mspace_t2fs_risk3y_locked",), "mSPACE-T2FS", msh_t2),
        ("mspace_auto", ("mspace_auto_lp_locked",), ("mspace_auto_risk3y_locked",), "mSPACE-Auto", msh_auto),
        ("clinical", ("clin_lp_locked", "clin_model_lp"), ("clin_pred_risk_3y_locked", "clin_pred_risk_3y"), "Clinical", msh3),
    ]:
        eta_calc, r3_calc = _eval_spec(mkey, mvec)
        lp_found = next((c for c in src_lp_candidates if c in df.columns), None)
        r3_found = next((c for c in src_r3_candidates if c in df.columns), None)
        df[f"{prefix}_lp"] = df[lp_found].to_numpy(float) if lp_found else eta_calc
        df[f"{prefix}_risk3y"] = (
            df[r3_found].to_numpy(float)
            if r3_found
            else (1.0 - np.power(float(models[mkey]["baseline_survival_S0"]["36"]), np.exp(df[f"{prefix}_lp"].to_numpy(float))) if lp_found else r3_calc)
        )
        df[f"{prefix}_tier"] = assign_risk_tier(df[f"{prefix}_risk3y"].to_numpy(float))

    if "figo_binary_iii_iva" not in df.columns:
        if "figo_binary_group" in df.columns:
            df["figo_binary_iii_iva"] = df["figo_binary_group"].astype(str).str.contains("III", case=False, na=False).astype(float)
        elif "figo_2018_stage" in df.columns:
            df["figo_binary_iii_iva"] = (~df["figo_2018_stage"].astype(str).isin(FIGO_STAGE_II_MAX)).astype(float)
        else:
            df["figo_binary_iii_iva"] = ((i_t3 + i_t4 + i_pelvic + i_para) > 0).astype(float)

    return df


def harrell_c_index_60m(time: np.ndarray, event: np.ndarray, score: np.ndarray) -> float:
    """Compute 60-month truncated Harrell's concordance index (standard Harrell tied-event pair rule)."""
    t_arr = np.asarray(time, dtype=float)
    e_arr = np.asarray(event, dtype=int)
    s_arr = np.asarray(score, dtype=float)
    e60 = np.where(t_arr > 60.0, 0, e_arr)
    t60 = np.minimum(t_arr, 60.0)
    n = len(t60)
    conc, perm = 0.0, 0.0
    for i in range(n):
        if e60[i] != 1:
            continue
        m = (t60 > t60[i]) | ((t60 == t60[i]) & (e60 == 0))
        cnt = int(m.sum())
        if cnt:
            perm += cnt
            conc += float((s_arr[i] > s_arr[m]).sum()) + 0.5 * float((s_arr[i] == s_arr[m]).sum())
        mt = (np.arange(n) > i) & (t60 == t60[i]) & (e60 == 1)
        if mt.any():
            t_cnt = int(mt.sum())
            perm += t_cnt
            conc += 0.5 * float(t_cnt)
    return conc / perm if perm > 0 else float("nan")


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

    Reports percentile 95% CIs and normal-theory two-sided Wald P-value derived from the paired
    bootstrap standard error, matching Methods ('Model evaluation' & 'Statistical analysis').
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
    else:
        se_boot = float("nan")
        p_wald = float("nan")

    return {
        "c_index_a": round(ca_pt, 3),
        "c_index_a_ci95": [round(float(np.percentile(ca_bs, 2.5)), 3), round(float(np.percentile(ca_bs, 97.5)), 3)],
        "c_index_b": round(cb_pt, 3),
        "c_index_b_ci95": [round(float(np.percentile(cb_bs, 2.5)), 3), round(float(np.percentile(cb_bs, 97.5)), 3)],
        "delta_a_minus_b": round(delta_pt, 3),
        "delta_se_boot": round(se_boot, 4) if not math.isnan(se_boot) else float("nan"),
        "delta_ci95": [round(float(np.percentile(d_arr, 2.5)), 3), round(float(np.percentile(d_arr, 97.5)), 3)],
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

    For zero-event cells by ``horizon`` (as in Supplementary Table 12), uses the exact one-sided/two-sided
    Clopper-Pearson binomial upper bound ``1 - 0.025**(1 / n_at_horizon_or_n)``.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    n = len(t)
    if n == 0:
        return {
            "n": 0, "events_total": 0, "events_by_t": 0,
            "surv_raw": float("nan"), "risk_raw": float("nan"), "se_risk": 0.0,
            "risk_pct": float("nan"), "risk_ci95_pct": [float("nan"), float("nan")],
        }

    order = np.argsort(t)
    ts, es = t[order], e[order]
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

    if ev_by_t == 0 and n > 0:
        n_eff = max(int((t >= horizon).sum()), 1) if (t >= horizon).any() else n
        cp_hi = 1.0 - (0.025 ** (1.0 / float(n_eff)))
        r_ci = [0.0, round(100.0 * cp_hi, 1)]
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
        "surv_raw": s_val,
        "risk_raw": risk,
        "se_risk": se_s,
        "surv_pct": round(100.0 * s_val, 1),
        "risk_pct": round(100.0 * risk, 1),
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

    obs_p = max(float(km["risk_raw"]), 1e-6)
    pred_p = max(float(np.mean(pred)), 1e-6)
    se_obs = max(float(km["se_risk"]), 1e-4)
    oe = obs_p / pred_p
    se_log_oe = se_obs / obs_p
    oe_ci = [round(oe * math.exp(-1.96 * se_log_oe), 2), round(oe * math.exp(1.96 * se_log_oe), 2)]

    gamma0 = math.log(-math.log(1.0 - min(obs_p, 0.9999))) - math.log(-math.log(1.0 - min(pred_p, 0.9999)))
    se_gamma0 = se_obs / ((1.0 - min(obs_p, 0.9999)) * abs(math.log(1.0 - min(obs_p, 0.9999))))

    cph = CoxPHFitter()
    cph.fit(pd.DataFrame({"T": np.minimum(t, 60.0), "E": np.where(t > 60.0, 0, e), "lp": lp}), "T", "E")
    slope = float(cph.params_["lp"])
    slope_se = float(cph.standard_errors_["lp"])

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
        "c_index_60m": round(c_idx, 3),
        "auc_3yr_ipcw": round(auc_3y, 3),
        "obs_3yr_risk_pct": km["risk_pct"],
        "pred_3yr_risk_pct": round(100.0 * pred_p, 1),
        "oe_ratio": round(oe, 2),
        "oe_ci95": oe_ci,
        "cumhaz_offset_gamma0": round(gamma0, 3),
        "cumhaz_offset_ci95": [round(gamma0 - 1.96 * se_gamma0, 3), round(gamma0 + 1.96 * se_gamma0, 3)],
        "calibration_slope": round(slope, 2),
        "calibration_slope_ci95": [round(slope - 1.96 * slope_se, 2), round(slope + 1.96 * slope_se, 2)],
        "local_threshold_bands": local_bands,
    }


def evaluate_reclassification_3x3(
    df_sub: pd.DataFrame,
    ref_tier_col: str = "clinical_tier",
    new_tier_col: str = "mspace_tier",
    n_boot: int = 500,
    seed: int = 20261216,
) -> Dict[str, object]:
    """3x3 categorical risk reclassification at 15% and 30% cutoffs and censoring-adjusted 3-year categorical NRI."""
    rank_map = {k: i for i, k in enumerate(RISK_TIERS_CODE)}
    cells = []
    for rt in RISK_TIERS_CODE:
        for nt in RISK_TIERS_CODE:
            part = df_sub[(df_sub[ref_tier_col] == rt) & (df_sub[new_tier_col] == nt)]
            km = km_horizon_risk_with_ci(part["pfs_time_months"].to_numpy(float), part["pfs_event"].to_numpy(int), 36.0)
            cells.append({
                "reference_tier": rt,
                "mspace_tier": nt,
                "n": km["n"],
                "events_3y": km["events_by_t"],
                "events_total": km["events_total"],
                "obs_3yr_risk_pct": km["risk_pct"],
                "obs_3yr_ci95_pct": km["risk_ci95_pct"],
            })

    up_m = df_sub[new_tier_col].map(rank_map) > df_sub[ref_tier_col].map(rank_map)
    dn_m = df_sub[new_tier_col].map(rank_map) < df_sub[ref_tier_col].map(rank_map)
    ih_m = (df_sub[ref_tier_col] == "Intermediate_15-30%") & (df_sub[new_tier_col] == "High_>=30%")

    km_up = km_horizon_risk_with_ci(df_sub.loc[up_m, "pfs_time_months"].to_numpy(float), df_sub.loc[up_m, "pfs_event"].to_numpy(int), 36.0)
    km_dn = km_horizon_risk_with_ci(df_sub.loc[dn_m, "pfs_time_months"].to_numpy(float), df_sub.loc[dn_m, "pfs_event"].to_numpy(int), 36.0)
    km_ih = km_horizon_risk_with_ci(df_sub.loc[ih_m, "pfs_time_months"].to_numpy(float), df_sub.loc[ih_m, "pfs_event"].to_numpy(int), 36.0)

    def _km_nri(d: pd.DataFrame) -> Tuple[float, float, float]:
        ka = km_horizon_risk_with_ci(d["pfs_time_months"].to_numpy(float), d["pfs_event"].to_numpy(int), 36.0)
        p_ev = max(float(ka["risk_raw"]), 1e-6)
        u = d[new_tier_col].map(rank_map) > d[ref_tier_col].map(rank_map)
        dn = d[new_tier_col].map(rank_map) < d[ref_tier_col].map(rank_map)
        pu, pdn = float(u.mean()), float(dn.mean())
        ru = float(km_horizon_risk_with_ci(d.loc[u, "pfs_time_months"].to_numpy(float), d.loc[u, "pfs_event"].to_numpy(int), 36.0)["risk_raw"]) if u.sum() else 0.0
        rd = float(km_horizon_risk_with_ci(d.loc[dn, "pfs_time_months"].to_numpy(float), d.loc[dn, "pfs_event"].to_numpy(int), 36.0)["risk_raw"]) if dn.sum() else 0.0
        ne = (ru * pu - rd * pdn) / p_ev
        nne = ((1.0 - rd) * pdn - (1.0 - ru) * pu) / max(1.0 - p_ev, 1e-6)
        return ne, nne, ne + nne

    ne_pt, nne_pt, _ = _km_nri(df_sub)
    rng = np.random.default_rng(seed)
    nri_bs = [
        _km_nri(df_sub.iloc[rng.integers(0, len(df_sub), size=len(df_sub))])[2]
        for _ in range(n_boot)
    ]
    ne_r, nne_r = round(ne_pt, 3), round(nne_pt, 3)

    return {
        "n": int(len(df_sub)),
        "cells_3x3": cells,
        "upgraded": {"n": km_up["n"], "events_3y": km_up["events_by_t"], "obs_3yr_risk_pct": km_up["risk_pct"], "ci95": km_up["risk_ci95_pct"]},
        "clinical_int_to_mspace_high": {"n": km_ih["n"], "events_3y": km_ih["events_by_t"], "obs_3yr_risk_pct": km_ih["risk_pct"], "ci95": km_ih["risk_ci95_pct"]},
        "downgraded": {"n": km_dn["n"], "events_3y": km_dn["events_by_t"], "obs_3yr_risk_pct": km_dn["risk_pct"], "ci95": km_dn["risk_ci95_pct"]},
        "concordant_n": int((~up_m & ~dn_m).sum()),
        "categorical_NRI_3yr": {
            "event_nri": ne_r,
            "nonevent_nri": nne_r,
            "total_nri": round(ne_r + nne_r, 3),
            "ci95": [round(float(np.percentile(nri_bs, 2.5)), 3), round(float(np.percentile(nri_bs, 97.5)), 3)],
        },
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
    tr = df[df["cohort_3way"] == "Training"].copy()
    if len(tr) < 20:
        return {}

    present_stages = [stg for stg in FIGO_8_STAGES[1:] if (tr["figo_2018_stage"].astype(str) == stg).sum() >= 1]

    def _design(sub: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame({
            "T": np.minimum(sub["pfs_time_months"].to_numpy(float), 60.0),
            "E": np.where(sub["pfs_time_months"].to_numpy(float) > 60.0, 0, sub["pfs_event"].to_numpy(int)),
        })
        for stg in present_stages:
            out[f"S_{stg}"] = (sub["figo_2018_stage"].astype(str).to_numpy() == stg).astype(float)
        return out

    cph = CoxPHFitter(penalizer=0.0)
    try:
        cph.fit(_design(tr), duration_col="T", event_col="E")
    except Exception:
        cph = CoxPHFitter(penalizer=1e-4)
        cph.fit(_design(tr), duration_col="T", event_col="E")

    cohort_masks = [
        ("Training", df["cohort_3way"] == "Training"),
        ("Internal_Test", df["cohort_3way"] == "Internal_Test"),
        ("External_Test", df["cohort_3way"] == "External_Test"),
        ("Pooled_Test", df["cohort_3way"].isin(["Internal_Test", "External_Test"])),
    ]
    out_res = {}
    for cname, mask in cohort_masks:
        sub = df[mask]
        if len(sub) < 10:
            continue
        X_s = _design(sub).drop(columns=["T", "E"])
        lp_figo8 = X_s.to_numpy(float) @ cph.params_.reindex(X_s.columns).to_numpy(float)
        strata = sub["center"].to_numpy() if ("center" in sub.columns and cname in ("External_Test", "Pooled_Test")) else None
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
    d = ensure_locked_model_columns(df)
    d["msh_z"] = (d["mshscore"].to_numpy(float) - 0.4107) / 0.0626

    if "mri_field_strength" in d.columns:
        d["is_3t"] = d["mri_field_strength"].astype(str).str.contains("3").astype(float)
    if "b_value_high" in d.columns:
        d["is_b1000"] = (pd.to_numeric(d["b_value_high"], errors="coerce").fillna(800.0) >= 950.0).astype(float)
    elif "scanner_id" in d.columns:
        d["is_b1000"] = d["scanner_id"].astype(str).isin(["S2", "S3", "S5", "S7"]).astype(float)

    center_dummies: List[str] = []
    if "center" in d.columns:
        uniq_c = sorted(pd.unique(d["center"].astype(str)))
        for uc in uniq_c[1:]:
            cname = f"center_{uc}"
            d[cname] = (d["center"].astype(str) == uc).astype(float)
            center_dummies.append(cname)

    era_col = next((c for c in ("calendar_era", "accrual_era") if c in d.columns), None)
    if era_col is not None:
        d["is_late_era"] = d[era_col].astype(str).str.contains("2022").astype(float)
        # Panel B: Era-specific clinically & center-adjusted MSHscore HR + formal interaction test
        era_strata_out = {}
        for elbl, eval_v in [("2018-2021", 0.0), ("2022-2025", 1.0)]:
            sub_e = d[d["is_late_era"] == eval_v]
            if len(sub_e) >= 15 and int(sub_e["pfs_event"].sum()) >= 5:
                covs_e = ["msh_z", "clinical_lp", *[c for c in center_dummies if sub_e[c].nunique() > 1]]
                cph_e = CoxPHFitter(penalizer=1e-4)
                cph_e.fit(sub_e[["pfs_time_months", "pfs_event", *covs_e]], duration_col="pfs_time_months", event_col="pfs_event")
                b_m, se_m = float(cph_e.params_["msh_z"]), float(cph_e.standard_errors_["msh_z"])
                era_strata_out[elbl] = {
                    "n": int(len(sub_e)),
                    "events": int(sub_e["pfs_event"].sum()),
                    "msh_hr_per_sd": round(math.exp(b_m), 2),
                    "ci95": [round(math.exp(b_m - 1.96 * se_m), 2), round(math.exp(b_m + 1.96 * se_m), 2)],
                    "p_value": float(cph_e.summary.loc["msh_z", "p"]),
                }
        out["panel_b_by_accrual_era"] = era_strata_out

        d["msh_x_era"] = d["msh_z"] * d["is_late_era"]
        covs_int = ["msh_z", "clinical_lp", "is_late_era", "msh_x_era", *[c for c in center_dummies if d[c].nunique() > 1]]
        cph_i = CoxPHFitter(penalizer=1e-4)
        cph_i.fit(d[["pfs_time_months", "pfs_event", *covs_int]], duration_col="pfs_time_months", event_col="pfs_event")
        out["p_interaction_era_x_mshscore"] = round(float(cph_i.summary.loc["msh_x_era", "p"]), 3)

    # Panel C: Exploratory post-baseline RT + era + protocol + center adjusted multivariable Cox models across cohorts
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
        for sname, sub_d in cohort_slices:
            if len(sub_d) < 20 or int(sub_d["pfs_event"].sum()) < 8:
                continue
            active_covs = ["msh_z", "clinical_lp", *[c for c in [*avail_rt, *center_dummies] if sub_d[c].nunique() > 1]]
            cph_rt = CoxPHFitter(penalizer=1e-4)
            cph_rt.fit(sub_d[["pfs_time_months", "pfs_event", *active_covs]], duration_col="pfs_time_months", event_col="pfs_event")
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
    """Compute both Cohort-wide IPCW and Subgroup-KM censoring-adjusted 3-year Decision Curve Analysis net benefit.

    Primary DCA curves and Table 2 / Supplementary Table 9 net benefits use Cohort-wide IPCW censoring weights
    G(t) (matching ``ipcw_cumulative_dynamic_auc``), while Subgroup-KM net benefit (Vickers et al. 2008) is
    reported alongside for direct diagnostic comparison.
    """
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    p = np.asarray(pred_risk_3y, dtype=float)
    n = max(len(t), 1)

    g_t_arr, g_v_arr = _censoring_km_curve(t, e)
    g_36 = float(_eval_step_curve(g_t_arr, g_v_arr, np.array([36.0]))[0])
    km_all = km_horizon_risk_with_ci(t, e, 36.0)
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
            r_pos_km = float(km_horizon_risk_with_ci(t[pos], e[pos], 36.0)["risk_raw"])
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


def run_full_reproduction_pipeline(df_raw: pd.DataFrame, n_boot: int = 500, seed: int = 20261216) -> Dict[str, object]:
    """Execute complete principal and R1 sensitivity survival analysis pipeline on a cohort DataFrame."""
    df = ensure_locked_model_columns(df_raw)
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
        t_p = part["pfs_time_months"].to_numpy(float)
        e_p = part["pfs_event"].to_numpy(int)
        report["cohorts"][key] = {
            "mSPACE": evaluate_cohort(part, "mspace_lp", "mspace_risk3y"),
            "Clinical": evaluate_cohort(part, "clinical_lp", "clinical_risk3y"),
            "mSPACE_T2FS": evaluate_cohort(part, "mspace_t2fs_lp", "mspace_t2fs_risk3y"),
            "mSPACE_Auto": evaluate_cohort(part, "mspace_auto_lp", "mspace_auto_risk3y"),
        }
        report["dca_3yr"][key] = {
            "mSPACE": censoring_adjusted_dca_3yr(t_p, e_p, part["mspace_risk3y"].to_numpy(float)),
            "Clinical": censoring_adjusted_dca_3yr(t_p, e_p, part["clinical_risk3y"].to_numpy(float)),
        }
        strata = part["center"].to_numpy() if ("center" in part.columns and key == "External_Test") else None
        cmp_clin = paired_bootstrap_delta_c_index(t_p, e_p, part["mspace_lp"].to_numpy(float), part["clinical_lp"].to_numpy(float), strata=strata, n_boot=n_boot, seed=seed)
        cmp_figo2 = paired_bootstrap_delta_c_index(t_p, e_p, part["mspace_lp"].to_numpy(float), part["figo_binary_iii_iva"].to_numpy(float), strata=strata, n_boot=n_boot, seed=seed)
        holm_primary = holm_bonferroni_adjust({
            "mSPACE_vs_Clinical": float(cmp_clin["p_value"]),
            "mSPACE_vs_Binary_FIGO": float(cmp_figo2["p_value"]),
        })
        cmp_clin["p_value_holm_primary"] = holm_primary["mSPACE_vs_Clinical"]
        cmp_figo2["p_value_holm_primary"] = holm_primary["mSPACE_vs_Binary_FIGO"]

        report["paired_delta_c_index"][key] = {
            "mSPACE_vs_Clinical": cmp_clin,
            "mSPACE_vs_Binary_FIGO": cmp_figo2,
            "mSPACE_T2FS_vs_mSPACE": paired_bootstrap_delta_c_index(
                t_p, e_p, part["mspace_t2fs_lp"].to_numpy(float), part["mspace_lp"].to_numpy(float),
                strata=strata, n_boot=n_boot, seed=seed,
            ),
            "mSPACE_Auto_vs_mSPACE": paired_bootstrap_delta_c_index(
                t_p, e_p, part["mspace_auto_lp"].to_numpy(float), part["mspace_lp"].to_numpy(float),
                strata=strata, n_boot=n_boot, seed=seed,
            ),
        }
        if key != "Training":
            report["reclassification_15_30"][key] = evaluate_reclassification_3x3(part, "clinical_tier", "mspace_tier", n_boot=n_boot, seed=seed)

    if cohort_col and set(df[cohort_col]).issuperset({"Internal_Test", "External_Test"}):
        pooled = df[df[cohort_col].isin(["Internal_Test", "External_Test"])]
        tp_pool = pooled["pfs_time_months"].to_numpy(float)
        ep_pool = pooled["pfs_event"].to_numpy(int)
        report["dca_3yr"]["Pooled_Test"] = {
            "mSPACE": censoring_adjusted_dca_3yr(tp_pool, ep_pool, pooled["mspace_risk3y"].to_numpy(float)),
            "Clinical": censoring_adjusted_dca_3yr(tp_pool, ep_pool, pooled["clinical_risk3y"].to_numpy(float)),
        }
        report["reclassification_15_30"]["Pooled_Test"] = evaluate_reclassification_3x3(pooled, "clinical_tier", "mspace_tier", n_boot=n_boot, seed=seed)
        report["manual_vs_auto_migration_pooled"] = evaluate_manual_vs_auto_migration_3x3(pooled)
        in_test = df[df[cohort_col] == "Internal_Test"]
        report["exploratory_internal_test_recalibration"] = evaluate_exploratory_baseline_hazard_recalibration(in_test, "mspace_risk3y")

    report["granular_8stage_figo"] = evaluate_granular_8stage_figo(df, n_boot=n_boot, seed=seed)
    report["era_and_rt_sensitivity"] = evaluate_era_and_rt_sensitivity_cox(df)
    return report


def generate_synthetic_cohort_for_selftest(n: int = 300, seed: int = 20261216) -> pd.DataFrame:
    """Create a deterministic synthetic three-cohort dataset for automated pipeline verification."""
    rng = np.random.default_rng(seed)
    n_tr = max(int(round(0.44 * n)), 80)
    n_in = max(int(round(0.24 * n)), 45)
    n_ex = n - n_tr - n_in
    cohorts = np.array(["Training"] * n_tr + ["Internal_Test"] * n_in + ["External_Test"] * n_ex)
    centers = np.where(cohorts != "External_Test", "Center_1", np.where(np.arange(n) < (n - max(n_ex // 5, 10)), "Center_2", "Center_3"))
    figo8 = rng.choice(list(FIGO_8_STAGES), size=n, p=[0.08, 0.08, 0.24, 0.06, 0.13, 0.28, 0.08, 0.05])
    t_cat = np.where(np.isin(figo8, ["IIIA", "IIIB"]), "T3", np.where(figo8 == "IVA", "T4", "T1b3-T2b"))
    ln_cat = np.where(figo8 == "IIIC1", "Pelvic", np.where(figo8 == "IIIC2", "Para-aortic", "Negative"))
    diam = np.clip(rng.normal(5.2, 1.3, size=n), 2.5, 9.5)
    hb = np.clip(rng.normal(12.0, 1.5, size=n), 8.0, 15.8)
    hist = rng.choice(["SCC", "Adenocarcinoma"], size=n, p=[0.88, 0.12])
    msh = np.clip(rng.normal(0.415, 0.062, size=n), 0.26, 0.59)
    moran_t2 = np.clip(1.0 - (msh + rng.normal(0.10, 0.02, size=n)), 0.18, 0.82)
    msh_auto = np.clip(msh + rng.normal(0.002, 0.018, size=n), 0.25, 0.60)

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
        "figo_2018_stage": figo8,
        "clinical_t_stage_3cat": t_cat,
        "lymph_node_status": ln_cat,
        "tumor_max_diameter_cm": diam,
        "hemoglobin_g_dl": hb,
        "histology": hist,
        "mshscore": msh,
        "moran_i_t2fs": moran_t2,
        "mshscore_auto": msh_auto,
        "mri_field_strength": rng.choice(["1.5T", "3.0T"], size=n, p=[0.36, 0.64]),
        "b_value_high": rng.choice([800, 1000], size=n, p=[0.41, 0.59]),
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
    parser.add_argument("--self-test", action="store_true", help="Run synthetic end-to-end verification test.")
    args = parser.parse_args()

    if args.self_test:
        df_syn = generate_synthetic_cohort_for_selftest()
        rep = run_full_reproduction_pipeline(df_syn, n_boot=60, seed=20261216)
        assert "Pooled_Test" in rep["reclassification_15_30"]
        assert "Pooled_Test" in rep["granular_8stage_figo"]
        assert "p_value_holm_primary" in rep["paired_delta_c_index"]["External_Test"]["mSPACE_vs_Clinical"]
        assert "exploratory_internal_test_recalibration" in rep
        print("Self-test PASSED cleanly. Keys verified:", list(rep.keys()))
        return

    if args.csv is None or args.out is None:
        parser.error("Both --csv and --out are required unless --self-test is specified.")

    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    report = run_full_reproduction_pipeline(df, n_boot=args.n_boot, seed=20261216)
    out_file = args.out / "reproduction_summary.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved complete principal and R1 reproduction summary to", out_file)


if __name__ == "__main__":
    main()
