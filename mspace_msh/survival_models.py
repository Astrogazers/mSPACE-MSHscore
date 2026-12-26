"""Locked mSPACE survival models and nomogram point calculation (Supplementary Table 8)."""

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Optional

_DATA_PATH = Path(__file__).resolve().parent / "data" / "model_parameters_locked.json"
_PARAMETERS = json.loads(_DATA_PATH.read_text(encoding="utf-8"))

_LEGACY_ALIASES = {
    "SPACE": "mSPACE",
    "SPACE-T2": "mSPACE-T2FS",
    "mSPACE-T2": "mSPACE-T2FS",
    "SPACE-Auto": "mSPACE-Auto",
}

TRAINING_PREDICTOR_MEANS = deepcopy(_PARAMETERS["training_predictor_means"])
REPRESENTATIVE_PATIENTS_FIG6 = deepcopy(_PARAMETERS["representative_patients"])
LOCKED_MODEL_SPECS = {
    key: {
        **deepcopy(spec),
        "name": spec["description"],
        "beta": deepcopy(spec["coefficients"]),
        "S0": {int(t): value for t, value in spec["baseline_survival_S0"].items()},
    }
    for key, spec in _PARAMETERS["models"].items()
}


def load_locked_parameters() -> dict:
    """Return a copy of the locked mSPACE model parameters."""
    return deepcopy(_PARAMETERS)


def compute_nomogram_points(
    t_category: str,
    nodal_status: str,
    diameter_cm: float,
    histology: str,
    hemoglobin_g_dl: float,
    mshscore: float,
) -> Optional[dict]:
    """Calculate nomogram points for the primary mSPACE model (Supplementary Fig. 5)."""
    scale = _PARAMETERS["nomogram_display"]
    raw = {
        "t_category_points": scale["t_category_points"][t_category],
        "nodal_points": scale["nodal_points"][nodal_status],
        "diameter_points": (float(diameter_cm) - scale["diameter_origin_cm"]) * scale["diameter_points_per_cm"],
        "histology_points": scale["histology_points"][histology],
        "hemoglobin_points": (scale["hemoglobin_origin_g_dl"] - float(hemoglobin_g_dl)) * scale["hemoglobin_points_per_g_dl"],
    }
    lo, hi = scale["msh_axis"]
    msh_pts = round((float(mshscore) - lo) / (hi - lo) * scale["msh_max_points"], 1)
    clin_pts = round(sum(raw.values()), 1)
    return {
        **{k: round(v, 1) for k, v in raw.items()},
        "msh_points": msh_pts,
        "clinical_points": clin_pts,
        "total_points": round(msh_pts + clin_pts, 1),
    }


def predict_individual_survival(
    t_category: str,
    nodal_status: str,
    diameter_cm: float,
    histology: str,
    hemoglobin_g_dl: float,
    mshscore: Optional[float] = None,
    model_key: str = "mSPACE",
) -> dict:
    """Compute linear predictor, 1/2/3/5-year PFS, and 3-year prognostic risk stratum."""
    resolved_key = _LEGACY_ALIASES.get(model_key, model_key)
    if resolved_key not in _PARAMETERS["models"]:
        raise ValueError(f"Unknown model_key: {model_key}")
    spec = _PARAMETERS["models"][resolved_key]
    b = spec["coefficients"]

    z_msh = 0.0 if resolved_key == "Clinical" else (float(mshscore) - spec["msh_mean"]) / spec["msh_sd"]
    eta = (
        spec["centering_constant"]
        + b["T3"] * (1.0 if t_category == "T3" else 0.0)
        + b["T4"] * (1.0 if t_category == "T4" else 0.0)
        + b["Pelvic"] * (1.0 if nodal_status == "Pelvic" else 0.0)
        + b["ParaAortic"] * (1.0 if nodal_status == "Para-aortic" else 0.0)
        + b["Diameter"] * float(diameter_cm)
        + b["Nonsquamous"] * (1.0 if histology == "Nonsquamous" else 0.0)
        + b["Hemoglobin"] * float(hemoglobin_g_dl)
        + b["MSH_per_SD"] * z_msh
    )

    pfs = {int(m): float(s0) ** math.exp(eta) for m, s0 in spec["baseline_survival_S0"].items()}
    risk_3yr = 1.0 - pfs[36]
    thresholds = _PARAMETERS["risk_thresholds_3yr"]
    group = "Low" if risk_3yr < thresholds["low_upper"] else ("Intermediate" if risk_3yr < thresholds["high_lower"] else "High")

    nomogram = (
        compute_nomogram_points(t_category, nodal_status, diameter_cm, histology, hemoglobin_g_dl, mshscore)
        if resolved_key == "mSPACE" and mshscore is not None
        else None
    )
    return {
        "model": resolved_key,
        "eta": eta,
        "eta_rounded_3dp": round(eta, 3),
        "pfs_probabilities": pfs,
        "pfs_percentages_integer": {m: round(100.0 * p) for m, p in pfs.items()},
        "risk_3yr": risk_3yr,
        "risk_3yr_percentage_1dp": round(100.0 * risk_3yr, 1),
        "risk_group_3yr": group,
        "nomogram_points": nomogram,
    }
