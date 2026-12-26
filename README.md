# mSPACE-MSHscore

Open-source Python package, end-to-end MRI preprocessing and 3D nnU-Net inference interface, statistical reproduction scripts, and standalone dynamic nomogram for quantifying 3D multiparametric MRI spatial autocorrelation (`MSHscore`) and evaluating baseline progression-free survival risk (**mSPACE**: *Moran Spatial Prognostic Autocorrelation and Clinical Evaluation*) in locally advanced cervical cancer.

> **Clinical Scope & Research Disclaimer**: `mSPACE`, `mSPACE-T2FS`, and `mSPACE-Auto` estimate baseline progression-free survival prognosis under standard concurrent chemoradiotherapy to support **prognostic risk stratification** and **prospective clinical trial enrichment**. They do not establish differential treatment benefit for direct treatment escalation or de-escalation, and local calibration verification (with baseline survival updating if needed) is recommended before any prospective clinical evaluation or implementation.

---

## 1. Repository Architecture

- `mspace_msh/preprocessing.py` — End-to-end multiparametric MRI preprocessing: N4ITK bias-field correction (`shrink_factor=4`, B-spline `[1, 1, 1]`, `[50, 50, 30, 20]` iterations), resolution-preserving in-plane B-spline resampling (`1.0 × 1.0 mm` for `T2FS`/`CE-T1FS`, native `1.4–2.0 mm` grid for `DWI`/`ADC` without through-plane upsampling), 6-DOF Mattes mutual-information rigid registration to `T2FS`, and nearest-neighbor viable-tumor mask propagation.
- `mspace_msh/segmentation_nnunet.py` & `configs/nnunet_3d_fullres_config.json` — Automated 3D full-resolution `nnU-Net` viable-tumor segmentation configuration (`5-fold ensemble`, `1,000 epochs`, 3 co-registered channels, explicit exclusion of macroscopic nonenhancing fluid-necrotic cavities) and CLI inference/QC wrapper (`>= 5.0 cm^3`).
- `mspace_msh/mshscore.py` — Predefined analytical 3D physical-neighborhood Moran's I and `MSHscore` computation (without outcome-fitted feature weights), supporting configurable physical radii (`3–12 mm`), spatial weighting kernels (`1/d`, `1/d^2`, Gaussian, binary uniform), `ADC Moran's I` substitution, viable-vs-necrotic cavity mask sensitivity checks, and automated mask-derived maximum axial Feret diameter.
- `mspace_msh/survival_models.py` & `mspace_msh/data/model_parameters_locked.json` — Fixed Cox proportional hazards coefficients, centering constants, training standardization parameters, and baseline survival estimates $S_0(t)$ at 12, 24, 36, and 60 months for `mSPACE`, `mSPACE-T2FS`, `mSPACE-Auto`, and the 5-variable `Clinical` reference model.
- `mspace_msh/heatmap_vis.py` — Multi-slice verification plots showing co-registered MRI, binary viable-tumor masks (with internal necrotic exclusions), and voxelwise imaging-derived spatial feature maps ($h_i = 1 - z_i L_i$).
- `scripts/reproduce_principal_and_r1_analyses.py` — Reproducible survival analysis pipeline covering 60-month truncated Harrell's C-index with paired bootstrap 95% CIs, two-sided normal-theory Wald *P*-values and Holm–Bonferroni multiplicity adjustment, 3-year time-dependent ROC/AUC, IPCW censoring-adjusted decision curve analysis (with subgroup-KM diagnostic cross-check), calibration slope, `O:E` ratio with 95% CIs, aggregate cumulative-hazard calibration offset (`γ_0`), `15%` and `30%` risk-threshold reclassification tables, binary and granular 8-stage 2018 FIGO comparisons, radiotherapy/era sensitivity models, and separate exploratory baseline-hazard recalibration.
- `configs/marsilla_t2_benchmark_config.json` — Complete PyRadiomics extraction configuration, 3D wavelet subbands, intensity discretization (`binWidth=5.0` after `scale=100` z-score normalization), and locked training-cohort feature means, SDs, and Cox regression coefficients for the 4-feature T2-weighted radiomic signature comparator.
- `mSPACE_Dynamic_Nomogram.html` — Standalone offline web risk calculator (supporting `mSPACE`, `mSPACE-T2FS`, and `mSPACE-Auto`; requires complete clinical inputs at point of care without silent imputation) reproducing individual predictions and the three representative stage IIB patients in Fig. 6.

---

## 2. Software Environment & Installation

Compatible with **Python 3.9–3.13** (primary analyses verified under **Python 3.11.9** with exact pinned versions in `requirements-lock.txt` and deterministic random seed `20261216`; synthetic end-to-end verification in `tests/` enforces `<= 1e-6` numerical tolerance):
- `numpy>=1.21`, `scipy>=1.7`, `nibabel>=4.0`, `matplotlib>=3.5`
- `SimpleITK>=2.2`, `pydicom>=2.3` (preprocessing & DICOM assembly)
- `pandas>=1.4`, `lifelines>=0.27` (survival & calibration reproduction)
- `nnunetv2>=2.4` (automated 3D segmentation inference)
- `pyradiomics>=3.0.1` (conventional GLCM comparator extraction: 64 fixed bins, 1-voxel offset averaged across 13 3D directions)

```bash
# Core preprocessing, 3D Moran's I / MSHscore, and survival reproduction (wheel-installable on Python 3.9-3.13):
pip install -r requirements-lock.txt
pip install -e ".[preprocessing,survival]"

# Optional components:
# - Automated 3D nnU-Net segmentation inference: pip install "nnunetv2>=2.4"
# - Conventional GLCM / Marsilla comparator extraction (Python 3.11+ via conda-forge): conda install -c conda-forge pyradiomics
```

---

## 3. Quick Start

### Step A: Preprocess raw multiparametric NIfTI volumes (manual mask or automated `nnU-Net` mode)
```python
from mspace_msh import (
    preprocess_multiparametric_case,
    build_nnunet_predict_command,
    propagate_predicted_mask_to_native_dwi,
)

paths = preprocess_multiparametric_case(
    t2fs_path="raw_T2FS.nii.gz",
    dwi_highb_path="raw_DWI_highb.nii.gz",
    cet1fs_path="raw_CET1FS.nii.gz",
    mask_t2fs_path="viable_tumor_mask.nii.gz",  # Pass None when using automated 3D nnU-Net inference
    dwi_b0_path="raw_DWI_b0.nii.gz",
    output_dir="preprocessed_case/",
)

# Optional automated mSPACE-Auto segmentation path (uses isolated paths["nnunet_input_dir"] containing only *_0000..0002.nii.gz):
# cmd = build_nnunet_predict_command(paths["nnunet_input_dir"], "nnunet_pred/")
# After running cmd, propagate the predicted T2FS-grid mask back to native DWI grid via paths["tx_dwi_to_t2"]:
# mask_dwi_auto = propagate_predicted_mask_to_native_dwi(
#     "nnunet_pred/case.nii.gz", paths["DWI_native_calc"], paths["tx_dwi_to_t2"], "nnunet_pred/case_mask_DWI_native.nii.gz"
# )
```

### Step B: Compute 3D Moran's I, MSHscore, and individual mSPACE survival prediction
```python
from mspace_msh import (
    load_image_and_mask,
    compute_mshscore_multisequence,
    compute_mask_max_axial_diameter_cm,
    predict_individual_survival,
)

t2_v, t2_m, t2_s = load_image_and_mask(paths["T2FS_calc"], paths["mask_T2FS_CET1FS"])
dw_v, dw_m, dw_s = load_image_and_mask(paths["DWI_native_calc"], paths["mask_DWI_native"])
ce_v, ce_m, ce_s = load_image_and_mask(paths["CET1FS_calc"], paths["mask_T2FS_CET1FS"])

msh = compute_mshscore_multisequence(t2_v, t2_m, t2_s, dw_v, dw_m, dw_s, ce_v, ce_m, ce_s, radius_mm=6.0)
clinical_axial_diameter_cm = 5.4  # Radiologist-verified clinical 2D caliper diameter (validated mSPACE input)

pred = predict_individual_survival(
    t_category="T1b3-T2b",
    nodal_status="Negative",
    diameter_cm=clinical_axial_diameter_cm,
    histology="Squamous",
    hemoglobin_g_dl=12.2,
    mshscore=msh["MSHscore"],
    model_key="mSPACE",
)
print(pred["risk_3yr_percentage_1dp"], pred["risk_group_3yr"])

# Auxiliary segmentation geometry / quality-control utility (not a drop-in replacement for clinical caliper diameter):
auto_feret_qc_cm = compute_mask_max_axial_diameter_cm(t2_m, t2_s)
```

### Step C: Run unit verification suite and statistical reproduction self-test
```bash
python -m unittest discover -s tests -v
python scripts/reproduce_principal_and_r1_analyses.py --self-test
```

---

## 4. Reproducibility Scope & Weight Availability

- **Scoring & Fixed Risk Equations**: Fully self-contained in `mspace_msh` and `mSPACE_Dynamic_Nomogram.html`, including all regression weights, centering constants, standardization parameters, and baseline survival functions $S_0(12, 24, 36, 60)$.
- **Preprocessing & Statistical Pipeline**: Full preprocessing (`mspace_msh/preprocessing.py`), nnU-Net architecture/training specification (`configs/nnunet_3d_fullres_config.json`), and principal/sensitivity survival analysis scripts (`scripts/reproduce_principal_and_r1_analyses.py`) are included directly in this repository.
- **Trained 3D nnU-Net Model Checkpoints & Patient Data**: Institutional patient-trained 5-fold 3D nnU-Net checkpoint weights and patient-level clinical/MRI datasets are governed by hospital privacy regulations and are available to qualified academic researchers upon reasonable request and institutional data-use approval (while the complete 3D nnU-Net architecture configuration, preprocessing wrapper, and fixed `mSPACE-Auto` Cox survival parameters are openly provided in this repository).
