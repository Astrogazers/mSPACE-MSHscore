# mSPACE-MSHscore

Open-source Python package, end-to-end MRI preprocessing and 3D nnU-Net inference interface, statistical reproduction scripts, and standalone dynamic nomogram for quantifying 3D multiparametric MRI spatial autocorrelation (`MSHscore`) and evaluating baseline progression-free survival risk (**mSPACE**: *Moran Spatial Prognostic Autocorrelation and Clinical Evaluation*) in locally advanced cervical cancer.

> **Clinical Scope & Research Disclaimer**: `mSPACE`, `mSPACE-T2FS`, and `mSPACE-Auto` estimate baseline progression-free survival prognosis under standard concurrent chemoradiotherapy to support **prognostic risk stratification** and **prospective clinical trial enrichment**. They do not establish differential treatment benefit for direct treatment escalation or de-escalation, and local calibration verification (with baseline survival updating if needed) is recommended before any prospective clinical evaluation or implementation.

---

## 1. Repository Architecture

- `mspace_msh/preprocessing.py` — End-to-end multiparametric MRI preprocessing: N4ITK bias-field correction (`shrink_factor=4`, B-spline `[1, 1, 1]`, `[50, 50, 30, 20]` iterations on `T2FS`, `DWI`, and `CE-T1FS`, while retaining quantitative scanner `ADC` maps on their native scale), resolution-preserving in-plane B-spline resampling (`1.0 × 1.0 mm` for `T2FS`/`CE-T1FS`, native `1.4–2.0 mm` grid for `DWI`/`ADC` without through-plane upsampling), 6-DOF Mattes mutual-information rigid registration to `T2FS`, clean 3-channel `nnunet_input/` isolation, and nearest-neighbor viable-tumor mask propagation.
- `mspace_msh/segmentation_nnunet.py` & `configs/nnunet_3d_fullres_config.json` — Automated 3D full-resolution `nnU-Net` viable-tumor segmentation configuration (`5-fold ensemble`, `1,000 epochs`, 3 co-registered channels, explicit exclusion of macroscopic nonenhancing fluid-necrotic cavities; trained under `nnunetv2 2.4.2`, inference wrapper verified across `nnunetv2 2.4.2–2.5.1`), CLI command builder (`build_nnunetv2_predict_command`), inverse mask propagation to the native DWI grid (`propagate_predicted_mask_to_native_dwi`), and minimum-volume quality control (`>= 5.0 cm^3`).
- `mspace_msh/mshscore.py` — Predefined analytical 3D physical-neighborhood Moran's I and `MSHscore` computation (without outcome-fitted feature weights), supporting configurable physical radii (`3–12 mm`), spatial weighting kernels (`1/d`, `1/d^2`, Gaussian, binary uniform), `ADC Moran's I` substitution, three-sequence viable-vs-necrotic cavity mask checks (`>= 0.25 cm^3`), and automated mask-derived maximum axial Feret diameter.
- `mspace_msh/survival_models.py` & `mspace_msh/data/model_parameters_locked.json` — Fixed Cox proportional hazards coefficients, centering constants, training standardization parameters, strict input domain validation, and baseline survival estimates $S_0(t)$ at 12, 24, 36, and 60 months for `mSPACE`, `mSPACE-T2FS`, `mSPACE-Auto`, and the 5-variable `Clinical` reference model.
- `mspace_msh/heatmap_vis.py` — Multi-slice verification plots showing co-registered MRI, binary viable-tumor masks (with internal necrotic exclusions), and voxelwise imaging-derived spatial feature maps ($h_i = 1 - z_i L_i$).
- `scripts/reproduce_principal_and_r1_analyses.py` — Reproducible survival analysis pipeline covering 60-month truncated Harrell's C-index (`lifelines` concordance rule) with 500-resample paired bootstrap 95% CIs, full-precision two-sided normal-theory Wald *P*-values and Holm–Bonferroni multiplicity adjustment, optional locked training-equation hemoglobin imputation (`--impute-missing-hb`), 3-year IPCW time-dependent ROC/AUC, IPCW censoring-adjusted decision curve analysis (including `mSPACE`, `Clinical`, and `Binary FIGO`), calibration slope, `O:E` ratio with 95% CIs, cumulative-hazard calibration offset (`γ_0`), `15%` and `30%` risk-threshold reclassification tables, binary and granular 8-stage 2018 FIGO comparisons across internal, external, and pooled test cohorts, radiotherapy/era sensitivity models, and separate exploratory baseline-hazard recalibration.
- `configs/marsilla_pyradiomics_params.yaml` & `configs/marsilla_t2_benchmark_config.json` — Schema-valid PyRadiomics v3.1 extractor parameter file (`Original` + 3D `coif1` wavelets, `scale=100` z-score normalization, `binWidth=5.0`) together with locked training-cohort feature means, SDs, and Cox regression coefficients for the 4-feature axial T2FS wavelet radiomic comparator (following the T2-weighted PyRadiomics wavelet workflow of Marsilla et al.).
- `mSPACE_Dynamic_Nomogram.html` — Standalone offline web risk calculator (supporting `mSPACE`, `mSPACE-T2FS`, and `mSPACE-Auto`; enforces complete valid clinical and `MSHscore` inputs at point of care without silent imputation) reproducing individual predictions and the three representative stage IIB patients in Fig. 6.

---

## 2. Software Environment & Installation

Compatible with **Python 3.9–3.12** (primary analyses verified under **Python 3.11.9** with exact pinned versions in `requirements-lock.txt` and deterministic random seed `20261216`; synthetic end-to-end verification in `tests/` enforces `<= 1e-6` numerical tolerance):
- `numpy>=1.21,<2.0`, `scipy>=1.7`, `nibabel>=4.0`, `matplotlib>=3.5`
- `SimpleITK>=2.2`, `pydicom>=2.3` (preprocessing & DICOM assembly)
- `pandas>=1.4`, `lifelines>=0.27` (survival & calibration reproduction)
- `nnunetv2>=2.4.2,<2.6` (optional: automated 3D segmentation inference; trained under `2.4.2`, CLI wrapper verified under `2.4.2` and `2.5.1`)
- `pyradiomics` (optional: conventional GLCM & `configs/marsilla_pyradiomics_params.yaml` comparator extraction; install via `conda install -c conda-forge pyradiomics` on Python 3.9–3.11 or `pip install pyradiomics==3.1.0` in an isolated Python 3.9–3.10 environment)

```bash
# Core preprocessing, 3D Moran's I / MSHscore, and survival reproduction (wheel-installable on Python 3.9-3.12):
pip install -r requirements-lock.txt
pip install -e ".[preprocessing,survival]"
```

---

## 3. Quick Start

### Step A: Preprocess raw multiparametric NIfTI volumes and compute manual `mSPACE` prediction
```python
from mspace_msh import (
    preprocess_multiparametric_case,
    load_image_and_mask,
    compute_mshscore_multisequence,
    compute_mask_max_axial_diameter_cm,
    predict_individual_survival,
)

paths = preprocess_multiparametric_case(
    t2fs_path="raw_T2FS.nii.gz",
    dwi_highb_path="raw_DWI_highb.nii.gz",
    cet1fs_path="raw_CET1FS.nii.gz",
    output_dir="preprocessed_case/",
    mask_t2fs_path="viable_tumor_mask.nii.gz",
    dwi_b0_path="raw_DWI_b0.nii.gz",
    case_id="case",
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

### Step B: End-to-end automated `mSPACE-Auto` segmentation handoff (with synthetic-mask offline demo fallback when checkpoint weights are absent)
```python
from pathlib import Path
from mspace_msh import (
    preprocess_multiparametric_case,
    build_nnunetv2_predict_command,
    verify_automated_mask_qc,
    propagate_predicted_mask_to_native_dwi,
    load_image_and_mask,
    compute_mshscore_multisequence,
    predict_individual_survival,
)

paths_auto = preprocess_multiparametric_case(
    t2fs_path="raw_T2FS.nii.gz",
    dwi_highb_path="raw_DWI_highb.nii.gz",
    cet1fs_path="raw_CET1FS.nii.gz",
    output_dir="preprocessed_auto/",
    mask_t2fs_path=None,
    dwi_b0_path="raw_DWI_b0.nii.gz",
    case_id="case",
)

# 1. Build (or execute via run_nnunet_viable_tumor_inference) 5-fold 3D nnU-Net CLI command on isolated 3-channel folder:
pred_dir = Path("nnunet_pred/")
pred_dir.mkdir(parents=True, exist_ok=True)
nnunet_cmd = build_nnunetv2_predict_command(paths_auto["nnunet_input_dir"], pred_dir)
pred_mask_t2 = pred_dir / "case.nii.gz"  # Output written by nnUNetv2_predict
if not pred_mask_t2.exists():  # Synthetic ellipsoid demo mask on T2FS grid when private nnU-Net weights are absent (no manual mask required)
    import numpy as np, SimpleITK as sitk
    ref_im = sitk.ReadImage(str(paths_auto["T2FS_calc"]))
    sx, sy, sz = ref_im.GetSpacing()
    nx, ny, nz = ref_im.GetSize()
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    ell = ((((zz - nz / 2.0) * sz) / 14.0) ** 2 + (((yy - ny / 2.0) * sy) / 14.0) ** 2 + (((xx - nx / 2.0) * sx) / 14.0) ** 2 <= 1.0).astype(np.uint8)
    m_im = sitk.GetImageFromArray(ell)
    m_im.CopyInformation(ref_im)
    sitk.WriteImage(m_im, str(pred_mask_t2))

# 2. Verify >= 5.0 cm^3 viable-volume QC on T2FS grid and propagate mask back to native DWI grid:
qc = verify_automated_mask_qc(paths_auto["T2FS_calc"], pred_mask_t2, min_volume_cm3=5.0)
pred_mask_dwi = propagate_predicted_mask_to_native_dwi(
    predicted_mask_t2_path=pred_mask_t2,
    native_dwi_path=paths_auto["DWI_native_calc"],
    tx_dwi_to_t2_path=paths_auto["transform_DWI_to_T2FS"],
)

# 3. Extract 3D MSHscore on automated masks and evaluate fixed mSPACE-Auto model:
t2_v, t2_m, t2_s = load_image_and_mask(paths_auto["T2FS_calc"], pred_mask_t2)
dw_v, dw_m, dw_s = load_image_and_mask(paths_auto["DWI_native_calc"], pred_mask_dwi)
ce_v, ce_m, ce_s = load_image_and_mask(paths_auto["CET1FS_calc"], pred_mask_t2)
msh_auto = compute_mshscore_multisequence(t2_v, t2_m, t2_s, dw_v, dw_m, dw_s, ce_v, ce_m, ce_s, radius_mm=6.0)

pred_auto = predict_individual_survival(
    t_category="T1b3-T2b",
    nodal_status="Negative",
    diameter_cm=5.4,
    histology="Squamous",
    hemoglobin_g_dl=12.2,
    mshscore=msh_auto["MSHscore"],
    model_key="mSPACE-Auto",
)
print(pred_auto["risk_3yr_percentage_1dp"], pred_auto["risk_group_3yr"])
```

### Step C: Run unit verification suite and statistical reproduction self-test
```bash
python -m unittest discover -s tests -v
python scripts/reproduce_principal_and_r1_analyses.py --self-test
```

---

## 4. Reproducibility Scope & Weight Availability

- **Scoring & Fixed Risk Equations**: Fully self-contained in `mspace_msh` and `mSPACE_Dynamic_Nomogram.html`, including all regression weights, centering constants, standardization parameters, and baseline survival functions $S_0(12, 24, 36, 60)$.
- **Preprocessing & Statistical Pipeline**: Full preprocessing (`mspace_msh/preprocessing.py`), nnU-Net architecture/training specification (`configs/nnunet_3d_fullres_config.json`), PyRadiomics comparator parameter file (`configs/marsilla_pyradiomics_params.yaml`), and principal/sensitivity survival analysis scripts (`scripts/reproduce_principal_and_r1_analyses.py`) are included directly in this repository.
- **Trained 3D nnU-Net Model Checkpoints & Patient Data**: Institutional patient-trained 5-fold 3D nnU-Net checkpoint weights and patient-level clinical/MRI datasets are governed by hospital privacy regulations and are available to qualified academic researchers upon reasonable request and institutional data-use approval (while the complete 3D nnU-Net architecture configuration, preprocessing wrapper, and fixed `mSPACE-Auto` Cox survival parameters are openly provided in this repository).
