"""End-to-end MRI preprocessing, N4 bias-field correction, resampling, and rigid registration.

Implements the multiparametric pelvic MRI preprocessing specification described in the
Methods section for mSPACE and MSHscore extraction:
1. N4ITK bias-field correction (shrink factor = 4; B-spline grid = [1, 1, 1];
   convergence threshold = 0.001 over [50, 50, 30, 20] iterations).
2. Resolution-preserving resampling:
   - T2FS and CE-T1FS resampled in-plane to 1.0 x 1.0 mm by B-spline interpolation while
     preserving native slice thickness (3.0-4.0 mm);
   - DWI and ADC maps retained at native acquisition grid (1.4-2.0 mm in-plane, 3.0-4.0 mm
     slice thickness) without upsampling, preventing interpolation-induced spatial autocorrelation.
3. Rigid 6-DOF co-registration (Euler3DTransform; Mattes mutual information with 32 histogram
   bins; regular-step gradient descent) of CE-T1FS and DWI (estimated on b = 0 s/mm^2 volume
   when provided and applied to high-b DWI and ADC) to the T2FS anatomical reference.
4. Dedicated clean 3-channel ``nnunet_input/`` staging directory containing strictly
   ``<case_id>_0000.nii.gz``, ``<case_id>_0001.nii.gz``, and ``<case_id>_0002.nii.gz``, plus
   serialized rigid transform ``tx_dwi_to_t2.tfm`` for nearest-neighbor propagation of manual
   or automated viable-tumor masks back onto the native DWI/ADC grid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple


def run_n4_bias_correction(
    input_image_sitk,
    shrink_factor: int = 4,
    bspline_grid: Sequence[int] = (1, 1, 1),
    iterations: Sequence[int] = (50, 50, 30, 20),
    convergence_threshold: float = 0.001,
):
    """Apply SimpleITK N4 bias-field correction with protocol parameters."""
    import SimpleITK as sitk

    img_f32 = sitk.Cast(input_image_sitk, sitk.sitkFloat32)
    otsu_mask = sitk.OtsuThreshold(img_f32, 0, 1, 200)

    if shrink_factor > 1:
        shrink_vec = [int(shrink_factor) if sz >= 4 * int(shrink_factor) else 1 for sz in img_f32.GetSize()]
        shrunk_img = sitk.Shrink(img_f32, shrink_vec)
        shrunk_msk = sitk.Shrink(otsu_mask, shrink_vec)
    else:
        shrunk_img, shrunk_msk = img_f32, otsu_mask

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([int(x) for x in iterations])
    corrector.SetConvergenceThreshold(float(convergence_threshold))
    if hasattr(corrector, "SetNumberOfControlPoints"):
        corrector.SetNumberOfControlPoints([int(x) + 3 for x in bspline_grid])
    shrunk_corr = corrector.Execute(shrunk_img, shrunk_msk)

    if hasattr(corrector, "GetLogBiasFieldAsImage"):
        log_bias_field = corrector.GetLogBiasFieldAsImage(img_f32)
        corrected = img_f32 / sitk.Exp(log_bias_field)
        corrected.CopyInformation(img_f32)
        return corrected
    if shrink_factor <= 1 or shrunk_img.GetSize() == img_f32.GetSize():
        shrunk_corr.CopyInformation(img_f32)
        return shrunk_corr
    full_corr = corrector.Execute(img_f32, otsu_mask)
    full_corr.CopyInformation(img_f32)
    return full_corr


def resample_inplane_preserve_slice(
    image_sitk,
    inplane_spacing_mm: Tuple[float, float] = (1.0, 1.0),
    is_mask: bool = False,
):
    """Resample axial in-plane spacing (x, y) while keeping native through-plane z spacing."""
    import SimpleITK as sitk

    orig_spacing = image_sitk.GetSpacing()
    orig_size = image_sitk.GetSize()
    target_spacing = (float(inplane_spacing_mm[0]), float(inplane_spacing_mm[1]), float(orig_spacing[2]))

    target_size = [
        max(1, int(round(orig_size[i] * orig_spacing[i] / target_spacing[i])))
        for i in range(3)
    ]
    interp = sitk.sitkNearestNeighbor if is_mask else sitk.sitkBSpline
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(target_size)
    resampler.SetOutputDirection(image_sitk.GetDirection())
    resampler.SetOutputOrigin(image_sitk.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    resampler.SetInterpolator(interp)
    return resampler.Execute(image_sitk)


def rigid_register_to_reference(
    fixed_sitk,
    moving_sitk,
    histogram_bins: int = 32,
    sampling_percentage: float = 0.20,
    seed: int = 42,
):
    """Estimate a 6-DOF 3D rigid transform aligning moving_sitk to fixed_sitk using Mattes MI."""
    import SimpleITK as sitk

    fixed_f = sitk.Cast(fixed_sitk, sitk.sitkFloat32)
    moving_f = sitk.Cast(moving_sitk, sitk.sitkFloat32)

    initial_tx = sitk.CenteredTransformInitializer(
        fixed_f,
        moving_f,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=int(histogram_bins))
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(float(sampling_percentage), int(seed))
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=1e-4,
        numberOfIterations=200,
        gradientMagnitudeTolerance=1e-6,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(initial_tx, inPlace=False)
    final_tx = reg.Execute(fixed_f, moving_f)
    return final_tx


def propagate_mask_to_target_grid(
    mask_t2_sitk,
    target_image_sitk,
    t2_to_target_transform=None,
):
    """Propagate 3D binary viable-tumor mask onto target sequence grid via nearest-neighbor."""
    import SimpleITK as sitk

    tx = t2_to_target_transform if t2_to_target_transform is not None else sitk.Transform()
    propagated = sitk.Resample(
        sitk.Cast(mask_t2_sitk > 0, sitk.sitkUInt8),
        target_image_sitk,
        tx,
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8,
    )
    return propagated


def preprocess_multiparametric_case(
    t2fs_path: str | Path,
    dwi_highb_path: str | Path,
    cet1fs_path: str | Path,
    output_dir: str | Path,
    mask_t2fs_path: Optional[str | Path] = None,
    dwi_b0_path: Optional[str | Path] = None,
    adc_path: Optional[str | Path] = None,
    case_id: str = "case",
) -> Dict[str, Path]:
    """Run complete N4 correction, resampling, rigid co-registration, and mask propagation.

    Writes the three co-registered 1.0 x 1.0 mm channels strictly inside ``output_dir / "nnunet_input"``
    so ``nnUNetv2_predict`` enumerates exclusively valid ``_0000/_0001/_0002.nii.gz`` triplets without
    mixing native-grid DWI/ADC volumes or binary masks.
    """
    import SimpleITK as sitk

    out_dir = Path(output_dir)
    nnunet_dir = out_dir / "nnunet_input"
    out_dir.mkdir(parents=True, exist_ok=True)
    nnunet_dir.mkdir(parents=True, exist_ok=True)

    t2_raw = sitk.ReadImage(str(t2fs_path))
    dwi_raw = sitk.ReadImage(str(dwi_highb_path))
    ce_raw = sitk.ReadImage(str(cet1fs_path))

    # 1. N4 bias-field correction
    t2_n4 = run_n4_bias_correction(t2_raw)
    dwi_n4 = run_n4_bias_correction(dwi_raw)
    ce_n4 = run_n4_bias_correction(ce_raw)

    # 2. Resample T2FS to 1.0 x 1.0 mm in-plane (preserving native slice thickness)
    t2_calc = resample_inplane_preserve_slice(t2_n4, (1.0, 1.0), is_mask=False)

    # 3. Rigidly register CE-T1FS to T2FS and resample onto 1.0 x 1.0 mm in-plane T2FS grid
    tx_ce_to_t2 = rigid_register_to_reference(t2_calc, ce_n4)
    ce_calc = sitk.Resample(ce_n4, t2_calc, tx_ce_to_t2, sitk.sitkBSpline, 0.0, sitk.sitkFloat32)

    # 4. Rigidly register DWI (via b=0 if provided) to T2FS; keep DWI on native spacing grid!
    if dwi_b0_path is not None and Path(dwi_b0_path).exists():
        b0_raw = run_n4_bias_correction(sitk.ReadImage(str(dwi_b0_path)))
        tx_dwi_to_t2 = rigid_register_to_reference(t2_calc, b0_raw)
    else:
        tx_dwi_to_t2 = rigid_register_to_reference(t2_calc, dwi_n4)

    # Create isolated 3-channel co-registered stack on T2FS grid for 3D nnU-Net automated segmentation
    dwi_on_t2_grid = sitk.Resample(dwi_n4, t2_calc, tx_dwi_to_t2, sitk.sitkLinear, 0.0, sitk.sitkFloat32)

    tx_path = out_dir / f"{case_id}_tx_dwi_to_t2.tfm"
    sitk.WriteTransform(tx_dwi_to_t2, str(tx_path))

    outputs: Dict[str, Path] = {
        "nnunet_input_dir": nnunet_dir,
        "T2FS_calc": nnunet_dir / f"{case_id}_0000.nii.gz",
        "DWI_on_T2_for_nnunet": nnunet_dir / f"{case_id}_0001.nii.gz",
        "CET1FS_calc": nnunet_dir / f"{case_id}_0002.nii.gz",
        "DWI_native_calc": out_dir / f"{case_id}_DWI_native_N4.nii.gz",
        "transform_DWI_to_T2FS": tx_path,
    }
    sitk.WriteImage(t2_calc, str(outputs["T2FS_calc"]))
    sitk.WriteImage(dwi_on_t2_grid, str(outputs["DWI_on_T2_for_nnunet"]))
    sitk.WriteImage(ce_calc, str(outputs["CET1FS_calc"]))
    sitk.WriteImage(dwi_n4, str(outputs["DWI_native_calc"]))

    if adc_path is not None and Path(adc_path).exists():
        adc_raw = sitk.Cast(sitk.ReadImage(str(adc_path)), sitk.sitkFloat32)
        outputs["ADC_native_calc"] = out_dir / f"{case_id}_ADC_native.nii.gz"
        sitk.WriteImage(adc_raw, str(outputs["ADC_native_calc"]))

    if mask_t2fs_path is not None and Path(mask_t2fs_path).exists():
        msk_raw = sitk.ReadImage(str(mask_t2fs_path))
        msk_t2_calc = propagate_mask_to_target_grid(msk_raw, t2_calc)
        tx_t2_to_dwi = tx_dwi_to_t2.GetInverse()
        msk_dwi_native = propagate_mask_to_target_grid(msk_t2_calc, dwi_n4, tx_t2_to_dwi)
        outputs["mask_T2FS_CET1FS"] = out_dir / f"{case_id}_mask_T2FS_1mm.nii.gz"
        outputs["mask_DWI_native"] = out_dir / f"{case_id}_mask_DWI_native.nii.gz"
        sitk.WriteImage(msk_t2_calc, str(outputs["mask_T2FS_CET1FS"]))
        sitk.WriteImage(msk_dwi_native, str(outputs["mask_DWI_native"]))

    return outputs
