"""3D nnU-Net automated viable-tumor segmentation wrapper and mask handoff utilities (mSPACE-Auto).

Provides reproducible CLI invocation, strict 3-channel input folder validation/isolation (preventing
nnU-Net v2 case-enumeration collisions with native-grid DWI/ADC or mask NIfTI files), nearest-neighbor
propagation of predicted T2FS-grid masks back onto the native DWI/ADC grid via the saved rigid
registration transform, and post-segmentation minimum viable-volume quality control (>=5.0 cm^3).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np

from .io import load_image_and_mask
from .preprocessing import propagate_mask_to_target_grid

_CHANNEL_RE = re.compile(r"^(.+)_(0000|0001|0002)\.nii\.gz$")


DEFAULT_NNUNET_CONFIG = {
    "architecture": "3d_fullres",
    "trainer": "nnUNetTrainer",
    "plans": "nnUNetPlans",
    "folds": [0, 1, 2, 3, 4],
    "epochs": 1000,
    "input_channels": {
        "0": "T2FS_N4_1x1mm_inplane",
        "1": "DWI_highb_registered_to_T2FS",
        "2": "CE_T1FS_registered_to_T2FS",
    },
    "labels": {
        "background": 0,
        "viable_cervical_tumor_excluding_macroscopic_fluid_necrosis": 1,
    },
    "intensity_normalization": "zscore_per_channel",
    "foreground_oversampling": 0.33,
    "min_viable_volume_cm3": 5.0,
}


def get_nnunet_specification() -> Dict[str, object]:
    """Return the locked 3D nnU-Net configuration dictionary used for mSPACE-Auto."""
    return json.loads(json.dumps(DEFAULT_NNUNET_CONFIG))


def resolve_clean_nnunet_input_folder(input_folder: str | Path) -> Path:
    """Resolve or stage a clean 3-channel nnU-Net v2 input directory free of non-channel NIfTI files.

    If ``input_folder / "nnunet_input"`` exists (as produced by ``preprocess_multiparametric_case``),
    uses that directory directly. If ``input_folder`` mixes ``*_0000..0002.nii.gz`` with auxiliary
    NIfTI volumes (e.g., native DWI/ADC or masks), stages strictly the valid 3-channel triplets into
    ``input_folder / "nnunet_input"`` so ``nnUNetv2_predict`` never encounters partial/non-channel cases.
    """
    in_dir = Path(input_folder)
    if (in_dir / "nnunet_input").is_dir():
        in_dir = in_dir / "nnunet_input"
    if not in_dir.is_dir():
        raise FileNotFoundError(f"nnU-Net input folder does not exist: {in_dir}")

    all_nifti = sorted(p for p in in_dir.iterdir() if p.is_file() and p.name.endswith(".nii.gz"))
    by_case: Dict[str, Dict[str, Path]] = {}
    extra_nifti: List[Path] = []
    for p in all_nifti:
        m = _CHANNEL_RE.match(p.name)
        if m:
            by_case.setdefault(m.group(1), {})[m.group(2)] = p
        else:
            extra_nifti.append(p)

    if not by_case:
        raise ValueError(
            f"No 3-channel nnU-Net input triplets (<case>_0000..0002.nii.gz) found in {in_dir}."
        )
    incomplete = {cid: sorted(ch.keys()) for cid, ch in by_case.items() if set(ch.keys()) != {"0000", "0001", "0002"}}
    if incomplete:
        raise ValueError(f"Incomplete 3-channel nnU-Net inputs detected: {incomplete}")

    if extra_nifti:
        clean_dir = in_dir / "nnunet_input"
        clean_dir.mkdir(parents=True, exist_ok=True)
        for existing in clean_dir.glob("*.nii.gz"):
            existing.unlink()
        for ch_map in by_case.values():
            for p in ch_map.values():
                shutil.copy2(p, clean_dir / p.name)
        return clean_dir

    return in_dir


def propagate_predicted_mask_to_native_dwi(
    predicted_mask_t2_path: str | Path,
    native_dwi_path: str | Path,
    tx_dwi_to_t2_path: str | Path,
    output_mask_dwi_path: Optional[str | Path] = None,
) -> Path:
    """Propagate an automated 3D nnU-Net mask (on the 1.0 x 1.0 mm T2FS grid) onto the native DWI/ADC grid.

    Inverts the serialized 6-DOF rigid transform ``tx_dwi_to_t2.tfm`` saved during preprocessing and
    resamples the binary predicted mask onto ``native_dwi_path`` via nearest-neighbor interpolation
    so ``I_DWI`` (and ``I_ADC``) are extracted on the uninterpolated native diffusion grid.
    """
    import SimpleITK as sitk

    pred_msk = sitk.ReadImage(str(predicted_mask_t2_path))
    dwi_nat = sitk.ReadImage(str(native_dwi_path))
    tx_dwi_to_t2 = sitk.ReadTransform(str(tx_dwi_to_t2_path))
    tx_t2_to_dwi = tx_dwi_to_t2.GetInverse()

    msk_dwi = propagate_mask_to_target_grid(pred_msk, dwi_nat, tx_t2_to_dwi)
    if output_mask_dwi_path is None:
        p = Path(predicted_mask_t2_path)
        stem = p.name[:-7] if p.name.endswith(".nii.gz") else p.stem
        out_p = p.parent / f"{stem}_on_DWI_native.nii.gz"
    else:
        out_p = Path(output_mask_dwi_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(msk_dwi, str(out_p))
    return out_p


def build_nnunetv2_predict_command(
    input_folder: str | Path,
    output_folder: str | Path,
    dataset_id_or_name: str = "Dataset705_CervixViableTumor3Ch",
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    device: str = "cuda",
    nnunet_predict_executable: str = "nnUNetv2_predict",
) -> List[str]:
    """Construct the exact 5-fold 3D full-resolution nnUNetv2_predict CLI command on a clean 3-channel folder."""
    in_dir = resolve_clean_nnunet_input_folder(input_folder)
    out_dir = Path(output_folder)
    exe = shutil.which(nnunet_predict_executable) or nnunet_predict_executable
    return [
        str(exe),
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-d", str(dataset_id_or_name),
        "-c", "3d_fullres",
        "-f", *[str(f) for f in folds],
        "-device", str(device),
    ]


# Backward-compatible alias
build_nnunet_predict_command = build_nnunetv2_predict_command


def run_nnunet_viable_tumor_inference(
    input_folder: str | Path,
    output_folder: str | Path,
    dataset_id_or_name: str = "Dataset705_CervixViableTumor3Ch",
    nnunet_results_dir: Optional[str | Path] = None,
    folds: Sequence[int] = (0, 1, 2, 3, 4),
    device: str = "cuda",
    nnunet_predict_executable: str = "nnUNetv2_predict",
) -> Path:
    """Invoke 5-fold 3D full-resolution nnU-Net ensemble inference on co-registered 3-channel MRI.

    Accepts either ``paths["nnunet_input_dir"]`` or the parent ``output_dir`` returned by
    ``preprocess_multiparametric_case()`` and validates clean 3-channel ``_0000/_0001/_0002`` enumeration.
    """
    exe = shutil.which(nnunet_predict_executable)
    if exe is None:
        raise FileNotFoundError(
            f"'{nnunet_predict_executable}' was not found on PATH. Install nnunetv2>=2.4.2,<2.6 "
            "and set nnUNet_results to the directory containing trained mSPACE-Auto weights."
        )
    cmd = build_nnunetv2_predict_command(
        input_folder=input_folder,
        output_folder=output_folder,
        dataset_id_or_name=dataset_id_or_name,
        folds=folds,
        device=device,
        nnunet_predict_executable=exe,
    )
    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = None
    if nnunet_results_dir is not None:
        import os
        env = os.environ.copy()
        env["nnUNet_results"] = str(nnunet_results_dir)

    subprocess.run(cmd, check=True, env=env)
    return out_dir


def verify_automated_mask_qc(
    reference_t2fs_path: str | Path,
    predicted_mask_path: str | Path,
    min_volume_cm3: float = 5.0,
) -> Dict[str, object]:
    """Verify automated 3D mask geometry and >=5.0 cm^3 viable-volume requirement."""
    _, mask_zyx, spacing_zyx = load_image_and_mask(reference_t2fs_path, predicted_mask_path)
    n_vox = int(np.count_nonzero(mask_zyx))
    vol_cm3 = n_vox * float(np.prod(spacing_zyx)) / 1000.0
    passed = vol_cm3 + 1e-12 >= float(min_volume_cm3)
    return {
        "num_voxels": n_vox,
        "viable_volume_cm3": round(vol_cm3, 2),
        "min_volume_cm3": float(min_volume_cm3),
        "qc_passed": bool(passed),
    }
