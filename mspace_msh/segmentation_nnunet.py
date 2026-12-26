"""3D nnU-Net automated viable-tumor segmentation wrapper and configuration validator (mSPACE-Auto).

Provides reproducible CLI invocation, input channel validation, and post-segmentation minimum
viable-volume quality control (>=5.0 cm^3) for mSPACE-Auto.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, Optional, Sequence
import numpy as np

from .io import load_image_and_mask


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

    Expects ``input_folder`` to contain ``<case_id>_0000.nii.gz`` (T2FS),
    ``<case_id>_0001.nii.gz`` (co-registered high-b DWI), and ``<case_id>_0002.nii.gz``
    (co-registered CE-T1FS), as produced by ``preprocess_multiparametric_case()``.
    """
    exe = shutil.which(nnunet_predict_executable)
    if exe is None:
        raise FileNotFoundError(
            f"'{nnunet_predict_executable}' was not found on PATH. Install nnunetv2>=2.4 "
            "and set nnUNet_results to the directory containing trained mSPACE-Auto weights."
        )
    in_dir = Path(input_folder)
    out_dir = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = None
    if nnunet_results_dir is not None:
        import os
        env = os.environ.copy()
        env["nnUNet_results"] = str(nnunet_results_dir)

    cmd = [
        exe,
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-d", str(dataset_id_or_name),
        "-c", "3d_fullres",
        "-f", *[str(f) for f in folds],
        "-device", device,
    ]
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
