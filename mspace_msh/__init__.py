"""mSPACE-MSHscore: 3D MRI spatial autocorrelation and prognostic risk evaluation toolkit."""

__version__ = "1.0.0"

from .io import GEOMETRY_ATOL_MM, load_image_and_mask, save_map_nifti
from .mshscore import (
    SequenceMoranResult,
    compute_mask_max_axial_diameter_cm,
    compute_mshscore_from_morans_i,
    compute_mshscore_multisequence,
    compute_mshscore_with_adc,
    compute_sequence_morans_i_3d,
    fill_internal_necrotic_cavities_3d,
    identify_nonenhancing_fluid_cavities,
    within_tumor_zscore,
)
from .heatmap_vis import (
    create_hi_colormap,
    render_multislice_hi_verification_figure,
    smooth_hi_within_neighborhood,
)
from .survival_models import (
    LOCKED_MODEL_SPECS,
    REPRESENTATIVE_PATIENTS_FIG6,
    TRAINING_PREDICTOR_MEANS,
    compute_nomogram_points,
    load_locked_parameters,
    predict_individual_survival,
)
from .preprocessing import (
    preprocess_multiparametric_case,
    propagate_mask_to_target_grid,
    resample_inplane_preserve_slice,
    rigid_register_to_reference,
    run_n4_bias_correction,
)
from .segmentation_nnunet import (
    DEFAULT_NNUNET_CONFIG,
    build_nnunet_predict_command,
    build_nnunetv2_predict_command,
    get_nnunet_specification,
    propagate_predicted_mask_to_native_dwi,
    resolve_clean_nnunet_input_folder,
    run_nnunet_viable_tumor_inference,
    verify_automated_mask_qc,
)

__all__ = [
    "__version__",
    "GEOMETRY_ATOL_MM",
    "load_image_and_mask",
    "save_map_nifti",
    "SequenceMoranResult",
    "within_tumor_zscore",
    "compute_sequence_morans_i_3d",
    "compute_mshscore_from_morans_i",
    "compute_mshscore_multisequence",
    "compute_mshscore_with_adc",
    "fill_internal_necrotic_cavities_3d",
    "identify_nonenhancing_fluid_cavities",
    "compute_mask_max_axial_diameter_cm",
    "create_hi_colormap",
    "smooth_hi_within_neighborhood",
    "render_multislice_hi_verification_figure",
    "LOCKED_MODEL_SPECS",
    "REPRESENTATIVE_PATIENTS_FIG6",
    "TRAINING_PREDICTOR_MEANS",
    "load_locked_parameters",
    "compute_nomogram_points",
    "predict_individual_survival",
    "run_n4_bias_correction",
    "resample_inplane_preserve_slice",
    "rigid_register_to_reference",
    "propagate_mask_to_target_grid",
    "preprocess_multiparametric_case",
    "DEFAULT_NNUNET_CONFIG",
    "get_nnunet_specification",
    "resolve_clean_nnunet_input_folder",
    "build_nnunetv2_predict_command",
    "build_nnunet_predict_command",
    "propagate_predicted_mask_to_native_dwi",
    "run_nnunet_viable_tumor_inference",
    "verify_automated_mask_qc",
]
