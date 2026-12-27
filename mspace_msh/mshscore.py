"""3D physical-neighborhood Moran's I, MSHscore, sensitivity variants, and mask geometry utilities."""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.distance import pdist


@dataclass(frozen=True)
class SequenceMoranResult:
    """Single-sequence 3D Moran's I, voxelwise local maps, and neighborhood statistics."""
    sequence_name: str
    morans_i: float
    one_minus_i: float
    weighted_mean_hi: float
    num_voxels: int
    sum_z_squared: float
    total_weight_sum: float
    through_plane_weight_fraction: float
    mean_neighbor_count: float
    z_volume: np.ndarray
    lag_volume: np.ndarray
    hi_volume: np.ndarray
    wi_volume: np.ndarray
    volume_cm3: float
    radius_mm: float = 6.0
    weight_mode: str = "inverse_distance"


def within_tumor_zscore(volume: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Standardize intensities inside the tumor mask using population SD (ddof=0)."""
    img = np.asarray(volume, dtype=np.float64)
    roi = np.asarray(mask) > 0
    if img.ndim != 3 or img.shape != roi.shape:
        raise ValueError("volume and mask must be 3D arrays with identical shapes.")
    values = img[roi]
    if values.size < 2:
        raise ValueError("Mask must contain at least 2 voxels.")
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=0))
    if sd <= 0:
        raise ValueError("ROI intensity variance is zero.")
    z_values = (values - mean) / sd
    z_volume = np.zeros_like(img, dtype=np.float64)
    z_volume[roi] = z_values
    return z_values, z_volume, mean, sd


def _spatial_weights_from_distances(dist_mm: np.ndarray, radius_mm: float, weight_mode: str) -> np.ndarray:
    if weight_mode == "inverse_distance":
        return 1.0 / dist_mm
    if weight_mode == "inverse_distance_squared":
        return 1.0 / (dist_mm ** 2)
    if weight_mode == "gaussian":
        sigma = max(float(radius_mm) / 2.0, 1e-6)
        return np.exp(-(dist_mm ** 2) / (2.0 * sigma * sigma))
    if weight_mode == "binary_uniform":
        return np.ones_like(dist_mm, dtype=np.float64)
    raise ValueError(f"Unsupported weight_mode: {weight_mode}")


def compute_sequence_morans_i_3d(
    volume: np.ndarray,
    mask: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
    radius_mm: float = 6.0,
    sequence_name: str = "T2FS",
    min_volume_cm3: float = 5.0,
    weight_mode: str = "inverse_distance",
) -> SequenceMoranResult:
    """Compute 3D Moran's I and voxelwise local heterogeneity h_i within a physical 3D sphere."""
    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    z_values, z_volume, _, _ = within_tumor_zscore(volume, mask)
    roi = np.asarray(mask) > 0
    n_vox = int(z_values.size)

    voxel_vol_cm3 = float(np.prod(spacing)) / 1000.0
    volume_cm3 = n_vox * voxel_vol_cm3
    if volume_cm3 + 1e-12 < min_volume_cm3:
        raise ValueError(
            f"{sequence_name} viable tumor volume ({volume_cm3:.2f} cm^3) is below minimum QC threshold ({min_volume_cm3:.1f} cm^3)."
        )

    nz_z, nz_y, nz_x = np.where(roi)
    z0, z1 = int(nz_z.min()), int(nz_z.max()) + 1
    y0, y1 = int(nz_y.min()), int(nz_y.max()) + 1
    x0, x1 = int(nz_x.min()), int(nz_x.max()) + 1

    roi_bb = roi[z0:z1, y0:y1, x0:x1]
    roi_f = roi_bb.astype(np.float64)
    z_bb = z_volume[z0:z1, y0:y1, x0:x1]
    bz, by, bx = roi_bb.shape

    sz, sy, sx = float(spacing[0]), float(spacing[1]), float(spacing[2])
    r_max = float(radius_mm)
    max_dz = int(np.floor(r_max / sz + 1e-12))
    max_dy = int(np.floor(r_max / sy + 1e-12))
    max_dx = int(np.floor(r_max / sx + 1e-12))

    # Enumerate half-space integer offsets (dz, dy, dx) > (0, 0, 0) inside physical sphere r_max
    dz_grid, dy_grid, dx_grid = np.meshgrid(
        np.arange(0, max_dz + 1),
        np.arange(-max_dy, max_dy + 1),
        np.arange(-max_dx, max_dx + 1),
        indexing="ij",
    )
    dz_flat = dz_grid.ravel()
    dy_flat = dy_grid.ravel()
    dx_flat = dx_grid.ravel()
    half_mask = (dz_flat > 0) | ((dz_flat == 0) & (dy_flat > 0)) | ((dz_flat == 0) & (dy_flat == 0) & (dx_flat > 0))
    dz_flat, dy_flat, dx_flat = dz_flat[half_mask], dy_flat[half_mask], dx_flat[half_mask]

    dist_flat = np.sqrt((dz_flat * sz) ** 2 + (dy_flat * sy) ** 2 + (dx_flat * sx) ** 2)
    in_sphere = (dist_flat > 0.0) & (dist_flat <= r_max + 1e-12)
    dz_arr = dz_flat[in_sphere]
    dy_arr = dy_flat[in_sphere]
    dx_arr = dx_flat[in_sphere]
    w_arr = _spatial_weights_from_distances(dist_flat[in_sphere], r_max, weight_mode)

    wi_bb = np.zeros_like(z_bb, dtype=np.float64)
    wz_bb = np.zeros_like(z_bb, dtype=np.float64)
    nc_bb = np.zeros(roi_bb.shape, dtype=np.float64)
    s0 = 0.0
    tp_weight_sum = 0.0
    numerator = 0.0

    for k in range(len(w_arr)):
        dz, dy, dx = int(dz_arr[k]), int(dy_arr[k]), int(dx_arr[k])
        if dz >= bz or abs(dy) >= by or abs(dx) >= bx:
            continue
        w = float(w_arr[k])
        sz_i, sz_j = slice(0, bz - dz), slice(dz, bz)
        sy_i, sy_j = (slice(0, by - dy), slice(dy, by)) if dy >= 0 else (slice(-dy, by), slice(0, by + dy))
        sx_i, sx_j = (slice(0, bx - dx), slice(dx, bx)) if dx >= 0 else (slice(-dx, bx), slice(0, bx + dx))

        ri_view = roi_f[sz_i, sy_i, sx_i]
        rj_view = roi_f[sz_j, sy_j, sx_j]
        pair_cnt = float(np.sum(ri_view * rj_view))
        if pair_cnt == 0.0:
            continue

        w_pair = 2.0 * w * pair_cnt
        s0 += w_pair
        if dz != 0:
            tp_weight_sum += w_pair

        zi_view = z_bb[sz_i, sy_i, sx_i]
        zj_view = z_bb[sz_j, sy_j, sx_j]
        numerator += 2.0 * w * float(np.sum(zi_view * zj_view))

        wi_bb[sz_i, sy_i, sx_i] += w * rj_view
        wi_bb[sz_j, sy_j, sx_j] += w * ri_view
        wz_bb[sz_i, sy_i, sx_i] += w * zj_view
        wz_bb[sz_j, sy_j, sx_j] += w * zi_view
        nc_bb[sz_i, sy_i, sx_i] += rj_view
        nc_bb[sz_j, sy_j, sx_j] += ri_view

    if s0 <= 0.0:
        raise ValueError("No voxel pairs found within radius_mm.")

    wi = wi_bb[roi_bb]
    weighted_z_sum = wz_bb[roi_bb]
    neighbor_counts = nc_bb[roi_bb]

    morans_i = numerator / s0

    lag_vals = np.full(n_vox, np.nan, dtype=np.float64)
    hi_vals = np.full(n_vox, np.nan, dtype=np.float64)
    valid = wi > 0
    lag_vals[valid] = weighted_z_sum[valid] / wi[valid]
    hi_vals[valid] = 1.0 - z_values[valid] * lag_vals[valid]

    weighted_mean_hi = float(np.sum(wi[valid] * hi_vals[valid]) / np.sum(wi[valid]))
    tp_fraction = float(tp_weight_sum / s0)

    lag_volume = np.full(volume.shape, np.nan, dtype=np.float64)
    hi_volume = np.full(volume.shape, np.nan, dtype=np.float64)
    wi_volume = np.zeros(volume.shape, dtype=np.float64)
    lag_volume[roi] = lag_vals
    hi_volume[roi] = hi_vals
    wi_volume[roi] = wi

    return SequenceMoranResult(
        sequence_name=sequence_name,
        morans_i=morans_i,
        one_minus_i=1.0 - morans_i,
        weighted_mean_hi=weighted_mean_hi,
        num_voxels=n_vox,
        sum_z_squared=float(np.sum(z_values ** 2)),
        total_weight_sum=s0,
        through_plane_weight_fraction=tp_fraction,
        mean_neighbor_count=float(np.mean(neighbor_counts)),
        z_volume=z_volume,
        lag_volume=lag_volume,
        hi_volume=hi_volume,
        wi_volume=wi_volume,
        volume_cm3=volume_cm3,
        radius_mm=float(radius_mm),
        weight_mode=weight_mode,
    )


def compute_mshscore_from_morans_i(
    i_t2fs: float,
    i_dwi: float,
    i_cet1fs: float,
    sequence_weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Compute 3-sequence MSHscore and single-sequence MSHscore_T2W from Moran's I."""
    if sequence_weights is None:
        w = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
    else:
        w = np.asarray(sequence_weights, dtype=np.float64)
        if w.shape != (3,) or np.sum(w) <= 0:
            raise ValueError("sequence_weights must contain 3 positive numbers.")
        w = w / np.sum(w)
    vals = np.array([float(i_t2fs), float(i_dwi), float(i_cet1fs)], dtype=np.float64)
    return {
        "I_T2FS": float(i_t2fs),
        "I_DWI": float(i_dwi),
        "I_CET1FS": float(i_cet1fs),
        "MSHscore": float(1.0 - np.sum(w * vals)),
        "MSHscore_T2W": 1.0 - float(i_t2fs),
    }


def compute_mshscore_multisequence(
    t2_vol: np.ndarray, t2_mask: np.ndarray, t2_spacing: Tuple[float, float, float],
    dwi_vol: np.ndarray, dwi_mask: np.ndarray, dwi_spacing: Tuple[float, float, float],
    ce_vol: np.ndarray, ce_mask: np.ndarray, ce_spacing: Tuple[float, float, float],
    radius_mm: float = 6.0,
    min_volume_cm3: float = 5.0,
    weight_mode: str = "inverse_distance",
    sequence_weights: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """Compute 3-sequence MSHscore and per-sequence local heterogeneity results."""
    res_t2 = compute_sequence_morans_i_3d(t2_vol, t2_mask, t2_spacing, radius_mm, "T2FS", min_volume_cm3, weight_mode)
    res_dwi = compute_sequence_morans_i_3d(dwi_vol, dwi_mask, dwi_spacing, radius_mm, "DWI", min_volume_cm3, weight_mode)
    res_ce = compute_sequence_morans_i_3d(ce_vol, ce_mask, ce_spacing, radius_mm, "CE-T1FS", min_volume_cm3, weight_mode)
    summary = compute_mshscore_from_morans_i(res_t2.morans_i, res_dwi.morans_i, res_ce.morans_i, sequence_weights)
    return {
        **summary,
        "sequences": {"T2FS": res_t2, "DWI": res_dwi, "CE-T1FS": res_ce},
    }


def compute_mshscore_with_adc(
    t2_vol: np.ndarray, t2_mask: np.ndarray, t2_spacing: Tuple[float, float, float],
    adc_vol: np.ndarray, adc_mask: np.ndarray, adc_spacing: Tuple[float, float, float],
    ce_vol: np.ndarray, ce_mask: np.ndarray, ce_spacing: Tuple[float, float, float],
    radius_mm: float = 6.0,
    min_volume_cm3: float = 5.0,
) -> Dict[str, object]:
    """Compute ADC-substituted 3-sequence MSHscore (replacing high-b DWI with ADC Moran's I)."""
    res_t2 = compute_sequence_morans_i_3d(t2_vol, t2_mask, t2_spacing, radius_mm, "T2FS", min_volume_cm3)
    res_adc = compute_sequence_morans_i_3d(adc_vol, adc_mask, adc_spacing, radius_mm, "ADC", min_volume_cm3)
    res_ce = compute_sequence_morans_i_3d(ce_vol, ce_mask, ce_spacing, radius_mm, "CE-T1FS", min_volume_cm3)
    msh_adc = 1.0 - (res_t2.morans_i + res_adc.morans_i + res_ce.morans_i) / 3.0
    return {
        "I_T2FS": res_t2.morans_i,
        "I_ADC": res_adc.morans_i,
        "I_CET1FS": res_ce.morans_i,
        "MSHscore_ADC": float(msh_adc),
        "sequences": {"T2FS": res_t2, "ADC": res_adc, "CE-T1FS": res_ce},
    }


def fill_internal_necrotic_cavities_3d(viable_mask_zyx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (filled_whole_tumor_mask, excluded_internal_cavity_mask) via 2D/3D hole filling."""
    viable = np.asarray(viable_mask_zyx) > 0
    filled_3d = ndi.binary_fill_holes(viable)
    filled_slices = np.zeros_like(viable)
    for z in range(viable.shape[0]):
        if np.any(viable[z]):
            filled_slices[z] = ndi.binary_fill_holes(viable[z])
    whole = filled_3d | filled_slices
    cavities = whole & (~viable)
    return whole, cavities


def identify_nonenhancing_fluid_cavities(
    t2fs_zyx: np.ndarray,
    cet1fs_zyx: np.ndarray,
    gross_mask_zyx: np.ndarray,
    min_cavity_volume_cm3: float = 0.25,
    spacing_zyx: Tuple[float, float, float] = (3.0, 1.0, 1.0),
    dwi_highb_zyx: Optional[np.ndarray] = None,
    dwi_max_percentile: float = 50.0,
    allow_two_sequence_fallback: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Identify candidate macroscopic nonenhancing fluid-necrotic pockets inside a gross tumor mask.

    Operational three-sequence criterion (Methods, subject to radiologist anatomical verification;
    note that the 74-case paired audit in Supplementary Table 4C used radiologist-verified masks):
    1. Nonenhancing on CE-T1FS (<=20th intratumoral percentile);
    2. Fluid-hyperintense on T2FS (>=75th intratumoral percentile);
    3. Absent diffusion restriction on co-registered high-b DWI (<=dwi_max_percentile, default 50th
       intratumoral percentile; ``dwi_highb_zyx`` is required unless ``allow_two_sequence_fallback=True``);
    4. Contiguous interior physical volume >= ``min_cavity_volume_cm3`` (default 0.25 cm^3, evaluated
       directly in cm^3 without integer voxel-count rounding downward).
    """
    gross = np.asarray(gross_mask_zyx) > 0
    if t2fs_zyx.shape != gross.shape or cet1fs_zyx.shape != gross.shape:
        raise ValueError("t2fs_zyx, cet1fs_zyx, and gross_mask_zyx must share identical 3D shapes.")
    if dwi_highb_zyx is None and not allow_two_sequence_fallback:
        raise ValueError(
            "dwi_highb_zyx is required for the three-sequence necrotic-cavity rule "
            "(set allow_two_sequence_fallback=True only for exploratory two-sequence checks)."
        )
    if dwi_highb_zyx is not None and dwi_highb_zyx.shape != gross.shape:
        raise ValueError("dwi_highb_zyx must be co-registered to the same 3D grid as gross_mask_zyx.")
    if int(gross.sum()) < 20:
        return gross.copy(), np.zeros_like(gross)
    if not (np.all(np.isfinite(t2fs_zyx[gross])) and np.all(np.isfinite(cet1fs_zyx[gross]))):
        raise ValueError("Non-finite voxel intensities detected inside gross_mask_zyx on T2FS or CE-T1FS.")
    if dwi_highb_zyx is not None and not np.all(np.isfinite(dwi_highb_zyx[gross])):
        raise ValueError("Non-finite voxel intensities detected inside gross_mask_zyx on high-b DWI.")

    ce_vals = cet1fs_zyx[gross]
    t2_vals = t2fs_zyx[gross]
    ce_thr = np.percentile(ce_vals, 20.0)
    t2_thr = np.percentile(t2_vals, 75.0)

    # Restrict to interior of gross tumor (at least 1 in-plane pixel inside outer contour)
    interior = np.zeros_like(gross)
    for z in range(gross.shape[0]):
        if np.any(gross[z]):
            interior[z] = ndi.binary_erosion(gross[z], iterations=1)
    cand = interior & (cet1fs_zyx <= ce_thr) & (t2fs_zyx >= t2_thr)
    if dwi_highb_zyx is not None:
        dwi_thr = np.percentile(dwi_highb_zyx[gross], float(dwi_max_percentile))
        cand = cand & (dwi_highb_zyx <= dwi_thr)

    vox_cm3 = float(np.prod(spacing_zyx)) / 1000.0
    lbl, n_comp = ndi.label(cand)
    necrotic = np.zeros_like(gross)
    if n_comp > 0:
        counts = np.bincount(lbl.ravel())
        comp_vol_cm3 = counts.astype(np.float64) * vox_cm3
        keep_ids = np.where((counts >= 3) & (comp_vol_cm3 + 1e-12 >= float(min_cavity_volume_cm3)))[0]
        keep_ids = keep_ids[keep_ids > 0]
        if keep_ids.size > 0:
            necrotic = np.isin(lbl, keep_ids)
    viable = gross & (~necrotic)
    return viable, necrotic


def compute_mask_max_axial_diameter_cm(
    mask_zyx: np.ndarray,
    spacing_zyx: Tuple[float, float, float],
) -> float:
    """Derive 2D maximum axial tumor diameter (Feret caliper diameter, in cm) from segmentation mask."""
    roi = np.asarray(mask_zyx) > 0
    sy, sx = float(spacing_zyx[1]), float(spacing_zyx[2])
    max_mm = 0.0
    for z in range(roi.shape[0]):
        sl = roi[z]
        n_pts = int(sl.sum())
        if n_pts == 0:
            continue
        if n_pts == 1:
            max_mm = max(max_mm, max(sy, sx))
            continue
        pts_yx = np.argwhere(sl).astype(np.float64)
        pts_mm = np.column_stack([pts_yx[:, 0] * sy, pts_yx[:, 1] * sx])
        if len(pts_mm) >= 12:
            try:
                hull = ConvexHull(pts_mm)
                pts_mm = pts_mm[hull.vertices]
            except Exception:
                pass
        d_slice = float(np.max(pdist(pts_mm))) if len(pts_mm) >= 2 else max(sy, sx)
        if d_slice > max_mm:
            max_mm = d_slice
    return max_mm / 10.0
