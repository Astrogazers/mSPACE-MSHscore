"""Local heterogeneity map smoothing, binary mask verification, and multi-slice rendering."""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


def create_hi_colormap() -> LinearSegmentedColormap:
    """Blue-white-red colormap centered at h_i = 0.5."""
    return LinearSegmentedColormap.from_list(
        "mSPACE_hi_bwr",
        [(0.0, "#08306b"), (0.25, "#2171b5"), (0.5, "#f7f7f7"), (0.75, "#de2d26"), (1.0, "#7f0000")],
        N=256,
    )


def smooth_hi_within_neighborhood(
    hi_volume: np.ndarray,
    mask: np.ndarray,
    sigma_inplane_vox: float = 1.2,
) -> np.ndarray:
    """Normalized Gaussian smoothing inside the viable-tumor mask for visualization."""
    values = np.asarray(hi_volume, dtype=np.float64)
    finite = (np.asarray(mask) > 0) & np.isfinite(values)
    sigma = (0.5, float(sigma_inplane_vox), float(sigma_inplane_vox))
    num = ndimage.gaussian_filter(np.where(finite, values, 0.0), sigma=sigma)
    den = ndimage.gaussian_filter(finite.astype(np.float64), sigma=sigma)
    out = np.full(values.shape, np.nan, dtype=np.float64)
    valid = finite & (den > 1e-6)
    out[valid] = np.clip(num[valid] / den[valid], 0.0, 1.05)
    return out


def render_multislice_hi_verification_figure(
    mri_volume: np.ndarray,
    mask: np.ndarray,
    hi_volume: np.ndarray,
    morans_i: float,
    patient_id: str,
    sequence_name: str,
    output_path: Path,
    mshscore_3seq: Optional[float] = None,
    num_slices: int = 3,
    spacing_zyx: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    excluded_necrosis_mask: Optional[np.ndarray] = None,
) -> Path:
    """Render multi-slice MRI, binary viable-tumor mask (showing internal exclusions), and h_i maps."""
    image = np.asarray(mri_volume, dtype=np.float64)
    inside = np.asarray(mask) > 0
    excl = (np.asarray(excluded_necrosis_mask) > 0) if excluded_necrosis_mask is not None else np.zeros_like(inside)
    shown_hi = smooth_hi_within_neighborhood(hi_volume, inside)

    valid_z = np.flatnonzero(np.any(inside, axis=(1, 2)))
    n_cols = min(int(num_slices), len(valid_z))
    chosen_z = valid_z[np.linspace(0, len(valid_z) - 1, n_cols, dtype=int)]

    union_roi = inside | excl
    yy, xx = np.where(np.any(union_roi, axis=0))
    y0, y1 = max(0, int(yy.min()) - 14), min(image.shape[1], int(yy.max()) + 15)
    x0, x1 = max(0, int(xx.min()) - 14), min(image.shape[2], int(xx.max()) + 15)
    aspect = float(spacing_zyx[1] / spacing_zyx[2])

    fig, axes = plt.subplots(3, n_cols, squeeze=False, figsize=(3.6 * n_cols + 1.0, 9.6), dpi=200)
    title = f"{patient_id} | {sequence_name} (Moran's I = {morans_i:.3f}, 1 - I = {1.0 - morans_i:.2f})"
    if mshscore_3seq is not None:
        title += f" | MSHscore = {mshscore_3seq:.3f}"
    fig.suptitle(title, fontsize=10.5, fontweight="bold", y=0.97)

    norm = TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0)
    cmap = create_hi_colormap()
    heat = None
    for col, z in enumerate(chosen_z):
        plane = image[z, y0:y1, x0:x1]
        contour = inside[z, y0:y1, x0:x1]
        excl_sl = excl[z, y0:y1, x0:x1]
        vmin, vmax = np.percentile(plane, [2, 98])

        # Row 0: Registered MRI + contour
        ax0 = axes[0, col]
        ax0.imshow(plane, cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect)
        if np.any(contour) and not np.all(contour):
            ax0.contour(contour.astype(float), levels=[0.5], colors=["#f59e0b"], linewidths=1.2)
        if np.any(excl_sl):
            ax0.contour(excl_sl.astype(float), levels=[0.5], colors=["#06b6d4"], linewidths=1.1, linestyles="--")
        ax0.set_title(f"Slice {int(z)}: MRI + Viable Contour", fontsize=9.2)
        ax0.axis("off")

        # Row 1: Binary viable-tumor mask with internal necrotic cavity cutouts
        ax1 = axes[1, col]
        rgb_mask = np.zeros((contour.shape[0], contour.shape[1], 3), dtype=np.float32)
        rgb_mask[contour] = [0.96, 0.97, 0.98]
        rgb_mask[excl_sl] = [0.08, 0.72, 0.83]
        ax1.imshow(rgb_mask, aspect=aspect)
        ax1.set_title(f"Slice {int(z)}: Binary Mask (Viable=White)", fontsize=9.2)
        ax1.axis("off")

        # Row 2: Voxelwise local heterogeneity h_i map
        ax2 = axes[2, col]
        ax2.imshow(plane, cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect)
        heat = ax2.imshow(shown_hi[z, y0:y1, x0:x1], cmap=cmap, norm=norm, aspect=aspect, alpha=0.88)
        if np.any(contour) and not np.all(contour):
            ax2.contour(contour.astype(float), levels=[0.5], colors=["#f59e0b"], linewidths=1.0)
        ax2.set_title(f"Slice {int(z)}: Imaging Feature h_i", fontsize=9.2)
        ax2.axis("off")

    if heat is not None:
        cax = fig.add_axes([0.22, 0.05, 0.56, 0.02])
        cb = fig.colorbar(heat, cax=cax, orientation="horizontal", extend="max")
        cb.set_ticks([0.0, 0.5, 1.0], labels=["0.0 (spatially coherent)", "0.5", "1.0+ (signal intermixing)"])
    fig.subplots_adjust(top=0.90, bottom=0.11, left=0.04, right=0.96, hspace=0.18, wspace=0.10)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path
