"""
CNR and FWHM — the two PICMUS-standard quality metrics not yet covered by
SSIM/PSNR (per A6 follow-up).

CNR: uses the contrast_speckle phantom (anechoic cyst vs. surrounding
speckle). Requires you to confirm the cyst's location by eye first --
PICMUS's published cyst coordinates vary slightly by dataset revision, and
getting this wrong silently produces a meaningless number, so this script
makes you look at the image before trusting any CNR value.

FWHM: uses the resolution_distorsion phantom (point targets), full 75
angles, fp32 -- auto-finds the brightest point in a search window and
measures -6dB width along both lateral and axial directions.

Run in two steps:
  1. python src/analyze_quality.py --locate
     -> saves labeled images with a pixel/mm grid so you can read off
        the cyst center (for CNR) and confirm the point target(for FWHM)
  2. Edit the ROI_* / PEAK_SEARCH_* constants below based on what you see,
     then: python src/analyze_quality.py --measure
"""

import sys
from pathlib import Path

import hdf5plugin  # noqa: F401
import h5py
import numpy as np
from scipy.signal import hilbert
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from das_beamform_gpu_fp16 import load_all_angles, make_image_grid, compound_das_gpu

RESOLUTION_PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"
CONTRAST_PATH = "data/picmus/database/simulation/contrast_speckle/contrast_speckle_simu_dataset_rf/contrast_speckle_simu_dataset_rf.hdf5"

# --- Set from visual inspection of locate_contrast_cyst.png / locate_point_target.png ---
# CNR: center anechoic cyst in the contrast phantom (there are 3 dark regions
# at this depth; the center one at x~0mm is the real cyst, the two at
# x~+-13mm are separate dark regions -- background ring kept tight to avoid them)
ROI_CYST_CENTER_MM = (0.0, 43.0)
ROI_CYST_RADIUS_MM = 4.0
ROI_BACKGROUND_OFFSET_MM = 4.0     # background ring: inner radius = 4+4 = 8mm
ROI_BACKGROUND_WIDTH_MM = 2.0      # outer radius = 10mm (stays clear of side regions at ~13mm)

# FWHM: isolated point target at x~+15mm, z~20mm (chosen over the crowded
# row at z~39mm where targets sit close enough to interfere with each other)
PEAK_SEARCH_X_RANGE_MM = (13.0, 17.0)
PEAK_SEARCH_Z_RANGE_MM = (18.0, 22.0)
# ---------------------------------------------------------------------------


def to_envelope(image):
    """Return the Hilbert-transform envelope of the beamformed RF image."""
    analytic = hilbert(image, axis=0)
    return np.abs(analytic)


def to_bmode_db(image, dynamic_range_db=60):
    envelope = to_envelope(image)
    envelope_db = 20 * np.log10(envelope / (envelope.max() + 1e-12) + 1e-12)
    return np.clip(envelope_db, -dynamic_range_db, 0)


def beamform_full(path):
    data = load_all_angles(path)
    grid, shape = make_image_grid(
        data["element_positions"], data["sampling_freq"],
        data["sound_speed"], data["rf_data"].shape[2],
    )
    output = compound_das_gpu(
        data["rf_data"], data["element_positions"], grid,
        data["angles"], data["initial_times"],
        data["sampling_freq"], data["sound_speed"],
        precision="fp32", t0_delays=data["t0_delays"],
    )
    image = output.reshape(shape)

    x_min, x_max = data["element_positions"][:, 0].min(), data["element_positions"][:, 0].max()
    max_depth = (data["rf_data"].shape[2] / data["sampling_freq"]) * data["sound_speed"] / 2
    extent_mm = (x_min * 1000, x_max * 1000, max_depth * 1000, 2.0)  # (left, right, bottom, top) in mm, z grows downward

    return image, shape, extent_mm


def mm_to_pixel(x_mm, z_mm, extent_mm, shape):
    left, right, bottom, top = extent_mm
    n_depth, n_lateral = shape
    col = (x_mm - left) / (right - left) * (n_lateral - 1)
    row = (z_mm - top) / (bottom - top) * (n_depth - 1)
    return int(round(row)), int(round(col))


def make_circular_mask(shape, extent_mm, center_mm, radius_mm):
    n_depth, n_lateral = shape
    left, right, bottom, top = extent_mm
    x_mm = np.linspace(left, right, n_lateral)
    z_mm = np.linspace(top, bottom, n_depth)
    xx, zz = np.meshgrid(x_mm, z_mm)
    dist = np.sqrt((xx - center_mm[0]) ** 2 + (zz - center_mm[1]) ** 2)
    return dist <= radius_mm


def compute_cnr(envelope, extent_mm):
    """Compute PICMUS-style CNR from the linear envelope-domain image.

    CNR(dB) = 20*log10(|mu_in-mu_out| / sqrt((sigma_in^2+sigma_out^2)/2))

    The metric is computed on the envelope, not on the log-compressed dB image.
    """
    cyst_mask = make_circular_mask(envelope.shape, extent_mm, ROI_CYST_CENTER_MM, ROI_CYST_RADIUS_MM)
    bg_outer = make_circular_mask(envelope.shape, extent_mm, ROI_CYST_CENTER_MM,
                                   ROI_CYST_RADIUS_MM + ROI_BACKGROUND_OFFSET_MM + ROI_BACKGROUND_WIDTH_MM)
    bg_inner = make_circular_mask(envelope.shape, extent_mm, ROI_CYST_CENTER_MM,
                                   ROI_CYST_RADIUS_MM + ROI_BACKGROUND_OFFSET_MM)
    background_mask = bg_outer & ~bg_inner

    signal_vals = envelope[cyst_mask]
    background_vals = envelope[background_mask]

    mu_s, mu_b = signal_vals.mean(), background_vals.mean()
    sigma_s, sigma_b = signal_vals.std(), background_vals.std()
    denominator = np.sqrt((sigma_s ** 2 + sigma_b ** 2) / 2.0)
    cnr = 20.0 * np.log10(np.abs(mu_s - mu_b) / (denominator + 1e-12))

    return cnr, (mu_s, sigma_s, signal_vals.size), (mu_b, sigma_b, background_vals.size), cyst_mask, background_mask


def compute_fwhm(image_db, extent_mm):
    (row0, col0) = mm_to_pixel(PEAK_SEARCH_X_RANGE_MM[0], PEAK_SEARCH_Z_RANGE_MM[0], extent_mm, image_db.shape)
    (row1, col1) = mm_to_pixel(PEAK_SEARCH_X_RANGE_MM[1], PEAK_SEARCH_Z_RANGE_MM[1], extent_mm, image_db.shape)
    row0, row1 = sorted([row0, row1])
    col0, col1 = sorted([col0, col1])

    window = image_db[row0:row1, col0:col1]
    local_peak = np.unravel_index(np.argmax(window), window.shape)
    peak_row, peak_col = row0 + local_peak[0], col0 + local_peak[1]

    n_depth, n_lateral = image_db.shape
    left, right, bottom, top = extent_mm
    lateral_mm_per_px = (right - left) / (n_lateral - 1)
    axial_mm_per_px = (bottom - top) / (n_depth - 1)

    def fwhm_1d(profile, mm_per_px):
        peak_val = profile.max()
        half_level = peak_val - 6  # -6dB width
        peak_idx = np.argmax(profile)

        left_idx = peak_idx
        while left_idx > 0 and profile[left_idx] > half_level:
            left_idx -= 1
        right_idx = peak_idx
        while right_idx < len(profile) - 1 and profile[right_idx] > half_level:
            right_idx += 1

        width_px = right_idx - left_idx
        return width_px * mm_per_px

    lateral_profile = image_db[peak_row, :]
    axial_profile = image_db[:, peak_col]

    fwhm_lateral_mm = fwhm_1d(lateral_profile, lateral_mm_per_px)
    fwhm_axial_mm = fwhm_1d(axial_profile, axial_mm_per_px)

    return fwhm_lateral_mm, fwhm_axial_mm, (peak_row, peak_col)


def save_locator_image(image_db, extent_mm, path, title):
    fig, ax = plt.subplots(figsize=(6, 6))
    left, right, bottom, top = extent_mm
    ax.imshow(image_db, cmap="gray", vmin=-60, vmax=0, aspect="auto",
              extent=(left, right, bottom, top))
    ax.set_xlabel("Lateral (mm)")
    ax.set_ylabel("Depth (mm)")
    ax.set_title(title)
    ax.grid(True, color="red", alpha=0.3, linestyle="--")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path} -- open this and read off mm coordinates")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "--locate"

    if mode == "--locate":
        print("Beamforming contrast_speckle phantom...")
        contrast_image, contrast_shape, contrast_extent = beamform_full(CONTRAST_PATH)
        contrast_envelope = to_envelope(contrast_image)
        contrast_db = 20 * np.log10(contrast_envelope / (contrast_envelope.max() + 1e-12) + 1e-12)
        contrast_db = np.clip(contrast_db, -60, 0)
        save_locator_image(contrast_db, contrast_extent, "results/locate_contrast_cyst.png",
                            "Contrast phantom -- find the anechoic cyst center (mm)")

        print("Beamforming resolution_distorsion phantom...")
        res_image, res_shape, res_extent = beamform_full(RESOLUTION_PATH)
        res_db = to_bmode_db(res_image)
        save_locator_image(res_db, res_extent, "results/locate_point_target.png",
                            "Resolution phantom -- confirm a point target falls in the search window")

        np.save("results/_contrast_envelope_cache.npy", contrast_envelope)
        np.save("results/_contrast_db_cache.npy", contrast_db)
        np.save("results/_contrast_extent_cache.npy", np.array(contrast_extent))
        np.save("results/_res_db_cache.npy", res_db)
        np.save("results/_res_extent_cache.npy", np.array(res_extent))

        print("\nOpen results/locate_contrast_cyst.png and results/locate_point_target.png.")
        print("Update ROI_CYST_CENTER_MM / PEAK_SEARCH_X_RANGE_MM / PEAK_SEARCH_Z_RANGE_MM")
        print("at the top of this script based on what you see, then run with --measure.")

    elif mode == "--measure":
        envelope_cache = "results/_contrast_envelope_cache.npy"
        if not Path(envelope_cache).exists():
            raise FileNotFoundError(
                "Missing results/_contrast_envelope_cache.npy. "
                "Run `python src\analyze_quality.py --locate` once with this fixed script first."
            )
        contrast_envelope = np.load(envelope_cache)
        contrast_db = np.load("results/_contrast_db_cache.npy")
        contrast_extent = tuple(np.load("results/_contrast_extent_cache.npy"))
        res_db = np.load("results/_res_db_cache.npy")
        res_extent = tuple(np.load("results/_res_extent_cache.npy"))

        cnr, signal_stats, bg_stats, cyst_mask, bg_mask = compute_cnr(contrast_envelope, contrast_extent)
        print(f"\nCNR = {cnr:.3f} dB")
        print(f"  Cyst envelope:      mean={signal_stats[0]:.6g}, std={signal_stats[1]:.6g}, n={signal_stats[2]} px")
        print(f"  Background envelope: mean={bg_stats[0]:.6g}, std={bg_stats[1]:.6g}, n={bg_stats[2]} px")

        fig, ax = plt.subplots(figsize=(6, 6))
        left, right, bottom, top = contrast_extent
        ax.imshow(contrast_db, cmap="gray", vmin=-60, vmax=0, aspect="auto", extent=(left, right, bottom, top))
        ax.contour(np.linspace(left, right, contrast_db.shape[1]),
                   np.linspace(top, bottom, contrast_db.shape[0]),
                   cyst_mask, levels=[0.5], colors="lime")
        ax.contour(np.linspace(left, right, contrast_db.shape[1]),
                   np.linspace(top, bottom, contrast_db.shape[0]),
                   bg_mask, levels=[0.5], colors="cyan")
        ax.set_title(f"CNR = {cnr:.3f} (green=signal ROI, cyan=background ROI)")
        plt.savefig("results/cnr_roi_check.png", dpi=150, bbox_inches="tight")
        print("Saved results/cnr_roi_check.png -- verify the ROIs actually sit on the cyst/background")

        fwhm_lat, fwhm_ax, peak_loc = compute_fwhm(res_db, res_extent)
        print(f"\nFWHM at peak (row={peak_loc[0]}, col={peak_loc[1]}):")
        print(f"  Lateral FWHM = {fwhm_lat:.3f} mm")
        print(f"  Axial FWHM   = {fwhm_ax:.3f} mm")

    else:
        print("Usage: python analyze_quality.py [--locate|--measure]")
