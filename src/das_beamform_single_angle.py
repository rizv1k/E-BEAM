"""
Phase 1: Single-angle plane-wave DAS beamformer, correctness reference.

Unlike the PDF's generic das_beamform() — which only computes a receive
delay and assumes a focused-beam acquisition — PICMUS data is PLANE-WAVE:
all 128 elements fire simultaneously at a steering angle, so the total
delay to a pixel has a TRANSMIT component (time for the plane wavefront
to reach the pixel) plus the usual RECEIVE component (echo travel time
back to each element).

This script uses ONE transmit angle (closest to 0 degrees / straight-ahead)
to validate the delay math is correct before extending to compounding
across all 75 angles.
"""

import hdf5plugin
import h5py
import numpy as np

PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"


def load_single_angle(path, angle_idx=None):
    with h5py.File(path, "r") as f:
        scan = f["tracks/track_0/scan"]
        azimuth_angles = scan["azimuth_angles"][:]          # (75,) radians
        initial_times = scan["initial_times"][:]            # (75,)
        sampling_freq = float(scan["sampling_frequency"][()])
        sound_speed = float(scan["sound_speed"][()])

        # Default: pick the angle closest to 0 (straight-ahead), easiest
        # case to validate since it's closest to a "focused" assumption.
        if angle_idx is None:
            angle_idx = int(np.argmin(np.abs(azimuth_angles)))

        # raw_data: (1, n_tx, n_ax, n_el, n_ch) -> pick one tx, one channel
        raw = f["tracks/track_0/data/raw_data"][0, angle_idx, :, :, 0]  # (n_ax, n_el)
        rf_data = raw.T  # -> (n_el, n_ax) = (num_elements, num_samples)

        element_positions = f["probe/probe_geometry"][:]    # (128, 3) x,y,z

    print(f"Using transmit angle index {angle_idx}: "
          f"{np.degrees(azimuth_angles[angle_idx]):.2f} deg")

    return {
        "rf_data": rf_data,
        "element_positions": element_positions,
        "angle": float(azimuth_angles[angle_idx]),
        "initial_time": float(initial_times[angle_idx]),
        "sampling_freq": sampling_freq,
        "sound_speed": sound_speed,
    }


def make_image_grid(element_positions, sampling_freq, sound_speed, num_samples,
                     n_lateral=256, n_depth=256):
    """Build a pixel grid spanning the probe's lateral extent and the
    acquisition's depth range."""
    x_min, x_max = element_positions[:, 0].min(), element_positions[:, 0].max()

    max_depth = (num_samples / sampling_freq) * sound_speed / 2  # round-trip
    z = np.linspace(0.002, max_depth, n_depth)  # skip very shallow depths
    x = np.linspace(x_min, x_max, n_lateral)

    xx, zz = np.meshgrid(x, z)
    grid = np.stack([xx.ravel(), zz.ravel()], axis=1)  # (num_pixels, 2): [x, z]
    return grid, (n_depth, n_lateral)


def das_beamform_plane_wave(rf_data, element_positions, image_grid,
                             angle, initial_time, sampling_freq, sound_speed):
    """
    Total delay per pixel per element = transmit delay (plane wave reaching
    the pixel) + receive delay (echo returning to that element).
    """
    x = image_grid[:, 0]
    z = image_grid[:, 1]

    # Transmit delay: time for a plane wave at `angle` to reach pixel (x, z)
    tx_delay = (x * np.sin(angle) + z * np.cos(angle)) / sound_speed  # (num_pixels,)

    # Receive delay: distance from each pixel to each element / c
    # Use element x,z (assume y/elevation ~ 0 for a 1D linear array)
    elem_xz = element_positions[:, [0, 2]]  # (num_elements, 2)
    diffs = image_grid[:, None, :] - elem_xz[None, :, :]  # (num_pixels, num_elements, 2)
    rx_delay = np.linalg.norm(diffs, axis=2) / sound_speed  # (num_pixels, num_elements)

    total_delay = tx_delay[:, None] + rx_delay  # (num_pixels, num_elements)
    delay_samples = np.round((total_delay - initial_time) * sampling_freq).astype(int)

    num_elements, num_samples = rf_data.shape
    valid = (delay_samples >= 0) & (delay_samples < num_samples)
    delay_samples_clipped = np.clip(delay_samples, 0, num_samples - 1)

    pixel_idx = np.arange(image_grid.shape[0])[:, None]
    elem_idx = np.arange(num_elements)[None, :]
    gathered = rf_data[elem_idx, delay_samples_clipped]  # (num_pixels, num_elements)
    gathered = np.where(valid, gathered, 0.0)

    output = gathered.sum(axis=1)
    return output


if __name__ == "__main__":
    data = load_single_angle(PATH)
    grid, (n_depth, n_lateral) = make_image_grid(
        data["element_positions"], data["sampling_freq"],
        data["sound_speed"], data["rf_data"].shape[1],
    )

    print(f"Beamforming {grid.shape[0]} pixels against "
          f"{data['rf_data'].shape[0]} elements x {data['rf_data'].shape[1]} samples...")

    output = das_beamform_plane_wave(
        data["rf_data"], data["element_positions"], grid,
        data["angle"], data["initial_time"],
        data["sampling_freq"], data["sound_speed"],
    )

    image = output.reshape(n_depth, n_lateral)
    print("Output image shape:", image.shape)
    print("Output range:", image.min(), image.max())

    np.save("results/single_angle_image.npy", image)
    print("Saved results/single_angle_image.npy")