"""
Phase 1 (extended): Full plane-wave compounding across all 75 transmit angles.

Same delay math as das_beamform_single_angle.py, but looped over every
transmission and summed coherently. This is the actual PICMUS methodology
and is what the single-angle image was a stepping stone toward.

The receive delay (pixel-to-element distance / c) doesn't depend on the
transmit angle, so it's computed once and reused across all 75 angles —
only the transmit delay changes per angle. This keeps it fast.
"""

import time

import hdf5plugin  # noqa: F401 — must import before h5py to register plugin path
import h5py
import numpy as np

PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"


def load_all_angles(path):
    with h5py.File(path, "r") as f:
        scan = f["tracks/track_0/scan"]
        azimuth_angles = scan["azimuth_angles"][:]          # (75,)
        initial_times = scan["initial_times"][:]            # (75,)
        sampling_freq = float(scan["sampling_frequency"][()])
        sound_speed = float(scan["sound_speed"][()])

        # raw_data: (1, n_tx, n_ax, n_el, n_ch) -> (n_tx, n_el, n_ax)
        raw = f["tracks/track_0/data/raw_data"][0, :, :, :, 0]  # (75, 1527, 128)
        rf_data = np.transpose(raw, (0, 2, 1))  # -> (75, 128, 1527)

        element_positions = f["probe/probe_geometry"][:]    # (128, 3)

    return {
        "rf_data": rf_data,
        "element_positions": element_positions,
        "angles": azimuth_angles,
        "initial_times": initial_times,
        "sampling_freq": sampling_freq,
        "sound_speed": sound_speed,
    }


def make_image_grid(element_positions, sampling_freq, sound_speed, num_samples,
                     n_lateral=256, n_depth=256):
    x_min, x_max = element_positions[:, 0].min(), element_positions[:, 0].max()
    max_depth = (num_samples / sampling_freq) * sound_speed / 2
    z = np.linspace(0.002, max_depth, n_depth)
    x = np.linspace(x_min, x_max, n_lateral)
    xx, zz = np.meshgrid(x, z)
    grid = np.stack([xx.ravel(), zz.ravel()], axis=1)
    return grid, (n_depth, n_lateral)


def compound_das(rf_data, element_positions, image_grid,
                  angles, initial_times, sampling_freq, sound_speed):
    x = image_grid[:, 0]
    z = image_grid[:, 1]
    num_pixels = image_grid.shape[0]
    num_tx, num_elements, num_samples = rf_data.shape

    # Receive delay doesn't depend on transmit angle -- compute once.
    elem_xz = element_positions[:, [0, 2]]
    diffs = image_grid[:, None, :] - elem_xz[None, :, :]
    rx_delay = np.linalg.norm(diffs, axis=2) / sound_speed  # (num_pixels, num_elements)

    pixel_idx = np.arange(num_pixels)[:, None]
    elem_idx = np.arange(num_elements)[None, :]

    compound = np.zeros(num_pixels, dtype=np.float64)

    for tx in range(num_tx):
        angle = angles[tx]
        t0 = initial_times[tx]

        tx_delay = (x * np.sin(angle) + z * np.cos(angle)) / sound_speed
        total_delay = tx_delay[:, None] + rx_delay
        delay_samples = np.round((total_delay - t0) * sampling_freq).astype(int)

        valid = (delay_samples >= 0) & (delay_samples < num_samples)
        delay_samples_clipped = np.clip(delay_samples, 0, num_samples - 1)

        gathered = rf_data[tx][elem_idx, delay_samples_clipped]  # (num_pixels, num_elements)
        gathered = np.where(valid, gathered, 0.0)
        compound += gathered.sum(axis=1)

    return compound


if __name__ == "__main__":
    data = load_all_angles(PATH)
    grid, (n_depth, n_lateral) = make_image_grid(
        data["element_positions"], data["sampling_freq"],
        data["sound_speed"], data["rf_data"].shape[2],
    )

    print(f"Compounding {data['rf_data'].shape[0]} angles across "
          f"{grid.shape[0]} pixels...")
    start = time.perf_counter()

    output = compound_das(
        data["rf_data"], data["element_positions"], grid,
        data["angles"], data["initial_times"],
        data["sampling_freq"], data["sound_speed"],
    )

    elapsed = time.perf_counter() - start
    print(f"Done in {elapsed:.1f}s (CPU, all 75 angles)")

    image = output.reshape(n_depth, n_lateral)
    print("Output image shape:", image.shape)
    print("Output range:", image.min(), image.max())

    np.save("results/compound_75_image.npy", image)
    print("Saved results/compound_75_image.npy")
