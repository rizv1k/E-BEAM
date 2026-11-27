"""Corrected float64 NumPy CPU baseline matching the E-BEAM GPU beamformer.

Uses PICMUS/Zea polar_angles, per-element t0_delays, initial_times,
nearest-neighbor sample selection, uniform receive weighting, and |K|
normalization. Intended as the numerical reference for the GPU pipeline.
"""

import time
import hdf5plugin  # noqa: F401
import h5py
import numpy as np

PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"


def load_data(path):
    with h5py.File(path, "r") as f:
        scan = f["tracks/track_0/scan"]
        polar_angles = scan["polar_angles"][:]
        initial_times = scan["initial_times"][:]
        t0_delays = scan["t0_delays"][:]
        sampling_freq = float(scan["sampling_frequency"][()])
        sound_speed = float(scan["sound_speed"][()])
        raw = f["tracks/track_0/data/raw_data"][0, :, :, :, 0]
        rf_data = np.transpose(raw, (0, 2, 1)).astype(np.float64, copy=False)
        element_positions = f["probe/probe_geometry"][:].astype(np.float64, copy=False)
    return rf_data, element_positions, polar_angles, initial_times, t0_delays, sampling_freq, sound_speed


def make_grid(element_positions, sampling_freq, sound_speed, num_samples, n_lateral=256, n_depth=256):
    x_min, x_max = element_positions[:, 0].min(), element_positions[:, 0].max()
    max_depth = (num_samples / sampling_freq) * sound_speed / 2
    z = np.linspace(0.002, max_depth, n_depth, dtype=np.float64)
    x = np.linspace(x_min, x_max, n_lateral, dtype=np.float64)
    xx, zz = np.meshgrid(x, z)
    return np.stack([xx.ravel(), zz.ravel()], axis=1), (n_depth, n_lateral)


def beamform(rf_data, element_positions, grid, polar_angles, initial_times, t0_delays,
             sampling_freq, sound_speed, angle_indices=None):
    n_tx, n_el, n_samples = rf_data.shape
    if angle_indices is None:
        angle_indices = np.arange(n_tx)

    # Receive travel times, shape (pixels, elements).
    dx = grid[:, None, 0] - element_positions[None, :, 0]
    dz = grid[:, None, 1] - element_positions[None, :, 2]
    rx_delay = np.sqrt(dx * dx + dz * dz) / sound_speed

    compound = np.zeros(grid.shape[0], dtype=np.float64)

    for tx in angle_indices:
        # Zea plane-wave convention for forward imaging region:
        # transmit arrival = max_i(rx_delay_i + t0_delay_i).
        tx_delay = np.max(rx_delay + t0_delays[tx][None, :], axis=1) - initial_times[tx]
        total_delay = tx_delay[:, None] + rx_delay
        sample_idx = np.rint(total_delay * sampling_freq).astype(np.int64)

        valid = (sample_idx >= 0) & (sample_idx < n_samples)
        clipped = np.clip(sample_idx, 0, n_samples - 1)
        gathered = rf_data[tx][np.arange(n_el)[None, :], clipped]
        gathered[~valid] = 0.0
        compound += gathered.sum(axis=1)

    compound /= len(angle_indices)
    return compound


if __name__ == "__main__":
    print("Loading corrected CPU baseline data...")
    data = load_data(PATH)
    rf_data, element_positions, polar_angles, initial_times, t0_delays, fs, c = data
    grid, shape = make_grid(element_positions, fs, c, rf_data.shape[2])

    print(f"Compounding {len(polar_angles)} angles across {grid.shape[0]} pixels...")
    start = time.perf_counter()
    output = beamform(rf_data, element_positions, grid, polar_angles, initial_times,
                      t0_delays, fs, c)
    elapsed = time.perf_counter() - start

    image = output.reshape(shape)
    print(f"Done in {elapsed:.3f}s (CPU float64, corrected timing, all 75 angles)")
    print(f"Output image shape: {image.shape}")
    print(f"Output range: {image.min()} {image.max()}")
    np.save("results/compound_75_cpu_corrected.npy", image)
    print("Saved results/compound_75_cpu_corrected.npy")
