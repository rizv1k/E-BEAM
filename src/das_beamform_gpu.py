"""
Phase 2: GPU port of the 75-angle compounding beamformer from Phase 1.

Same delay math as das_beamform_compound.py, but tensors live on CUDA and
the per-angle gather/sum runs on the GPU. Receive delay is still computed
once and reused across all 75 angles (same optimization as the CPU version).

Loops over angles in Python rather than fully vectorizing the tx dimension --
doing all 75 angles at once would need ~5GB+ of intermediate delay tensors,
too much headroom risk on an 8GB card. This keeps memory safe while still
moving the expensive gather/sum work onto the GPU.
"""

import time

import hdf5plugin  # noqa: F401 — must import before h5py to register plugin path
import h5py
import numpy as np
import torch

PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"


def load_all_angles(path):
    with h5py.File(path, "r") as f:
        scan = f["tracks/track_0/scan"]
        azimuth_angles = scan["azimuth_angles"][:]
        initial_times = scan["initial_times"][:]
        sampling_freq = float(scan["sampling_frequency"][()])
        sound_speed = float(scan["sound_speed"][()])

        raw = f["tracks/track_0/data/raw_data"][0, :, :, :, 0]  # (75, 1527, 128)
        rf_data = np.transpose(raw, (0, 2, 1))  # -> (75, 128, 1527)

        element_positions = f["probe/probe_geometry"][:]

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


def compound_das_gpu(rf_data, element_positions, image_grid,
                      angles, initial_times, sampling_freq, sound_speed,
                      device="cuda"):
    num_tx, num_elements, num_samples = rf_data.shape
    num_pixels = image_grid.shape[0]

    rf = torch.as_tensor(rf_data, device=device, dtype=torch.float32)
    grid = torch.as_tensor(image_grid, device=device, dtype=torch.float32)
    elem_xz = torch.as_tensor(element_positions[:, [0, 2]], device=device, dtype=torch.float32)

    # Receive delay: same for every angle, computed once.
    rx_delay = torch.cdist(grid, elem_xz) / sound_speed  # (num_pixels, num_elements)

    elem_idx = torch.arange(num_elements, device=device).unsqueeze(0)  # (1, num_elements)
    compound = torch.zeros(num_pixels, device=device, dtype=torch.float32)

    x = grid[:, 0]
    z = grid[:, 1]

    for tx in range(num_tx):
        angle = float(angles[tx])
        t0 = float(initial_times[tx])

        tx_delay = (x * np.sin(angle) + z * np.cos(angle)) / sound_speed  # (num_pixels,)
        total_delay = tx_delay.unsqueeze(1) + rx_delay  # (num_pixels, num_elements)
        delay_samples = torch.round((total_delay - t0) * sampling_freq).long()

        valid = (delay_samples >= 0) & (delay_samples < num_samples)
        delay_clipped = delay_samples.clamp(0, num_samples - 1)

        gathered = rf[tx][elem_idx.expand(num_pixels, -1), delay_clipped]  # (num_pixels, num_elements)
        gathered = torch.where(valid, gathered, torch.zeros_like(gathered))
        compound += gathered.sum(dim=1)

    return compound.cpu().numpy()


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA not available — check your torch install"

    data = load_all_angles(PATH)
    grid, (n_depth, n_lateral) = make_image_grid(
        data["element_positions"], data["sampling_freq"],
        data["sound_speed"], data["rf_data"].shape[2],
    )

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Compounding {data['rf_data'].shape[0]} angles across {grid.shape[0]} pixels on GPU...")

    torch.cuda.synchronize()
    start = time.perf_counter()

    output = compound_das_gpu(
        data["rf_data"], data["element_positions"], grid,
        data["angles"], data["initial_times"],
        data["sampling_freq"], data["sound_speed"],
    )

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"Done in {elapsed*1000:.1f} ms (GPU, all 75 angles)")

    image = output.reshape(n_depth, n_lateral)
    print("Output image shape:", image.shape)
    print("Output range:", image.min(), image.max())

    np.save("results/compound_75_gpu_image.npy", image)
    print("Saved results/compound_75_gpu_image.npy")
