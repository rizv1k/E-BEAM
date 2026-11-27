"""
Phase 2 (extended): fp16 support and corrected PICMUS plane-wave timing.

Adds a `precision` argument ("fp32" or "fp16") to the compounding function.
This isn't just a speed optimization -- it's the building block Phase 3
needs: the adaptive core will pick a precision (among other settings) per
frame/region based on a policy. Having a working, correctness-checked fp16
path now means Phase 3 is a small wrapper around this, not a rewrite.
"""

import time

import hdf5plugin  # noqa: F401
import h5py
import numpy as np
import torch

PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"


def load_all_angles(path):
    with h5py.File(path, "r") as f:
        scan = f["tracks/track_0/scan"]
        polar_angles = scan["polar_angles"][:]
        initial_times = scan["initial_times"][:]
        t0_delays = scan["t0_delays"][:]
        sampling_freq = float(scan["sampling_frequency"][()])
        sound_speed = float(scan["sound_speed"][()])
        raw = f["tracks/track_0/data/raw_data"][0, :, :, :, 0]
        rf_data = np.transpose(raw, (0, 2, 1))
        element_positions = f["probe/probe_geometry"][:]
    return {
        "rf_data": rf_data, "element_positions": element_positions,
        "angles": polar_angles, "initial_times": initial_times,
        "t0_delays": t0_delays,
        "sampling_freq": sampling_freq, "sound_speed": sound_speed,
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
                      device="cuda", precision="fp32", angle_indices=None,
                      t0_delays=None):
    """Delay-and-sum beamforming with PICMUS/Zea plane-wave timing metadata.

    The steering angle is retained as metadata, but the transmit timing used for
    sampling is reconstructed from the per-element ``t0_delays`` stored in the
    Zea file. For a plane wave, Zea computes the transmit wavefront arrival as
    the minimum over elements of ``rx_delay + t0_delay`` and then subtracts the
    per-transmit ``initial_time`` offset.

    Nearest-neighbor sample selection and FP32 accumulation are retained to match
    the E-BEAM experimental pipeline.

    precision: "fp32" or "fp16". The RF data path uses the selected precision;
               geometry, delay calculation, indexing, and accumulation remain in
               FP32/int32 as appropriate.
    angle_indices: optional transmit indices to compound.
    t0_delays: per-transmit, per-element plane-wave fire delays in seconds, shape
               (n_tx, n_el). Required for the corrected timing path.
    """
    num_tx_total, num_elements, num_samples = rf_data.shape
    num_pixels = image_grid.shape[0]
    if angle_indices is None:
        angle_indices = np.arange(num_tx_total)
    if t0_delays is None:
        raise ValueError("t0_delays is required for the corrected plane-wave timing path")

    t0_delays = np.asarray(t0_delays, dtype=np.float32)
    initial_times = np.asarray(initial_times, dtype=np.float32)
    if t0_delays.shape != (num_tx_total, num_elements):
        raise ValueError(
            f"Expected t0_delays shape {(num_tx_total, num_elements)}, "
            f"got {t0_delays.shape}"
        )

    data_dtype = torch.float16 if precision == "fp16" else torch.float32
    rf = torch.as_tensor(rf_data, device=device, dtype=data_dtype)
    grid = torch.as_tensor(image_grid, device=device, dtype=torch.float32)
    elem_xz = torch.as_tensor(element_positions[:, [0, 2]], device=device, dtype=torch.float32)

    # Receive travel time from each receive element to every image pixel.
    rx_delay = torch.cdist(grid, elem_xz) / sound_speed

    elem_idx = torch.arange(num_elements, device=device).unsqueeze(0)
    compound = torch.zeros(num_pixels, device=device, dtype=torch.float32)

    for tx in angle_indices:
        # Zea/PICMUS plane-wave transmit timing:
        #   wavefront_arrival_i(x) = t0_delay_i + rx_delay_i(x)
        #   tx_delay(x) = min_i wavefront_arrival_i(x) - initial_time_tx
        # This uses the stored per-element transmit firing pattern rather than
        # approximating the transmit leg by x*sin(theta)+z*cos(theta)/c.
        t0_tx = torch.as_tensor(t0_delays[tx], device=device, dtype=torch.float32)
        t0_initial = float(initial_times[tx])
        tx_arrivals = rx_delay + t0_tx.unsqueeze(0)
        tx_delay = torch.max(tx_arrivals, dim=1).values - t0_initial

        total_delay = tx_delay.unsqueeze(1) + rx_delay
        delay_samples = torch.round(total_delay * sampling_freq).long()

        valid = (delay_samples >= 0) & (delay_samples < num_samples)
        delay_clipped = delay_samples.clamp(0, num_samples - 1)

        gathered = rf[tx][elem_idx.expand(num_pixels, -1), delay_clipped]
        gathered = torch.where(valid, gathered, torch.zeros_like(gathered))
        compound += gathered.sum(dim=1).float()

    compound = compound / len(angle_indices)
    return compound.cpu().numpy()


def run_and_benchmark(precision, data, grid):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()

    output = compound_das_gpu(
        data["rf_data"], data["element_positions"], grid,
        data["angles"], data["initial_times"],
        data["sampling_freq"], data["sound_speed"],
        precision=precision, t0_delays=data["t0_delays"],
    )

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000
    peak_mem_mb = torch.cuda.max_memory_allocated() / 1e6

    return output, elapsed_ms, peak_mem_mb


if __name__ == "__main__":
    assert torch.cuda.is_available()

    data = load_all_angles(PATH)
    grid, (n_depth, n_lateral) = make_image_grid(
        data["element_positions"], data["sampling_freq"],
        data["sound_speed"], data["rf_data"].shape[2],
    )

    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    for precision in ["fp32", "fp16"]:
        output, elapsed_ms, peak_mem_mb = run_and_benchmark(precision, data, grid)
        image = output.reshape(n_depth, n_lateral)
        print(f"[{precision}] {elapsed_ms:.1f} ms | peak VRAM: {peak_mem_mb:.1f} MB | "
              f"range: {image.min():.2f} to {image.max():.2f}")
        np.save(f"results/compound_75_gpu_{precision}_image.npy", image)

    # Quick correctness check: fp16 output should be close to fp32
    fp32_img = np.load("results/compound_75_gpu_fp32_image.npy")
    fp16_img = np.load("results/compound_75_gpu_fp16_image.npy")
    corr = np.corrcoef(fp32_img.ravel(), fp16_img.ravel())[0, 1]
    print(f"\nfp32 vs fp16 correlation: {corr:.6f}")