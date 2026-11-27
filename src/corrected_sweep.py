"""
Corrected sweep addressing the friend's A1-A6 issues:

A1: Power doesn't follow "budget" -- reframed as energy-per-frame (J),
    computed from measured power x latency, not claimed as closed-loop
    control. Config labels below are names, not enforced power targets.
A2: Five angle tiers (75/56/38/19/10) plus a separate fp32
    repeatability/control run at 75 angles. The control is intentionally
    a duplicate configuration, used only to check run-to-run variability.
A3: Reference vs ablation mismatch -- every (config, repeat) pair is
    randomly interleaved across the WHOLE sweep (not run block-by-block),
    with a cooldown pause and GPU temperature logged before/after each
    individual run. This should average out thermal drift instead of
    letting it correlate with run order.
A4: Raw amplitude images -- Hilbert envelope + ~60dB log compression
    applied before any visual comparison or quality metric.
A5: Angle subsets are evenly-spaced (np.linspace), already documented.
A6: SSIM + PSNR added (computed on the log-compressed envelope, which
    is what actually matters perceptually). CNR/FWHM need the
    contrast_speckle dataset and explicit point-target localization
    respectively -- flagged as a separate follow-up, not done here.

Requires: pip install scikit-image (scipy, torch, h5py, hdf5plugin,
pynvml/nvidia-ml-py already installed from earlier steps)
"""

import csv
import random
import threading
import time

import hdf5plugin  # noqa: F401
import h5py
import numpy as np
import pynvml
import torch
from scipy.signal import hilbert
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"

# ---------------------------------------------------------------------------
# Data loading / beamforming with the same corrected plane-wave timing as das_beamform_gpu_fp16.py
# ---------------------------------------------------------------------------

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
    print(f"Loaded: sampling_freq={sampling_freq:.0f} Hz, "
          f"sound_speed={sound_speed:.1f} m/s, "
          f"{len(polar_angles)} angles, {element_positions.shape[0]} elements")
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
    """Beamform using the Zea/PICMUS per-element plane-wave firing delays."""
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
    rx_delay = torch.cdist(grid, elem_xz) / sound_speed

    elem_idx = torch.arange(num_elements, device=device).unsqueeze(0)
    compound = torch.zeros(num_pixels, device=device, dtype=torch.float32)

    for tx in angle_indices:
        t0_tx = torch.as_tensor(t0_delays[tx], device=device, dtype=torch.float32)
        t0_initial = float(initial_times[tx])

        # Plane-wave wavefront arrival from the stored transmit firing pattern (last arrival for the forward imaging region).
        # This is the Zea delay convention for plane-wave data.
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


# ---------------------------------------------------------------------------
# A4: Envelope detection + log compression
# ---------------------------------------------------------------------------

def to_bmode_db(image, dynamic_range_db=60):
    """Hilbert envelope along depth (axis=0) per lateral line, then log
    compression. This is the actual standard B-mode pipeline -- raw
    RF-summed amplitude (what we had before) is not what should be
    visually or quantitatively compared."""
    analytic = hilbert(image, axis=0)
    envelope = np.abs(analytic)
    envelope_db = 20 * np.log10(envelope / (envelope.max() + 1e-12) + 1e-12)
    envelope_db = np.clip(envelope_db, -dynamic_range_db, 0)
    return envelope_db


# ---------------------------------------------------------------------------
# Power + temperature monitoring
# ---------------------------------------------------------------------------

class PowerMonitor:
    def __init__(self, device_index=0, poll_interval_s=0.02):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        self.poll_interval_s = poll_interval_s
        self.samples = []
        self._stop_flag = threading.Event()
        self._thread = None

    def _poll_loop(self):
        while not self._stop_flag.is_set():
            mw = pynvml.nvmlDeviceGetPowerUsage(self.handle)
            self.samples.append(mw / 1000.0)
            time.sleep(self.poll_interval_s)

    def start(self):
        self.samples = []
        self._stop_flag.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_flag.set()
        if self._thread is not None:
            self._thread.join()

    def mean_power_w(self):
        return float(np.mean(self.samples)) if self.samples else float("nan")

    def temperature_c(self):
        return pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)

    def shutdown(self):
        pynvml.nvmlShutdown()


# ---------------------------------------------------------------------------
# A2: Five distinct angle tiers plus a separate fp32 repeatability control
# ---------------------------------------------------------------------------

CONFIGS = {
    "fp32_n75_reference": {"precision": "fp32", "num_angles": 75},
    "fp32_n75_ablation":  {"precision": "fp32", "num_angles": 75},  # duplicate of reference, run separately to re-check A3
    "fp16_n75":           {"precision": "fp16", "num_angles": 75},
    "fp16_n56":           {"precision": "fp16", "num_angles": 56},
    "fp16_n38":           {"precision": "fp16", "num_angles": 38},
    "fp16_n19":           {"precision": "fp16", "num_angles": 19},
    "fp16_n10":           {"precision": "fp16", "num_angles": 10},
}

N_REPEATS = 8          # per config
COOLDOWN_S = 1.5        # pause between every individual run
N_WARMUP = 3


def run_single(data, grid, image_shape, config, monitor):
    num_tx_total = data["rf_data"].shape[0]
    n = config["num_angles"]
    angle_indices = np.unique(np.linspace(0, num_tx_total - 1, n).round().astype(int))

    temp_before = monitor.temperature_c()
    monitor.start()
    torch.cuda.synchronize()
    start = time.perf_counter()

    output = compound_das_gpu(
        data["rf_data"], data["element_positions"], grid,
        data["angles"], data["initial_times"],
        data["sampling_freq"], data["sound_speed"],
        precision=config["precision"], angle_indices=angle_indices,
        t0_delays=data["t0_delays"],
    )

    torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - start) * 1000
    monitor.stop()
    temp_after = monitor.temperature_c()
    power_w = monitor.mean_power_w()
    n_power_samples = len(monitor.samples)  # power window = exactly this run, no cooldown included

    image = output.reshape(image_shape)
    return image, latency_ms, power_w, temp_before, temp_after, n_power_samples


if __name__ == "__main__":
    assert torch.cuda.is_available()

    print("Loading data...")
    data = load_all_angles(PATH)
    grid, image_shape = make_image_grid(
        data["element_positions"], data["sampling_freq"],
        data["sound_speed"], data["rf_data"].shape[2],
    )

    monitor = PowerMonitor()

    print(f"\nWarming up ({N_WARMUP} runs)...")
    for _ in range(N_WARMUP):
        run_single(data, grid, image_shape, CONFIGS["fp32_n75_reference"], monitor)
    print("Warm-up done.\n")

    # A3: build the full (config, repeat) list and shuffle it so configs
    # are interleaved randomly across the whole sweep, not block-sequential.
    schedule = []
    for name in CONFIGS:
        schedule += [name] * N_REPEATS
    random.shuffle(schedule)

    print(f"Running {len(schedule)} total trials ({len(CONFIGS)} configs x {N_REPEATS} repeats, "
          f"randomized order, {COOLDOWN_S}s cooldown between each)...\n")

    results_by_config = {name: {"latency": [], "power": [], "temp": [], "n_samples": [], "image": None}
                          for name in CONFIGS}

    for i, name in enumerate(schedule):
        config = CONFIGS[name]
        image, latency_ms, power_w, temp_before, temp_after, n_power_samples = run_single(
            data, grid, image_shape, config, monitor,
        )
        results_by_config[name]["latency"].append(latency_ms)
        results_by_config[name]["power"].append(power_w)
        results_by_config[name]["temp"].append(temp_after)
        results_by_config[name]["n_samples"].append(n_power_samples)
        if results_by_config[name]["image"] is None:
            results_by_config[name]["image"] = image  # keep one representative image

        print(f"[{i+1}/{len(schedule)}] {name:20s} | {latency_ms:7.1f} ms | "
              f"{power_w:5.1f} W | temp {temp_before}->{temp_after} C | "
              f"{n_power_samples} power samples")

        time.sleep(COOLDOWN_S)

    monitor.shutdown()

    # A4 + A6: envelope detection, log compression, SSIM/PSNR vs reference
    print("\nComputing envelope-domain quality metrics...")
    reference_db = to_bmode_db(results_by_config["fp32_n75_reference"]["image"])

    rows = []
    for name, r in results_by_config.items():
        img_db = to_bmode_db(r["image"])
        ssim = structural_similarity(reference_db, img_db, data_range=60)
        psnr = peak_signal_noise_ratio(reference_db, img_db, data_range=60)

        median_latency = float(np.median(r["latency"]))
        std_latency = float(np.std(r["latency"]))
        mean_power = float(np.mean(r["power"]))
        std_power = float(np.std(r["power"]))
        mean_temp = float(np.mean(r["temp"]))
        mean_n_samples = float(np.mean(r["n_samples"]))
        energy_mj_per_frame = mean_power * (median_latency / 1000.0) * 1000  # mJ

        rows.append({
            "config": name,
            "precision": CONFIGS[name]["precision"],
            "num_angles": CONFIGS[name]["num_angles"],
            "median_latency_ms": median_latency,
            "std_latency_ms": std_latency,
            "mean_power_w": mean_power,
            "std_power_w": std_power,
            "mean_temp_c": mean_temp,
            "mean_power_samples_per_run": mean_n_samples,
            "energy_mJ_per_frame": energy_mj_per_frame,
            "ssim_vs_reference": ssim,
            "psnr_vs_reference_db": psnr,
        })

        np.save(f"results/corrected_{name}_envelope_db.npy", img_db)

        print(f"{name:20s} | latency={median_latency:7.1f}+/-{std_latency:5.1f} ms | "
              f"power={mean_power:5.1f}+/-{std_power:4.1f} W | "
              f"energy={energy_mj_per_frame:7.1f} mJ | SSIM={ssim:.4f} | PSNR={psnr:.2f} dB | "
              f"~{mean_n_samples:.0f} power samples/run")

    with open("results/corrected_sweep_log.csv", "w", newline="") as f:
        fieldnames = ["config", "precision", "num_angles", "median_latency_ms", "std_latency_ms",
                      "mean_power_w", "std_power_w", "mean_temp_c", "mean_power_samples_per_run",
                      "energy_mJ_per_frame", "ssim_vs_reference", "psnr_vs_reference_db"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved results/corrected_sweep_log.csv and per-config envelope images.")
    print("\nNOTE: CNR (needs contrast_speckle dataset) and FWHM (needs point-target")
    print("localization) are NOT included here -- separate follow-up per A6.")
