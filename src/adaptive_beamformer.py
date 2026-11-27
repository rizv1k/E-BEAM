"""
Phase 3: Energy/precision-adaptive core.

Wraps the Phase 2 beamformer in a policy that selects precision (and later,
other knobs like decimation or angle subsampling) based on a power budget.
Includes an "adaptive OFF" mode for ablation, per the guide's own advice:
build this in from the start rather than retrofitting it later.

Also includes real NVML power measurement per run, since we confirmed
nvmlDeviceGetPowerUsage actually works on this machine (not all laptop
GPUs support this -- lucky case here).
"""

import csv
import threading
import time

import hdf5plugin  # noqa: F401
import h5py
import numpy as np
import pynvml
import torch

from das_beamform_gpu_fp16 import (
    PATH, load_all_angles, make_image_grid, compound_das_gpu,
)


class PowerMonitor:
    """Polls NVML power draw on a background thread WHILE a run executes,
    rather than a single snapshot taken after the run finishes. Power draw
    fluctuates fast enough (tens of ms) that a single post-hoc reading is
    not representative -- this was confirmed empirically: two supposedly
    identical fp32 configs showed a ~10W discrepancy under single-sample
    measurement. Continuous polling averages that noise out."""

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

    def sample_count(self):
        return len(self.samples)

    def shutdown(self):
        pynvml.nvmlShutdown()


class AdaptivePolicy:
    """Picks a config based on a power budget: precision AND angle count
    (how many of the 75 transmit angles to compound). Tighter budgets drop
    both -- fewer angles means less compounding, trading image quality for
    speed/power. This is a simple threshold policy; the piece to make more
    sophisticated later (e.g. per-region budget, quality-target-driven)."""

    def select_config(self, power_budget=None):
        if power_budget is None or power_budget >= 55:
            return {"precision": "fp32", "num_angles": 75}
        elif power_budget >= 40:
            return {"precision": "fp16", "num_angles": 75}
        elif power_budget >= 25:
            return {"precision": "fp16", "num_angles": 38}
        else:
            return {"precision": "fp16", "num_angles": 19}


class AdaptiveBeamformer:
    def __init__(self, data, grid, policy, adaptive=True):
        self.data = data
        self.grid = grid
        self.policy = policy
        self.adaptive = adaptive  # False = ablation mode, always full fp32/75-angle

    def run(self, power_budget=None):
        num_tx_total = self.data["rf_data"].shape[0]

        if self.adaptive:
            config = self.policy.select_config(power_budget)
        else:
            config = {"precision": "fp32", "num_angles": num_tx_total}  # adaptive OFF baseline

        # Evenly-spaced subsampling of transmit angles (not just the first N,
        # which would bias toward one side of the angular aperture)
        n = config["num_angles"]
        angle_indices = np.linspace(0, num_tx_total - 1, n).round().astype(int)
        angle_indices = np.unique(angle_indices)  # dedupe if n is close to num_tx_total

        output = compound_das_gpu(
            self.data["rf_data"], self.data["element_positions"], self.grid,
            self.data["angles"], self.data["initial_times"],
            self.data["sampling_freq"], self.data["sound_speed"],
            precision=config["precision"],
            angle_indices=angle_indices,
        )
        return output, config


def run_and_measure(beamformer, power_budget, monitor, n_repeats=3):
    """Runs the beamformer n_repeats times with continuous power polling
    active throughout all repeats combined, and returns median latency +
    mean power. Repeats guard against thermal/clock variance (mobile GPU
    caveat from earlier in the project)."""
    latencies = []
    output = None
    config = None

    monitor.start()
    for _ in range(n_repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        output, config = beamformer.run(power_budget=power_budget)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - start) * 1000)
    monitor.stop()

    return output, config, float(np.median(latencies)), monitor.mean_power_w(), monitor.sample_count()


if __name__ == "__main__":
    assert torch.cuda.is_available()

    print("Loading data...")
    data = load_all_angles(PATH)
    grid, (n_depth, n_lateral) = make_image_grid(
        data["element_positions"], data["sampling_freq"],
        data["sound_speed"], data["rf_data"].shape[2],
    )

    monitor = PowerMonitor()
    policy = AdaptivePolicy()

    # Warm-up: the GPU idles at a low power state and takes a few hundred ms
    # to ramp clocks up once work starts. Without this, the first config in
    # the sweep absorbs that ramp-up cost and looks both slower AND lower-
    # power than it actually is (confirmed empirically: first run showed
    # 386ms/31W vs 353ms/63W for the identical config run later).
    print("Warming up GPU...")
    warmup_beamformer = AdaptiveBeamformer(data, grid, policy, adaptive=False)
    for _ in range(2):
        torch.cuda.synchronize()
        warmup_beamformer.run(power_budget=None)
        torch.cuda.synchronize()
    print("Warm-up done.\n")

    power_budgets = [None, 50, 35, 20, 10]  # None = unconstrained (fp32, all angles)

    rows = []
    reference_image = None  # full fp32, all-angle output -- our quality baseline

    for adaptive in [True, False]:
        label = "adaptive" if adaptive else "adaptive_OFF"
        beamformer = AdaptiveBeamformer(data, grid, policy, adaptive=adaptive)

        budgets_to_test = power_budgets if adaptive else [None]
        for budget in budgets_to_test:
            output, config, latency_ms, power_w, n_samples = run_and_measure(
                beamformer, budget, monitor,
            )
            image = output.reshape(n_depth, n_lateral)

            if reference_image is None:
                reference_image = image  # first run (unconstrained, adaptive) is the reference
                quality = 1.0
            else:
                quality = float(np.corrcoef(reference_image.ravel(), image.ravel())[0, 1])

            print(f"[{label}] budget={budget} -> precision={config['precision']}, "
                  f"angles={config['num_angles']} | {latency_ms:.1f} ms | "
                  f"{power_w:.2f} W | quality (corr vs ref)={quality:.4f}  "
                  f"(n={n_samples} power samples)")

            rows.append({
                "mode": label,
                "power_budget": budget,
                "precision": config["precision"],
                "num_angles": config["num_angles"],
                "latency_ms": latency_ms,
                "power_w": power_w,
                "quality_corr": quality,
            })

            fname = f"results/sweep_{label}_budget{budget}_{config['precision']}_n{config['num_angles']}.npy"
            np.save(fname, image)

    with open("results/sweep_log.csv", "w", newline="") as f:
        fieldnames = ["mode", "power_budget", "precision", "num_angles",
                      "latency_ms", "power_w", "quality_corr"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved results/sweep_log.csv")
    monitor.shutdown()