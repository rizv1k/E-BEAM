import hdf5plugin  # noqa: F401
import h5py
import numpy as np

PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"

with h5py.File(PATH, "r") as f:
    scan = f["tracks/track_0/scan"]
    probe = f["probe"]

    center_freq = float(probe["probe_center_frequency"][()])
    sampling_freq = float(scan["sampling_frequency"][()])
    sound_speed = float(scan["sound_speed"][()])
    polar_angles = scan["polar_angles"][:]
    element_positions = probe["probe_geometry"][:]
    num_samples = f["tracks/track_0/data/raw_data"].shape[2]

x_min, x_max = element_positions[:, 0].min(), element_positions[:, 0].max()
aperture_mm = (x_max - x_min) * 1000
pitch_mm = (x_max - x_min) / (element_positions.shape[0] - 1) * 1000

max_depth_m = (num_samples / sampling_freq) * sound_speed / 2
n_grid = 256
lateral_spacing_mm = aperture_mm / (n_grid - 1)
axial_spacing_mm = (max_depth_m * 1000 - 2.0) / (n_grid - 1)

print(f"Center frequency:      {center_freq/1e6:.2f} MHz")
print(f"Sampling frequency:    {sampling_freq/1e6:.2f} MHz")
print(f"Sound speed:           {sound_speed:.1f} m/s")
print(f"Angle range:           {np.degrees(polar_angles.min()):.2f} to {np.degrees(polar_angles.max()):.2f} degrees ({len(polar_angles)} angles)")
print(f"Probe aperture:        {aperture_mm:.2f} mm")
print(f"Element pitch:         {pitch_mm:.4f} mm")
print(f"Max imaging depth:     {max_depth_m*1000:.2f} mm")
print(f"Image grid:            {n_grid}x{n_grid} px")
print(f"Lateral pixel spacing: {lateral_spacing_mm:.4f} mm")
print(f"Axial pixel spacing:   {axial_spacing_mm:.4f} mm")
