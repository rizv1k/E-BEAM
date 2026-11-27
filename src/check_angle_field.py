import hdf5plugin  # noqa: F401
import h5py
import numpy as np

PATH = "data/picmus/database/simulation/resolution_distorsion/resolution_distorsion_simu_dataset_rf/resolution_distorsion_simu_dataset_rf.hdf5"

with h5py.File(PATH, "r") as f:
    scan = f["tracks/track_0/scan"]
    azimuth = scan["azimuth_angles"][:]
    polar = scan["polar_angles"][:]
    t0_delays = scan["t0_delays"][:]  # (75, 128)

print("azimuth_angles (degrees):")
print(np.degrees(azimuth))
print()
print("polar_angles (degrees):")
print(np.degrees(polar))
print()
print("azimuth range:", np.degrees(azimuth.min()), "to", np.degrees(azimuth.max()))
print("polar range:   ", np.degrees(polar.min()), "to", np.degrees(polar.max()))
print()
# t0_delays should vary systematically across elements for a steered plane wave
# (linear ramp across the 128 elements) -- check a early, middle, late angle index
for idx in [0, 37, 74]:
    print(f"t0_delays[{idx}] first 5 elements:", t0_delays[idx, :5])
    print(f"t0_delays[{idx}] last 5 elements: ", t0_delays[idx, -5:])
