import numpy as np
import matplotlib.pyplot as plt

image = np.load("results/compound_75_image.npy")

# Log-compress for typical B-mode display (this is standard ultrasound practice)
envelope = np.abs(image)
envelope_db = 20 * np.log10(envelope / envelope.max() + 1e-6)

plt.figure(figsize=(6, 6))
plt.imshow(envelope_db, cmap="gray", vmin=-60, vmax=0, aspect="auto")
plt.colorbar(label="dB")
plt.title("Single-angle DAS (0 deg) — resolution_distorsion phantom")
plt.xlabel("Lateral (pixels)")
plt.ylabel("Depth (pixels)")
plt.savefig("results/single_angle_bmode.png", dpi=150)
print("Saved results/single_angle_bmode.png")
plt.show()