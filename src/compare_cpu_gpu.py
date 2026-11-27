import numpy as np

cpu = np.load("results/compound_75_image.npy")
gpu = np.load("results/compound_75_gpu_image.npy")

diff = cpu - gpu
value_range = cpu.max() - cpu.min()

print("Value range (CPU):", value_range)
print("Max abs difference:", np.abs(diff).max())
print("Mean abs difference:", np.abs(diff).mean())
print("Max diff as % of range:", 100 * np.abs(diff).max() / value_range)

correlation = np.corrcoef(cpu.ravel(), gpu.ravel())[0, 1]
print("Correlation:", correlation)