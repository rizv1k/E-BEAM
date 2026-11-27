import torch
import pynvml
# --- CUDA / VRAM check --
print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0))
print("VRAM (GB):", torch.cuda.get_device_properties(0).total_memory / 1e9)
# --- NVML power telemetry check --
pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)
try:
    power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
    print("Power draw (W):", power_mw / 1000)
except pynvml.NVMLError as e:
    print("NVML POWER READ FAILED:", e)
pynvml.nvmlShutdown()