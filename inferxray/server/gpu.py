"""GPU metrics poller. It monitors the GPU that the model really runs on (not always GPU 0) and stops cleanly."""
import os


def resolve_nvml_target(gpu_index, visible_devices=None):
    """Maps a PyTorch CUDA index (which honours CUDA_VISIBLE_DEVICES) to an NVML handle lookup.
    Returns ("index", n) or ("uuid", "GPU-..."). Note: NVML numbers GPUs in PCI-bus order; if you changed
    CUDA_DEVICE_ORDER away from PCI_BUS_ID on a machine with different GPU models, set CUDA_DEVICE_ORDER=PCI_BUS_ID."""
    if visible_devices is None:
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    tokens = [t.strip() for t in (visible_devices or "").split(",") if t.strip()]
    if not tokens or gpu_index >= len(tokens):
        return ("index", gpu_index)
    tok = tokens[gpu_index]
    return ("index", int(tok)) if tok.isdigit() else ("uuid", tok)


def run_poller(stop, gpu_index, util, mem, power, interval=1.0, nvml=None):
    """Polls NVML until `stop` (a threading.Event) is set. Does nothing when the backend does not use a GPU
    (CPU / mock) or NVML is unavailable, so the gauges stay empty instead of showing an unrelated GPU.
    Returns a short status string (useful for tests and logs)."""
    if gpu_index is None:
        return "no-gpu-backend"
    try:
        if nvml is None:
            import pynvml as nvml
        nvml.nvmlInit()
    except Exception:
        return "nvml-unavailable"
    try:
        kind, target = resolve_nvml_target(gpu_index)
        handle = nvml.nvmlDeviceGetHandleByUUID(target) if kind == "uuid" else nvml.nvmlDeviceGetHandleByIndex(target)
    except Exception:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass
        return "no-such-device"
    try:
        while True:
            try:
                util.set(nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
                mem.set(nvml.nvmlDeviceGetMemoryInfo(handle).used)
                power.set(nvml.nvmlDeviceGetPowerUsage(handle) / 1000)
            except Exception:
                pass
            if stop.wait(interval):
                break
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass
    return "stopped"
