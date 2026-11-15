"""Quick environment check before running: python -m scripts.check_env"""
import platform, shutil, sys
import psutil

print("python      :", sys.version.split()[0])
print("os          :", platform.platform())
print("cpus        :", psutil.cpu_count())
print(f"ram         : {psutil.virtual_memory().total/1e9:.1f} GB total, {psutil.virtual_memory().available/1e9:.1f} GB free")
print(f"swap        : {psutil.swap_memory().total/1e9:.1f} GB")
print(f"disk free   : {shutil.disk_usage('.').free/1e9:.1f} GB")
try:
    import torch
    print("torch       :", torch.__version__, "| cuda:", torch.cuda.is_available(),
          ("| " + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "")
except Exception as e:
    print("torch       : not installed (", type(e).__name__, ") - mock backend still works")
try:
    import transformers
    print("transformers:", transformers.__version__)
except Exception:
    print("transformers: not installed")
if psutil.virtual_memory().available / 1e9 < 2.5:
    print("WARNING: under 2.5 GB free RAM. The real model may get killed; add swap or RAM, or use BACKEND=mock for tests.")
if not (shutil.which("nvidia-smi")):
    print("NOTE: no NVIDIA GPU found -> results will be CPU numbers; say so in the report.")
