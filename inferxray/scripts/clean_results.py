"""Delete everything in results/ except .gitkeep (works on Windows, Linux, macOS): python -m scripts.clean_results"""
import os
d = "results"
n = 0
for name in os.listdir(d):
    path = os.path.join(d, name)
    if name != ".gitkeep" and os.path.isfile(path):
        os.remove(path); n += 1
print(f"removed {n} file(s) from {d}/")
