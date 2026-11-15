"""Overlay several sweeps (e.g. ours vs vllm) on one throughput-latency plot.
Usage: python -m experiments.compare results/sweep_ours.json results/sweep_vllm.json"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
for path in sys.argv[1:]:
    d = json.load(open(path))
    plt.plot([r["throughput_tok_s"] for r in d["rows"]], [r["e2e_p95_s"] for r in d["rows"]], "o-", label=d["label"])
plt.xlabel("throughput (tokens/s)"); plt.ylabel("p95 latency (s)"); plt.legend(); plt.title("Comparison")
plt.tight_layout(); plt.savefig("results/compare.png", dpi=150)
print("saved results/compare.png")
