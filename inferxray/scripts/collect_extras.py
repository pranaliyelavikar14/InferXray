"""Fetch the memory breakdown and one torch.profiler deep dive from a running server.
Usage: python -m scripts.collect_extras [--url http://localhost:8000]"""
import argparse, json
import httpx

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
a = p.parse_args()
try:
    mem = httpx.get(a.url + "/memory", timeout=60).json()
    json.dump(mem, open("results/memory.json", "w"), indent=2)
    print("saved results/memory.json")
except Exception as e:
    print("memory breakdown failed:", e)
try:
    r = httpx.post(a.url + "/profile", json={"prompt": "The quick brown fox jumps over the lazy dog. " * 8,
                                              "max_new_tokens": 8}, timeout=900).json()
    open("results/profile_top_ops.txt", "w").write(r["top_ops"])
    print("saved results/profile_top_ops.txt and", r["chrome_trace"])
except Exception as e:
    print("profile failed:", e)
