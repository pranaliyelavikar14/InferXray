"""Load sweep: several request rates -> throughput-latency curve (results/sweep_<label>.json/.png).
Use --url with --api openai --model NAME to measure an external vLLM server for comparison.
Usage: python -m experiments.sweep --rps 0.1 0.2 0.4 --duration 40 --max-new 8 [--label ours]"""
import argparse, contextlib, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyzer.analyze import analyze, load
from experiments.common import run_load, server


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rps", type=float, nargs="+", required=True)
    p.add_argument("--duration", type=int, default=40)
    p.add_argument("--max-new", type=int, default=8)
    p.add_argument("--mix", default="mixed")
    p.add_argument("--label", default="ours")
    p.add_argument("--sla", type=float, default=10.0)
    p.add_argument("--gpu-price", type=float, default=2.0)
    p.add_argument("--url", default="", help="existing server URL; if empty we start our own")
    p.add_argument("--api", default="native", choices=["native", "openai"])
    p.add_argument("--model", default="")
    a = p.parse_args()
    ctx = contextlib.nullcontext(a.url) if a.url else server(f"sweep_{a.label}", {"MAX_CONCURRENCY": os.getenv("MAX_CONCURRENCY", "4")})
    rows = []
    with ctx as url:
        for rps in a.rps:
            out = f"results/sweep_{a.label}_{rps}.jsonl"
            run_load(url, rps, a.duration, a.max_new, out, a.api, a.model, a.mix)
            r = analyze(load(out), a.gpu_price, a.sla)
            rows.append({"rps": rps, "requests": r["requests"], "throughput_tok_s": r["throughput_tok_s"],
                         "e2e_p50_s": r["e2e_p50_s"], "e2e_p95_s": r["e2e_p95_s"], "e2e_p99_s": r["e2e_p99_s"],
                         "ttft_p95_s": r.get("ttft_p95_s"), "goodput": r["goodput_fraction"],
                         "cost_per_1M_tokens_usd": r["cost_per_1M_tokens_usd"], "top_stage": (r["top3"] or [None])[0]})
            print(rows[-1])
    json.dump({"label": a.label, "rows": rows}, open(f"results/sweep_{a.label}.json", "w"), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot([r["throughput_tok_s"] for r in rows], [r["e2e_p95_s"] for r in rows], "o-")
    ax[0].set_xlabel("throughput (tokens/s)"); ax[0].set_ylabel("p95 latency (s)"); ax[0].set_title("Throughput-latency curve")
    ax[1].plot([r["rps"] for r in rows], [r["goodput"] * 100 for r in rows], "o-")
    ax[1].set_xlabel("offered load (requests/s)"); ax[1].set_ylabel("goodput (% within SLA)"); ax[1].set_title("Goodput")
    plt.tight_layout(); plt.savefig(f"results/sweep_{a.label}.png", dpi=150)
    print(f"saved results/sweep_{a.label}.json and .png")


if __name__ == "__main__":
    main()
