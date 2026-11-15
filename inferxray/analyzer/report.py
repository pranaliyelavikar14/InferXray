"""Builds a shareable report (results/report.md + stage_share.png) from a load-test run.
Also includes the memory breakdown and torch.profiler top operators if those files exist next to the run.
Usage: python -m analyzer.report results/run.jsonl --gpu-price 2.0 --sla 10"""
import argparse, json, os, platform, time
from analyzer.analyze import analyze, load


def env_info():
    info = {"python": platform.python_version(), "os": platform.platform(), "cpus": os.cpu_count()}
    try:
        import torch, transformers
        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        info["torch device here"] = ("cuda: " + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    return info


def chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["stage"] for r in rows][::-1]
    vals = [r["share_of_e2e"] * 100 for r in rows][::-1]
    plt.figure(figsize=(7, 3.5))
    plt.barh(names, vals)
    plt.xlabel("% of end-to-end latency")
    plt.title("Where request time goes")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def mb(x):
    return f"{x / 1e6:,.1f} MB"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--gpu-price", type=float, default=2.0)
    p.add_argument("--sla", type=float, default=10.0, help="latency SLA in seconds")
    p.add_argument("--out", default="results/report.md")
    a = p.parse_args()
    recs = load(a.path)
    if not recs:
        raise SystemExit("No successful requests in the file. Check results/server.log")
    res = analyze(recs, a.gpu_price, a.sla)
    rdir = os.path.dirname(a.out) or "."
    mem_path, prof_path = os.path.join(rdir, "memory.json"), os.path.join(rdir, "profile_top_ops.txt")
    mem = json.load(open(mem_path)) if os.path.exists(mem_path) else None
    L = ["# Latency and cost report", f"_Generated {time.strftime('%Y-%m-%d %H:%M')} from `{a.path}`_", ""]
    if mem and mem.get("backend") == "mock":
        L += ["> **WARNING: this run used the SIMULATED (mock) backend. These numbers are a pipeline test only and "
              "must not be reported as real results.**", ""]
    L += ["## Environment"] + [f"- {k}: {v}" for k, v in env_info().items()]
    L += ["", "## Summary",
          f"- Requests analysed: {res['requests']}",
          f"- End-to-end latency p50 / p95 / p99: {res['e2e_p50_s']:.2f} / {res['e2e_p95_s']:.2f} / {res['e2e_p99_s']:.2f} s",
          f"- Throughput: {res['throughput_tok_s']:.2f} tokens/s ({res['throughput_req_s']:.2f} requests/s)",
          f"- Goodput (requests within {a.sla:.0f}s SLA): {res['goodput_fraction']*100:.1f}%",
          f"- Cost: ${res['cost_per_1M_tokens_usd']:.2f} per 1M tokens, ${res['cost_per_1k_requests_usd']:.2f} per 1k requests "
          f"(assumed GPU price ${a.gpu_price}/hr)"]
    if res["has_stages"]:
        L += [f"- Time to first token p50 / p95 / p99: {res['ttft_p50_s']:.3f} / {res['ttft_p95_s']:.3f} / {res['ttft_p99_s']:.3f} s"]
        if res["per_token_p50_s"] is not None:
            L += [f"- Decode time per token p50 / p95: {res['per_token_p50_s']*1000:.1f} / {res['per_token_p95_s']*1000:.1f} ms"]
        L += [f"- Share of latency explained by named stages: {res['explained_share']*100:.1f}%",
              "", "## Stage breakdown (ranked)", "| Stage | Mean (s) | p95 (s) | Share |", "|---|---|---|---|"]
        for r in res["stages_ranked"]:
            L.append(f"| {r['stage']} | {r['mean_s']:.3f} | {r['p95_s']:.3f} | {r['share_of_e2e']*100:.1f}% |")
        L += ["", "## Top 3 bottlenecks and suggested actions"]
        for i, r in enumerate(res["stages_ranked"][:3], 1):
            L.append(f"{i}. **{r['stage']}** ({r['share_of_e2e']*100:.1f}%): {r['advice']}")
        png = os.path.join(rdir, "stage_share.png")
        chart(res["stages_ranked"], png)
        L += ["", "![stage share](stage_share.png)"]
    else:
        L += ["", "_No per-stage timings in this run (external server), only end-to-end numbers._"]
    if mem and mem.get("backend") == "hf":
        L += ["", "## Memory breakdown", f"- Model: {mem['model']} on {mem['device']} ({mem['dtype']})",
              f"- Weights: {mb(mem['weights_bytes'])}",
              f"- KV cache: {mem['kv_bytes_per_token']:,} bytes/token = {mb(mem['kv_bytes_per_1k_tokens'])} per 1k tokens "
              "(formula: 2 x layers x kv_heads x head_dim x bytes per value)",
              f"- Process memory now / peak: {mb(mem['process_rss_bytes'])} / {mb(mem['peak_rss_bytes'])}"]
        if "cuda_max_allocated_bytes" in mem:
            L.append(f"- GPU memory allocated / peak allocated / reserved: {mb(mem['cuda_allocated_bytes'])} / "
                     f"{mb(mem['cuda_max_allocated_bytes'])} / {mb(mem['cuda_reserved_bytes'])}")
    if os.path.exists(prof_path):
        L += ["", "## torch.profiler deep dive (one request, top operators)", "```", open(prof_path).read().rstrip(), "```",
              "Chrome trace saved as `trace.json` (open in chrome://tracing or ui.perfetto.dev)."]
    L += ["", "_Note: results from a CPU-only machine are CPU numbers, not GPU numbers._"]
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
