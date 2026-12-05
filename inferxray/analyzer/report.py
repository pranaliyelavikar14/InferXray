"""Builds a shareable report (results/report.md + stage_share.png) from a load-test run.
Handles empty / malformed / failed runs without crashing. Memory + profiler files are used only if they were
produced AFTER this run's load test (never stale files from an earlier run).
Safe output: report and chart are written atomically. A run with NO successful requests is written to
`<out>.failed.md` (for example results/report.failed.md) and never replaces a previous valid report.
Supplementary files (meta / memory / status JSON) are validated before use: wrong types are ignored, never a crash.
Exit code: 0 = report with results, 2 = no successful requests (failure report written).
Usage: python -m analyzer.report results/run.jsonl --gpu-price 2.0 --sla 10"""
import argparse, datetime, math, os, platform, posixpath, sys
from analyzer.analyze import analyze, load_run
from analyzer.fileio import atomic_path, atomic_write_text, read_json_dict


def env_info():
    info = {"python": platform.python_version(), "os": platform.platform(), "cpus": os.cpu_count()}
    try:
        import torch, transformers
        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        info["torch device on this machine"] = ("cuda: " + torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"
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


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def mb(x):
    return f"{x / 1e6:,.1f} MB" if _num(x) else "unavailable"


def txt(x, default="not recorded"):
    """Safe text for any JSON value (None / wrong type never crashes the report)."""
    return default if x is None or isinstance(x, (dict, list)) else str(x)


def sub(d, key):
    """d[key] if it is an object, else an empty dict."""
    v = d.get(key) if isinstance(d, dict) else None
    return v if isinstance(v, dict) else {}


def fresh_json(path, run_mtime):
    """Returns the parsed JSON OBJECT only if the file exists, is valid, is a JSON object and was written after
    the load test finished. Anything else (missing, stale, broken, a list, a string...) gives None."""
    try:
        if os.path.exists(path) and os.path.getmtime(path) >= run_mtime:
            return read_json_dict(path)
    except OSError:
        pass
    return None


def failed_path(out):
    """results/report.md -> results/report.failed.md"""
    root, ext = os.path.splitext(out)
    return root + ".failed" + (ext or ".md")


def read_text_safe(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--gpu-price", type=float, default=2.0, help="ASSUMED GPU price in USD per hour")
    p.add_argument("--sla", type=float, default=10.0, help="latency SLA in seconds")
    p.add_argument("--out", default="results/report.md")
    p.add_argument("--source-name", default="", help="name to show as the data source (default: the input path)")
    a = p.parse_args(argv)
    if not _num(a.gpu_price) or a.gpu_price < 0:
        p.error("--gpu-price must be a number >= 0")
    if not _num(a.sla) or a.sla <= 0:
        p.error("--sla must be a number > 0")
    try:
        run = load_run(a.path)
    except (OSError, ValueError) as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 1
    rdir = os.path.dirname(a.out) or "."
    os.makedirs(rdir, exist_ok=True)
    run_mtime = os.path.getmtime(a.path)
    meta = fresh_json(os.path.splitext(a.path)[0] + ".meta.json", run_mtime - 2) or {}
    server = sub(meta, "server")
    mem = fresh_json(os.path.join(rdir, "memory.json"), run_mtime)
    status = fresh_json(os.path.join(rdir, "collect_status.json"), run_mtime)
    prof_path = os.path.join(rdir, "profile_top_ops.txt")
    prof_ok = os.path.exists(prof_path) and os.path.getmtime(prof_path) >= run_mtime
    is_mock = server.get("backend") == "mock" or (mem or {}).get("backend") == "mock"

    L = ["# Latency and cost report",
         f"_Generated {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')} from `{a.source_name or a.path}`_", ""]
    if is_mock:
        L += ["> **WARNING: SIMULATED (mock) backend.** Tokens, latency and any GPU/memory values below come from a fake "
              "model that only sleeps. They are a pipeline test and are NOT real LLM or GPU benchmark results. "
              "Do not compare them with real HF/PyTorch results.", ""]
    if run["failed"]:
        L += [f"> **{run['failed']} of {run['total']} requests FAILED** ({run['failed'] / run['total'] * 100:.1f}%). "
              "Latency numbers below cover successful requests only."] + \
             [f"> - {n}x: `{msg}`" for msg, n in run["top_errors"]] + [""]
    if run["malformed"]:
        L += [f"> {run['malformed']} malformed line(s) in the input file were skipped.", ""]

    L += ["## Benchmark configuration"]
    cfg = [("Backend", server.get("backend")), ("Model", server.get("model") or meta.get("model_arg")),
           ("Device", server.get("device")), ("Server max concurrency", server.get("max_concurrency")),
           ("Workload: prompt mix", meta.get("prompt_mix")), ("Workload: target request rate (req/s)", meta.get("target_rps")),
           ("Workload: duration (s)", meta.get("duration_s")), ("Workload: max new tokens", meta.get("max_new_tokens")),
           ("Random seed", meta.get("seed")), ("API", meta.get("api")), ("Load test started (UTC)", meta.get("date_utc")),
           ("Assumed GPU price (USD/hour)", a.gpu_price), ("Latency SLA (s)", a.sla)]
    L += [f"- {k}: {txt(v)}" for k, v in cfg]
    L += [f"- Machine: {k} = {v}" for k, v in env_info().items()]

    L += ["", "## Assumptions and how to read the metrics",
          "- **Time to first token (TTFT) is approximate and server-side:** preprocess + tokenize + queue wait + prefill. "
          "No real first-token timestamp is measured, and network or streaming time is excluded.",
          "- **Average decode time per token** is decode time divided by (generated tokens - 1) for each request. "
          "It is an average, NOT individual inter-token latency.",
          "- **network_other is not pure network latency.** It is the client-measured end-to-end time minus the sum of the "
          "measured server stages, so it also contains HTTP/JSON overhead, event-loop delay and client overhead.",
          f"- **Estimated cost** uses an ASSUMED GPU price of ${a.gpu_price}/hour times the measured wall time. "
          "It is an estimate, not actual billing, and on a CPU-only machine the GPU price is hypothetical.",
          "- **Estimated KV cache** values come from a formula (2 x layers x kv_heads x head_dim x bytes per value), not from measurement.",
          f"- **Goodput** = share of successful requests finishing within the {a.sla:.0f}s SLA."]

    if not run["ok"]:
        L += ["", "## Result", "**No successful requests, so no latency statistics can be reported.** "
              "Check the server log in `results/` and that the server was running during the load test."]
        fail_out = failed_path(a.out)  # the previous valid report (if any) stays untouched
        atomic_write_text(fail_out, "\n".join(L) + "\n")
        print("\n".join(L))
        print(f"\nFailure report written to {fail_out}: the run has NO successful requests. "
              f"{a.out} was not changed.", file=sys.stderr)
        return 2

    res = analyze(run["ok"], a.gpu_price, a.sla, run["failed"])
    cost1m = res["cost_per_1M_tokens_usd"]
    L += ["", "## Summary",
          f"- Successful / failed requests: {res['requests']} / {res['failed_requests']} (error rate {res['error_rate']*100:.1f}%)",
          f"- End-to-end latency p50 / p95 / p99: {res['e2e_p50_s']:.2f} / {res['e2e_p95_s']:.2f} / {res['e2e_p99_s']:.2f} s",
          f"- Throughput: {res['throughput_tok_s']:.2f} tokens/s ({res['throughput_req_s']:.2f} requests/s)",
          f"- Goodput (within {a.sla:.0f}s SLA): {res['goodput_fraction']*100:.1f}%",
          "- Estimated cost per 1M tokens: " + (f"${cost1m:.2f}" if cost1m is not None else "n/a (no tokens were generated)") +
          f"; estimated cost per 1k requests: ${res['cost_per_1k_requests_usd']:.2f} (assumed ${a.gpu_price}/GPU-hour, not actual billing)"]
    if res["has_stages"]:
        L += [f"- Approximate server-side TTFT p50 / p95 / p99: {res['ttft_p50_s']:.3f} / {res['ttft_p95_s']:.3f} / {res['ttft_p99_s']:.3f} s"]
        if res["per_token_p50_s"] is not None:
            L += [f"- Average decode time per token p50 / p95: {res['per_token_p50_s']*1000:.1f} / {res['per_token_p95_s']*1000:.1f} ms"]
        L += [f"- Share of end-to-end latency attributed to measured server stages: {res['explained_share']*100:.1f}% "
              "(the rest is `network_other`)",
              "", "## Stage breakdown (ranked)", "| Stage | Mean (s) | p95 (s) | Share |", "|---|---|---|---|"]
        for r in res["stages_ranked"]:
            L.append(f"| {r['stage']} | {r['mean_s']:.3f} | {r['p95_s']:.3f} | {r['share_of_e2e']*100:.1f}% |")
        L += ["", "## Top 3 bottlenecks and suggested actions"]
        for i, r in enumerate(res["stages_ranked"][:3], 1):
            L.append(f"{i}. **{r['stage']}** ({r['share_of_e2e']*100:.1f}%): {r['advice']}")
        png = os.path.join(rdir, "stage_share.png")
        try:
            with atomic_path(png) as tmp:
                chart(res["stages_ranked"], tmp)
            L += ["", "![stage share](stage_share.png)"]
        except Exception as e:  # e.g. matplotlib missing: the report is still useful without the picture
            L += ["", f"_Chart not created ({type(e).__name__}); the table above has the same numbers._"]
    else:
        L += ["", "_No per-stage timings in this run (external server), only end-to-end numbers._"]

    if mem and mem.get("backend") == "hf":
        L += ["", "## Memory breakdown",
              f"- Model: {txt(mem.get('model'))} on {txt(mem.get('device'))} ({txt(mem.get('dtype'))})",
              f"- Weights: {mb(mem.get('weights_bytes'))}"]
        kvt, kv1k = mem.get("kv_bytes_per_token"), mem.get("kv_bytes_per_1k_tokens")
        L.append("- **Estimated KV cache** (formula, not measured): " +
                 (f"{int(kvt):,} bytes/token = {mb(kv1k)} per 1k tokens" if _num(kvt) else "unavailable"))
        L.append(f"- Process memory now / peak: {mb(mem.get('process_rss_bytes'))} / {mb(mem.get('peak_rss_bytes'))}")
        if "cuda_max_allocated_bytes" in mem:
            name = mem.get("cuda_device_name")
            L.append(f"- GPU{' ' + txt(name) if name else ''} memory allocated / peak allocated / reserved: "
                     f"{mb(mem.get('cuda_allocated_bytes'))} / {mb(mem.get('cuda_max_allocated_bytes'))} / "
                     f"{mb(mem.get('cuda_reserved_bytes'))}")
    elif mem and mem.get("backend") == "mock":
        L += ["", "## Memory breakdown", "_Simulated backend: no real model memory to report._"]

    prof_text = read_text_safe(prof_path) if prof_ok else ""
    if prof_text.strip():
        L += ["", "## torch.profiler deep dive (one request, top operators)", "```", prof_text.rstrip(), "```"]
        trace = sub(status, "profile").get("trace_file")
        if trace and a.source_name:  # run_all builds the report in a work folder; show the final location
            # shown in the report as a path with "/" on every OS (Windows backslashes would make the text differ per OS)
            src_dir = posixpath.dirname(str(a.source_name).replace("\\", "/"))
            trace = posixpath.join(src_dir, posixpath.basename(str(trace).replace("\\", "/")))
        L += [f"Chrome trace: `{txt(trace)}` (open in https://ui.perfetto.dev)." if trace else
              "_No Chrome trace file was written for this run._"]

    L += ["", "## Data collection status"]
    if status:
        for k, label in (("memory", "Memory breakdown"), ("profile", "torch.profiler deep dive")):
            st = sub(status, k)
            extra = txt(st.get("error") or st.get("reason"), "")
            L.append(f"- {label}: **{txt(st.get('status'), 'unknown')}** {extra}".rstrip())
    else:
        L.append("- No fresh collection status found for this run (memory/profiler data were not collected).")
    if any(sub(status, k).get("status") == "failed" for k in ("memory", "profile")):
        L += ["", "> **WARNING: some data collection FAILED. This run is incomplete.**"]
    L += ["", "_Results from a CPU-only machine are CPU numbers, not GPU numbers._"]
    atomic_write_text(a.out, "\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nSaved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
