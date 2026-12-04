import argparse, hashlib, json, os, platform, time
from pathlib import Path
from analyzer.analyze import analyze, load


def env_info():
    info = {
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpus": os.cpu_count()
    }
    try:
        import torch, transformers
        info["torch"] = torch.__version__
        info["transformers"] = transformers.__version__
        info["torch device here"] = (
            "cuda: " + torch.cuda.get_device_name(0)
        ) if torch.cuda.is_available() else "cpu"
    except Exception:
        pass
    return info


def chart(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [
        "Network / Other" if r["stage"] == "network_other" else r["stage"]
        for r in rows
    ][::-1]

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


def file_digest(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_verified_extras(run_path, extras_dir):
    try:
        manifest = json.loads(
            (extras_dir / "extras.json").read_text(encoding="utf-8")
        )

        if manifest.get("run_sha256") != file_digest(run_path):
            return None, None, False

        artifacts = manifest.get("artifacts", {})

        def verified(name):
            path = extras_dir / name

            return (
                name in artifacts
                and path.is_file()
                and path.stat().st_size > 0
                and file_digest(path) == artifacts[name]
            )

        mem = None
        profile_text = None

        if verified("memory.json"):
            mem = json.loads(
                (extras_dir / "memory.json").read_text(encoding="utf-8")
            )

        if verified("profile_top_ops.txt"):
            profile_text = (
                extras_dir / "profile_top_ops.txt"
            ).read_text(encoding="utf-8").rstrip()

        trace_available = bool(
            profile_text and verified("trace.json")
        )

        return mem, profile_text, trace_available

    except (OSError, ValueError, TypeError, AttributeError):
        return None, None, False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--gpu-price", type=float, default=2.0)
    p.add_argument("--sla", type=float, default=10.0, help="latency SLA in seconds")
    p.add_argument("--out", default="results/report.md")
    p.add_argument("--extras-dir", default=None)
    a = p.parse_args()

    run_path = Path(a.path)
    output_path = Path(a.out)
    chart_path = output_path.parent / "stage_share.png"
    extras_dir = Path(a.extras_dir) if a.extras_dir else run_path.parent

    if len({
        run_path.resolve(),
        output_path.resolve(),
        chart_path.resolve()
    }) != 3:
        raise SystemExit("Input and output paths must be different.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.unlink(missing_ok=True)
    chart_path.unlink(missing_ok=True)

    recs = load(a.path)

    if not recs:
        raise SystemExit("No successful requests in the file. Check results/server.log")

    res = analyze(recs, a.gpu_price, a.sla)

    mem, profile_text, trace_available = load_verified_extras(
        run_path, extras_dir
    )

    L = [
        "# Latency and cost report",
        f"_Generated {time.strftime('%Y-%m-%d %H:%M')} from `{a.path}`_",
        ""
    ]

    if mem and mem.get("backend") == "mock":
        L += [
            "> **WARNING: this run used the SIMULATED (mock) backend. "
            "These numbers are a pipeline test only and "
            "must not be reported as real results.**",
            ""
        ]

    elif not mem:
        L += [
            "> Backend information could not be verified for this run. "
            "Do not assume these results represent actual model inference.",
            ""
        ]

    L += ["## Environment"] + [
        f"- {k}: {v}" for k, v in env_info().items()
    ]

    L += [
        "",
        "## Summary",
        f"- Requests analysed: {res['requests']}",
        f"- End-to-end latency p50 / p95 / p99: {res['e2e_p50_s']:.2f} / {res['e2e_p95_s']:.2f} / {res['e2e_p99_s']:.2f} s",
        f"- Throughput: {res['throughput_tok_s']:.2f} tokens/s ({res['throughput_req_s']:.2f} requests/s)",
        f"- Goodput (requests within {a.sla:.0f}s SLA): {res['goodput_fraction'] * 100:.1f}%",
        f"- Cost: ${res['cost_per_1M_tokens_usd']:.2f} per 1M tokens, "
        f"${res['cost_per_1k_requests_usd']:.2f} per 1k requests "
        f"(assumed GPU price ${a.gpu_price}/hr)"
    ]

    if res["has_stages"]:
        L += [
            f"- Time to first token p50 / p95 / p99: "
            f"{res['ttft_p50_s']:.3f} / "
            f"{res['ttft_p95_s']:.3f} / "
            f"{res['ttft_p99_s']:.3f} s"
        ]

        if res["per_token_p50_s"] is not None:
            L += [
                f"- Decode time per token p50 / p95: "
                f"{res['per_token_p50_s'] * 1000:.1f} / "
                f"{res['per_token_p95_s'] * 1000:.1f} ms"
            ]

        L += [
            f"- Share of latency explained by named stages: "
            f"{res['explained_share'] * 100:.1f}%",
            "",
            "## Stage breakdown (ranked)",
            "| Stage | Mean (s) | p95 (s) | Share |",
            "|---|---|---|---|"
        ]

        for r in res["stages_ranked"]:
            stage_name = (
                "Network / Other"
                if r["stage"] == "network_other"
                else r["stage"]
            )

            L.append(
                f"| {stage_name} | "
                f"{r['mean_s']:.3f} | "
                f"{r['p95_s']:.3f} | "
                f"{r['share_of_e2e'] * 100:.1f}% |"
            )

        L += [
            "",
            "## Top 3 bottlenecks and suggested actions"
        ]

        for i, r in enumerate(res["stages_ranked"][:3], 1):
            stage_name = (
                "Network / Other"
                if r["stage"] == "network_other"
                else r["stage"]
            )

            L.append(
                f"{i}. **{stage_name}** "
                f"({r['share_of_e2e'] * 100:.1f}%): "
                f"{r['advice']}"
            )

        png = str(chart_path)
        chart(res["stages_ranked"], png)

        L += [
            "",
            "![stage share](stage_share.png)",
            "",
            "Network / Other represents the remaining end-to-end time "
            "after subtracting measured server-side stage durations, "
            "with negative residuals clamped to zero. "
            "It may include network communication, serialization, "
            "client processing and other unmeasured overhead. "
            "It is not a direct measurement of network latency."
        ]

    else:
        L += [
            "",
            "_No per-stage timings in this run (external server), "
            "only end-to-end numbers._"
        ]

    if mem and mem.get("backend") == "hf":
        L += [
            "",
            "## Memory breakdown",
            f"- Model: {mem['model']} on {mem['device']} ({mem['dtype']})",
            f"- Weights: {mb(mem['weights_bytes'])}",
            f"- KV cache: {mem['kv_bytes_per_token']:,} bytes/token = "
            f"{mb(mem['kv_bytes_per_1k_tokens'])} per 1k tokens "
            "(formula: 2 x layers x kv_heads x head_dim x bytes per value)",
            f"- Process memory now / peak: "
            f"{mb(mem['process_rss_bytes'])} / "
            f"{mb(mem['peak_rss_bytes'])}"
        ]

        if "cuda_max_allocated_bytes" in mem:
            L.append(
                f"- GPU memory allocated / peak allocated / reserved: "
                f"{mb(mem['cuda_allocated_bytes'])} / "
                f"{mb(mem['cuda_max_allocated_bytes'])} / "
                f"{mb(mem['cuda_reserved_bytes'])}"
            )

    if mem and mem.get("backend") == "mock":
        L += [
            "",
            "## Profiling",
            "PyTorch profiling is not available with the mock backend."
        ]

    elif profile_text:
        L += [
            "",
            "## torch.profiler deep dive (one request, top operators)",
            "```",
            profile_text,
            "```"
        ]

        if trace_available:
            L += [
                "Verified Chrome trace available as `trace.json` "
                "in the extras directory "
                "(open in chrome://tracing or ui.perfetto.dev)."
            ]

        else:
            L += [
                "No verified Chrome trace file is available locally."
            ]

    else:
        L += [
            "",
            "## Profiling",
            "No verified profiling output is available for this run."
        ]

    L += [
        "",
        "_Note: results from a CPU-only machine are CPU numbers, "
        "not GPU numbers._"
    ]

    output_path.write_text(
        "\n".join(L) + "\n",
        encoding="utf-8"
    )

    print("\n".join(L))
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()