"""Load sweep: several request rates -> throughput-latency curve (results/sweep_<label>.json/.png).
Use --url with --api openai --model NAME to measure an external vLLM server for comparison.
A rate level with no successful requests is recorded as failed (and skipped in the plot) instead of crashing the sweep.
Usage: python -m experiments.sweep --rps 0.1 0.2 0.4 --duration 40 --max-new 8 [--label ours]"""
import argparse, contextlib, math, os, re, sys
from urllib.parse import urlparse
from analyzer.analyze import analyze, load_run
from analyzer.fileio import atomic_path, atomic_write_json
from experiments.common import run_load, server

LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _pos_float(s):
    v = float(s)
    if not (v > 0 and math.isfinite(v)):
        raise argparse.ArgumentTypeError("must be a finite number > 0, got %r" % s)
    return v


def _pos_int(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("must be an integer >= 1, got %r" % s)
    return v


def _non_neg_float(s):
    v = float(s)
    if not (v >= 0 and math.isfinite(v)):
        raise argparse.ArgumentTypeError("must be a finite number >= 0, got %r" % s)
    return v


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rps", type=_pos_float, nargs="+", required=True, help="request rates to test (each > 0)")
    p.add_argument("--duration", type=_pos_int, default=40)
    p.add_argument("--max-new", type=_pos_int, default=8)
    p.add_argument("--mix", choices=["short", "mixed", "long"], default="mixed")
    p.add_argument("--label", default="ours", help="letters, digits, _ . - only (used in file names)")
    p.add_argument("--sla", type=_pos_float, default=10.0)
    p.add_argument("--gpu-price", type=_non_neg_float, default=2.0)
    p.add_argument("--port", type=_pos_int, default=8000, help="port for the server this script starts")
    p.add_argument("--url", default="", help="existing server URL; if empty we start our own")
    p.add_argument("--api", default="native", choices=["native", "openai"])
    p.add_argument("--model", default="")
    a = p.parse_args(argv)
    if not LABEL_RE.match(a.label):
        p.error("--label may only contain letters, digits, _ . - (max 64 characters), got %r" % a.label)
    if a.port > 65535:
        p.error("--port must be 1..65535")
    if a.url:
        a.url = a.url.strip().rstrip("/")
        u = urlparse(a.url)
        if u.scheme not in ("http", "https") or not u.netloc:
            p.error("--url must look like http://host:port, got %r" % a.url)
    if a.api == "openai" and not (a.url and a.model):
        p.error("--api openai needs both --url and --model (we only start our own native server)")
    if len(set(a.rps)) != len(a.rps):
        p.error("--rps contains duplicate values")
    return a


def row_from(rps, r):
    return {"rps": rps, "status": "ok", "requests": r["requests"], "failed_requests": r["failed_requests"],
            "throughput_tok_s": r["throughput_tok_s"], "e2e_p50_s": r["e2e_p50_s"], "e2e_p95_s": r["e2e_p95_s"],
            "e2e_p99_s": r["e2e_p99_s"], "ttft_p95_s": r.get("ttft_p95_s"), "goodput": r["goodput_fraction"],
            "cost_per_1M_tokens_usd": r["cost_per_1M_tokens_usd"], "top_stage": (r["top3"] or [None])[0]}


def main(argv=None):
    a = parse_args(argv)
    os.makedirs("results", exist_ok=True)
    ctx = contextlib.nullcontext(a.url) if a.url else server(
        f"sweep_{a.label}", {"MAX_CONCURRENCY": os.getenv("MAX_CONCURRENCY", "4")}, port=a.port)
    rows = []
    try:
        with ctx as url:
            for rps in a.rps:
                out = f"results/sweep_{a.label}_{rps}.jsonl"
                try:
                    run_load(url, rps, a.duration, a.max_new, out, a.api, a.model, a.mix)
                    run = load_run(out)
                    r = analyze(run["ok"], a.gpu_price, a.sla, run["failed"])
                    rows.append(row_from(rps, r))
                except (RuntimeError, ValueError, OSError) as e:
                    rows.append({"rps": rps, "status": "failed", "error": str(e)})
                print(rows[-1])
    except (RuntimeError, ValueError) as e:
        print("FAILED: %s" % e, file=sys.stderr)
        return 1
    good = [r for r in rows if r["status"] == "ok"]
    if not good:
        print("FAILED: no rate level produced successful requests; no sweep file was written.", file=sys.stderr)
        return 1
    atomic_write_json(f"results/sweep_{a.label}.json", {"label": a.label, "rows": rows}, indent=2)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot([r["throughput_tok_s"] for r in good], [r["e2e_p95_s"] for r in good], "o-")
    ax[0].set_xlabel("throughput (tokens/s)"); ax[0].set_ylabel("p95 latency (s)"); ax[0].set_title("Throughput-latency curve")
    ax[1].plot([r["rps"] for r in good], [r["goodput"] * 100 for r in good], "o-")
    ax[1].set_xlabel("offered load (requests/s)"); ax[1].set_ylabel("goodput (% within SLA)"); ax[1].set_title("Goodput")
    fig.tight_layout()
    with atomic_path(f"results/sweep_{a.label}.png") as tmp:
        fig.savefig(tmp, dpi=150, format="png")
    plt.close(fig)
    skipped = len(rows) - len(good)
    print(f"saved results/sweep_{a.label}.json and .png" + (f" ({skipped} failed rate level(s) skipped in the plot)" if skipped else ""))
    return 0 if not skipped else 3


if __name__ == "__main__":
    sys.exit(main())
