"""Ranks latency bottlenecks, computes TTFT / per-token latency / goodput / cost, and localises regressions."""
import argparse, json, math, os, sys
from collections import Counter
import numpy as np

STAGES = ["preprocess", "tokenize", "queue_wait", "prefill", "decode", "detokenize"]
ADVICE = {
    "preprocess": "CPU-bound preprocessing: vectorise, cache, or move it off the request path.",
    "tokenize": "Tokenization is slow: use a fast (Rust) tokenizer, batch it, or cache prompt prefixes.",
    "queue_wait": "Requests wait for the model: add batching / more replicas, or raise concurrency.",
    "prefill": "Prefill dominates: use chunked prefill, prefix caching, or shorter prompts.",
    "decode": "Decode dominates: use continuous batching, quantisation or speculative decoding.",
    "detokenize": "Detokenization is slow: stream tokens incrementally instead of decoding at the end.",
    "network_other": "Time outside the server stages: check network, serialization, client and proxy overhead.",
}


def _is_num(x):
    """A real, finite number (no bool, NaN or infinity)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load_run(path):
    """Reads a load-test file. Never crashes on empty or malformed input.
    Returns {'ok': [records], 'failed': n, 'malformed': n, 'top_errors': [(msg, count)], 'total': n}."""
    if not os.path.exists(path):
        raise FileNotFoundError("run file not found: %s" % path)
    ok, failed, malformed, errors = [], 0, 0, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                malformed += 1
                continue
            if not isinstance(r, dict):
                malformed += 1
                continue
            if not r.get("ok", True):
                failed += 1
                errors.append(str(r.get("error", "") or "unknown error"))
                continue
            r.setdefault("tokens", 0)
            if not all(_is_num(r.get(k)) for k in ("e2e_s", "t_start", "t_end", "tokens")) \
                    or r["e2e_s"] < 0 or r["tokens"] < 0 or r["t_end"] < r["t_start"]:
                malformed += 1
                continue
            # stage timings: keep only real, non-negative numbers (a bad value becomes "missing", never a crash)
            st = r.get("stages")
            r["stages"] = {k: v for k, v in st.items() if _is_num(v) and v >= 0} if isinstance(st, dict) else {}
            ok.append(r)
    return {"ok": ok, "failed": failed, "malformed": malformed,
            "top_errors": Counter(errors).most_common(3), "total": len(ok) + failed}


def load(path):
    """Successful records only (kept for older scripts)."""
    return load_run(path)["ok"]


def _pct(a, q):
    return float(np.percentile(a, q))


def analyze(records, gpu_price_per_hr=2.0, sla_s=10.0, failed=0):
    if not records:
        raise ValueError("no successful requests to analyse")
    if not _is_num(gpu_price_per_hr) or gpu_price_per_hr < 0:
        raise ValueError("gpu_price_per_hr must be a number >= 0, got %r" % (gpu_price_per_hr,))
    if not _is_num(sla_s) or sla_s <= 0:
        raise ValueError("sla_s must be a number > 0, got %r" % (sla_s,))
    n = len(records)
    e2e = np.array([r["e2e_s"] for r in records])
    wall = max(max(r["t_end"] for r in records) - min(r["t_start"] for r in records), 1e-9)
    tokens = sum(r["tokens"] for r in records)
    res = {
        "requests": n, "failed_requests": failed, "error_rate": failed / (n + failed),
        "e2e_p50_s": _pct(e2e, 50), "e2e_p95_s": _pct(e2e, 95), "e2e_p99_s": _pct(e2e, 99),
        "wall_time_s": wall, "total_tokens": tokens,
        "throughput_tok_s": tokens / wall, "throughput_req_s": n / wall,
        "goodput_fraction": float((e2e <= sla_s).mean()), "sla_s": sla_s,
        # ESTIMATED cost: assumed GPU price x measured wall time (not actual billing); None if no tokens were generated
        "cost_per_1M_tokens_usd": (gpu_price_per_hr * wall / 3600 / tokens * 1e6) if tokens > 0 else None,
        "cost_per_1k_requests_usd": gpu_price_per_hr * wall / 3600 / n * 1000,
        "gpu_price_per_hr_usd": gpu_price_per_hr,
        "has_stages": any(r["stages"] for r in records),
        "stages_ranked": [], "top3": [],
    }
    if not res["has_stages"]:
        return res  # external server (e.g. vLLM): only end-to-end numbers exist
    comp = {s: np.array([r["stages"].get(s, 0.0) for r in records]) for s in STAGES}
    comp["network_other"] = np.maximum(e2e - sum(comp[s] for s in STAGES), 0)
    rows = [{"stage": k, "mean_s": float(v.mean()), "p95_s": _pct(v, 95),
             "share_of_e2e": float(v.sum() / e2e.sum())} for k, v in comp.items()]
    rows.sort(key=lambda r: r["share_of_e2e"], reverse=True)
    for r in rows[:3]:
        r["advice"] = ADVICE[r["stage"]]
    # APPROXIMATE server-side TTFT (no real first-token timestamp): preprocess + tokenize + queue wait + prefill
    ttft = comp["preprocess"] + comp["tokenize"] + comp["queue_wait"] + comp["prefill"]
    ntok = np.array([r["tokens"] for r in records])
    # AVERAGE decode time per token for each request, not individual inter-token latency
    per_tok = (comp["decode"] / np.maximum(ntok - 1, 1))[ntok > 1]
    res.update({
        "stages_ranked": rows, "top3": [r["stage"] for r in rows[:3]],
        "explained_share": 1 - next(r["share_of_e2e"] for r in rows if r["stage"] == "network_other"),
        "ttft_p50_s": _pct(ttft, 50), "ttft_p95_s": _pct(ttft, 95), "ttft_p99_s": _pct(ttft, 99),
        "per_token_p50_s": _pct(per_tok, 50) if len(per_tok) else None,
        "per_token_p95_s": _pct(per_tok, 95) if len(per_tok) else None,
    })
    return res


def diff_stages(baseline, test):
    """Regression localisation: which stage got slower (mean seconds) compared with a baseline run.
    This is more robust than 'top stage by share' when a large stage such as decode dominates."""
    b = {r["stage"]: r["mean_s"] for r in baseline["stages_ranked"]}
    t = {r["stage"]: r["mean_s"] for r in test["stages_ranked"]}
    rows = [{"stage": s, "baseline_mean_s": b.get(s, 0.0), "test_mean_s": t[s], "delta_s": t[s] - b.get(s, 0.0)}
            for s in t]
    rows.sort(key=lambda r: r["delta_s"], reverse=True)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--gpu-price", type=float, default=2.0, help="USD per GPU hour")
    p.add_argument("--sla", type=float, default=10.0, help="end-to-end SLA in seconds")
    a = p.parse_args()
    try:
        run = load_run(a.path)
        print(json.dumps(analyze(run["ok"], a.gpu_price, a.sla, run["failed"]), indent=2))
    except (OSError, ValueError) as e:
        sys.exit("ERROR: %s" % e)
