"""Ranks latency bottlenecks, computes TTFT / per-token latency / goodput / cost, and localises regressions."""
import argparse, json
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


def load(path):
    with open(path) as f:
        return [r for r in map(json.loads, f) if r.get("ok", True)]


def _pct(a, q):
    return float(np.percentile(a, q))


def analyze(records, gpu_price_per_hr=2.0, sla_s=10.0):
    n = len(records)
    e2e = np.array([r["e2e_s"] for r in records])
    wall = max(r["t_end"] for r in records) - min(r["t_start"] for r in records)
    tokens = sum(r["tokens"] for r in records)
    res = {
        "requests": n,
        "e2e_p50_s": _pct(e2e, 50), "e2e_p95_s": _pct(e2e, 95), "e2e_p99_s": _pct(e2e, 99),
        "throughput_tok_s": tokens / wall, "throughput_req_s": n / wall,
        "goodput_fraction": float((e2e <= sla_s).mean()), "sla_s": sla_s,
        "cost_per_1M_tokens_usd": gpu_price_per_hr * wall / 3600 / max(tokens, 1) * 1e6,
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
    ttft = comp["preprocess"] + comp["tokenize"] + comp["queue_wait"] + comp["prefill"]
    ntok = np.array([r["tokens"] for r in records])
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
    print(json.dumps(analyze(load(a.path), a.gpu_price, a.sla), indent=2))
