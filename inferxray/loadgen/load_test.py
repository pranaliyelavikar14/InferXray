"""Poisson load generator. Works with our server (native) or an OpenAI-style server such as vLLM (openai).
Writes one JSON line per request (client-side e2e + server stage timings when available).
Safe output: files are written atomically, and a run in which EVERY request failed goes to `<out>.failed`, so a failed
run never overwrites the previous valid results file."""
import argparse, asyncio, datetime, json, os, random, sys, time
from urllib.parse import urlparse
import httpx
from analyzer.fileio import atomic_write_json, atomic_write_text

BASE = "The quick brown fox jumps over the lazy dog. "
MIXES = {"short": [1, 2], "mixed": [2, 8, 20, 40], "long": [40, 80]}


async def one(client, a, prompt, out):
    t0 = time.time(); p0 = time.perf_counter(); err = ""
    try:
        if a.api == "native":
            r = await client.post(a.url + "/generate", json={"prompt": prompt, "max_new_tokens": a.max_new})
            r.raise_for_status(); d = r.json(); tokens, stages = d["tokens"], d["stages"]
        else:
            r = await client.post(a.url + "/v1/completions", json={"model": a.model, "prompt": prompt,
                                  "max_tokens": a.max_new, "temperature": 0})
            r.raise_for_status(); d = r.json(); tokens, stages = d["usage"]["completion_tokens"], {}
        ok = True
    except Exception as e:
        tokens, stages, ok, err = 0, {}, False, f"{type(e).__name__}: {str(e)[:150]}"
    e2e = time.perf_counter() - p0
    out.append({"ok": ok, "t_start": t0, "t_end": t0 + e2e, "e2e_s": e2e, "tokens": tokens,
                "stages": stages, "error": err})
    return ok


def _pos_float(s):
    v = float(s)
    if not v > 0 or v == float("inf"):
        raise argparse.ArgumentTypeError("must be a number > 0, got %r" % s)
    return v


def _pos_int(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("must be an integer >= 1, got %r" % s)
    return v


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--api", choices=["native", "openai"], default="native")
    p.add_argument("--model", default="", help="model name for --api openai (e.g. vLLM)")
    p.add_argument("--rps", type=_pos_float, default=2.0, help="target requests per second (> 0)")
    p.add_argument("--duration", type=_pos_int, default=30, help="seconds of load (>= 1)")
    p.add_argument("--max-new", type=_pos_int, default=32, help="max new tokens per request (>= 1)")
    p.add_argument("--mix", choices=list(MIXES), default="mixed", help="prompt length mix")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/run.jsonl")
    return p


def parse_args(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    a.url = a.url.strip().rstrip("/")
    u = urlparse(a.url)
    if u.scheme not in ("http", "https") or not u.netloc:
        p.error("--url must look like http://host:port, got %r" % a.url)
    if a.api == "openai" and not a.model:
        p.error("--api openai needs --model NAME")
    if not a.out.strip():
        p.error("--out must not be empty")
    return a


def write_results(out_path, records, meta):
    """Writes the run atomically. If every request failed, the records go to `<out>.failed` and the existing
    `out_path` (a previous valid run) is left untouched. Returns the path that was written."""
    bad = [r for r in records if not r["ok"]]
    all_failed = bool(records) and len(bad) == len(records)
    target = out_path + ".failed" if all_failed else out_path
    atomic_write_text(target, "".join(json.dumps(r) + "\n" for r in records))
    if not all_failed:
        atomic_write_json(os.path.splitext(out_path)[0] + ".meta.json", meta, indent=2)
    return target


async def main(a):
    rng = random.Random(a.seed)
    out, tasks = [], []
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    server_info = None
    if a.api == "native":
        try:
            server_info = httpx.get(a.url + "/health", timeout=10).json()
        except Exception:
            server_info = None
    async with httpx.AsyncClient(timeout=900) as client:
        if not await one(client, a, "warm up", []):  # warm-up request, not recorded
            print("WARNING: the warm-up request failed; the server may be down or still loading.", file=sys.stderr)
        t_origin = time.time()
        while time.time() - t_origin < a.duration:
            prompt = BASE * rng.choice(MIXES[a.mix])
            tasks.append(asyncio.create_task(one(client, a, prompt, out)))
            remaining = max(a.duration - (time.time() - t_origin), 0.0)
            await asyncio.sleep(min(rng.expovariate(a.rps), remaining))  # a tiny --rps must not outlive the duration
        await asyncio.gather(*tasks)
    bad = [r for r in out if not r["ok"]]
    meta = {"date_utc": started, "seed": a.seed, "target_rps": a.rps, "duration_s": a.duration,
            "max_new_tokens": a.max_new, "prompt_mix": a.mix, "api": a.api, "url": a.url,
            "model_arg": a.model or None, "server": server_info, "requests": len(out), "failed": len(bad)}
    target = write_results(a.out, out, meta)
    print(f"wrote {len(out)} records to {target} ({len(bad)} failed)")
    if bad:
        print("first error:", bad[0]["error"])
    if out and len(bad) == len(out):
        print(f"ALL requests failed: is the server running? Check the server log. "
              f"The previous results file {a.out} (if any) was NOT overwritten.")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
