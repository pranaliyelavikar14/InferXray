"""Poisson load generator. Works with our server (native) or an OpenAI-style server such as vLLM (openai).
Writes one JSON line per request (client-side e2e + server stage timings when available)."""
import argparse, asyncio, datetime, json, os, random, sys, time
import httpx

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
        await one(client, a, "warm up", [])  # warm-up request, not recorded
        t_origin = time.time()
        while time.time() - t_origin < a.duration:
            prompt = BASE * rng.choice(MIXES[a.mix])
            tasks.append(asyncio.create_task(one(client, a, prompt, out)))
            await asyncio.sleep(rng.expovariate(a.rps))
        await asyncio.gather(*tasks)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    bad = [r for r in out if not r["ok"]]
    meta = {"date_utc": started, "seed": a.seed, "target_rps": a.rps, "duration_s": a.duration,
            "max_new_tokens": a.max_new, "prompt_mix": a.mix, "api": a.api, "url": a.url,
            "model_arg": a.model or None, "server": server_info, "requests": len(out), "failed": len(bad)}
    json.dump(meta, open(os.path.splitext(a.out)[0] + ".meta.json", "w"), indent=2)
    print(f"wrote {len(out)} records to {a.out} ({len(bad)} failed)")
    if bad:
        print("first error:", bad[0]["error"])
    if out and len(bad) == len(out):
        print("ALL requests failed: is the server running? See the server log in results/")
        sys.exit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--api", choices=["native", "openai"], default="native")
    p.add_argument("--model", default="", help="model name for --api openai (e.g. vLLM)")
    p.add_argument("--rps", type=float, default=2.0)
    p.add_argument("--duration", type=int, default=30)
    p.add_argument("--max-new", type=int, default=32)
    p.add_argument("--mix", choices=list(MIXES), default="mixed", help="prompt length mix")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/run.jsonl")
    asyncio.run(main(p.parse_args()))
