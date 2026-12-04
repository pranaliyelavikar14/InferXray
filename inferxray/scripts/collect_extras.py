"""Fetch the memory breakdown and one torch.profiler deep dive from a running server.
Never leaves stale files from an earlier run, and records what really happened in results/collect_status.json.
Exit code: 0 = ok or unavailable by design (mock backend), 3 = a collection step FAILED.
Usage: python -m scripts.collect_extras [--url http://localhost:8000] [--out-dir results]"""
import argparse, datetime, json, os, sys
import httpx

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--out-dir", default="results")
a = p.parse_args()
d = a.out_dir
os.makedirs(d, exist_ok=True)
for name in ("memory.json", "profile_top_ops.txt", "trace.json", "collect_status.json"):
    path = os.path.join(d, name)
    if os.path.exists(path):
        os.remove(path)  # remove anything left over from a previous run

status = {"date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
          "memory": {}, "profile": {}}
try:
    r = httpx.get(a.url + "/memory", timeout=60)
    r.raise_for_status()
    json.dump(r.json(), open(os.path.join(d, "memory.json"), "w"), indent=2)
    status["memory"] = {"status": "ok"}
except Exception as e:
    status["memory"] = {"status": "failed", "error": "%s: %s" % (type(e).__name__, e)}
try:
    r = httpx.post(a.url + "/profile", json={"prompt": "The quick brown fox jumps over the lazy dog. " * 8,
                                              "max_new_tokens": 8}, timeout=900)
    if r.status_code == 501:
        status["profile"] = {"status": "unavailable", "reason": r.json().get("reason", "not supported by this backend")}
    else:
        r.raise_for_status()
        body = r.json()
        open(os.path.join(d, "profile_top_ops.txt"), "w").write(body["top_ops"] or "")
        trace = body.get("chrome_trace")
        status["profile"] = {"status": "ok", "trace_file": trace if trace and os.path.exists(trace) else None,
                             "trace_error": body.get("trace_error")}
        if trace and not os.path.exists(trace):
            status["profile"]["note"] = "server reported a trace but it is not visible from this machine"
except Exception as e:
    status["profile"] = {"status": "failed", "error": "%s: %s" % (type(e).__name__, e)}
json.dump(status, open(os.path.join(d, "collect_status.json"), "w"), indent=2)
print("memory :", status["memory"])
print("profile:", status["profile"])
failed = [k for k in ("memory", "profile") if status[k].get("status") == "failed"]
if failed:
    print("WARNING: collection failed for:", ", ".join(failed))
    sys.exit(3)
