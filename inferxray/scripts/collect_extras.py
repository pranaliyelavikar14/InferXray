"""Fetch the memory breakdown and one torch.profiler deep dive from a running server.
Every response is validated (it must be a JSON object with the expected fields) before anything is written, and every
file is written atomically. Records what really happened in <out-dir>/collect_status.json (always rewritten).
Old files from an earlier run are never reused by the report (it only accepts files newer than the load test).
Exit code: 0 = ok or unavailable by design (mock backend), 3 = a collection step FAILED.
Usage: python -m scripts.collect_extras [--url http://localhost:8000] [--out-dir results]"""
import argparse, datetime, json, os, sys
import httpx
from analyzer.fileio import atomic_write_json, atomic_write_text


def json_object(response, what):
    """Parses a response body and insists on a JSON object; raises ValueError with a clear message otherwise."""
    try:
        body = response.json()
    except ValueError:
        raise ValueError("%s returned a body that is not valid JSON" % what)
    if not isinstance(body, dict):
        raise ValueError("%s returned %s instead of a JSON object" % (what, type(body).__name__))
    return body


def collect_memory(url, out_dir):
    r = httpx.get(url + "/memory", timeout=60)
    r.raise_for_status()
    mem = json_object(r, "/memory")
    if not isinstance(mem.get("backend"), str):
        raise ValueError("/memory response has no 'backend' field")
    atomic_write_json(os.path.join(out_dir, "memory.json"), mem, indent=2)
    return {"status": "ok"}


def collect_profile(url, out_dir):
    r = httpx.post(url + "/profile", json={"prompt": "The quick brown fox jumps over the lazy dog. " * 8,
                                           "max_new_tokens": 8}, timeout=900)
    if r.status_code == 501:
        try:
            reason = json_object(r, "/profile").get("reason")
        except ValueError:
            reason = None
        return {"status": "unavailable", "reason": reason if isinstance(reason, str) else "not supported by this backend"}
    r.raise_for_status()
    body = json_object(r, "/profile")
    ops = body.get("top_ops")
    if ops is not None and not isinstance(ops, str):
        raise ValueError("/profile 'top_ops' must be text, got %s" % type(ops).__name__)
    atomic_write_text(os.path.join(out_dir, "profile_top_ops.txt"), ops or "")
    trace, terr = body.get("chrome_trace"), body.get("trace_error")
    trace = trace if isinstance(trace, str) else None
    st = {"status": "ok", "trace_file": trace if trace and os.path.exists(trace) else None,
          "trace_error": terr if isinstance(terr, str) else None}
    if trace and not os.path.exists(trace):
        st["note"] = "server reported a trace but it is not visible from this machine"
    return st


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--out-dir", default="results")
    a = p.parse_args(argv)
    url, d = a.url.strip().rstrip("/"), a.out_dir
    os.makedirs(d, exist_ok=True)
    status = {"date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "memory": {}, "profile": {}}
    for key, fn in (("memory", collect_memory), ("profile", collect_profile)):
        try:
            status[key] = fn(url, d)
        except Exception as e:
            status[key] = {"status": "failed", "error": "%s: %s" % (type(e).__name__, e)}
    atomic_write_json(os.path.join(d, "collect_status.json"), status, indent=2)
    print("memory :", status["memory"])
    print("profile:", status["profile"])
    failed = [k for k in ("memory", "profile") if status[k].get("status") == "failed"]
    if failed:
        print("WARNING: collection failed for:", ", ".join(failed))
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
