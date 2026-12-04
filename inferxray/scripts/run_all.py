"""One command (Windows, Linux, macOS): start server, run load test, collect memory + profiler data, build report.
Config via flags or env vars. Examples:
  python -m scripts.run_all
  python -m scripts.run_all --rps 0.5 --duration 60 --max-new 16
  set BACKEND=mock && python -m scripts.run_all --rps 5 --duration 10      (cmd; fake model, NOT real results)
Exit code: 0 ok, 1 failed (e.g. no successful requests), 3 finished WITH WARNINGS (collection failed)."""
import argparse, os, subprocess, sys
from experiments.common import server

STALE = ["memory.json", "profile_top_ops.txt", "trace.json", "collect_status.json", "report.md",
         "stage_share.png", "run.jsonl", "run.meta.json"]


def main():
    e = os.environ.get
    p = argparse.ArgumentParser()
    p.add_argument("--rps", default=e("RPS", "0.2"))
    p.add_argument("--duration", default=e("DUR", "40"))
    p.add_argument("--max-new", default=e("MAXNEW", "8"))
    p.add_argument("--mix", default=e("MIX", "mixed"))
    p.add_argument("--seed", default=e("SEED", "0"))
    p.add_argument("--gpu-price", default=e("GPU_PRICE", "2.0"))
    p.add_argument("--sla", default=e("SLA", "10"))
    p.add_argument("--concurrency", default=e("MAX_CONCURRENCY", "2"))
    p.add_argument("--port", type=int, default=int(e("PORT", "8000")))
    a = p.parse_args()
    os.makedirs("results", exist_ok=True)
    for name in STALE:  # never reuse files from an earlier run
        path = os.path.join("results", name)
        if os.path.exists(path):
            os.remove(path)
    py = sys.executable
    try:
        with server("run", {"MAX_CONCURRENCY": str(a.concurrency)}, port=a.port) as url:
            print("Server ready. Running load test...")
            load_rc = subprocess.run([py, "-m", "loadgen.load_test", "--url", url, "--rps", str(a.rps),
                                      "--duration", str(a.duration), "--max-new", str(a.max_new), "--mix", a.mix,
                                      "--seed", str(a.seed), "--out", "results/run.jsonl"]).returncode
            collect_rc = subprocess.run([py, "-m", "scripts.collect_extras", "--url", url]).returncode
    except RuntimeError as err:
        print("FAILED: server did not start.\n", err)
        return 1
    rep_rc = subprocess.run([py, "-m", "analyzer.report", "results/run.jsonl", "--gpu-price", str(a.gpu_price),
                             "--sla", str(a.sla), "--out", "results/report.md"]).returncode
    if rep_rc != 0 or load_rc != 0:
        print("\nFAILED: the load test had no successful requests. See results/report.md and results/run_server.log")
        return 1
    if collect_rc != 0:
        print("\nCOMPLETED WITH WARNINGS: memory/profiler collection failed (see results/collect_status.json). "
              "The report is marked incomplete.")
        return 3
    print("\nDone. Open results/report.md and results/stage_share.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
