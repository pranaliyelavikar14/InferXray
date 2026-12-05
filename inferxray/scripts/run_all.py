"""One command (Windows, Linux, macOS): start server, run load test, collect memory + profiler data, build report.
Config via flags or env vars. Examples:
  python -m scripts.run_all
  python -m scripts.run_all --rps 0.5 --duration 60 --max-new 16
  set BACKEND=mock && python -m scripts.run_all --rps 5 --duration 10      (cmd; fake model, NOT real results)
Safe by design: everything is produced in results/.staging first and moved into results/ only when the load test had
successful requests. A failed run therefore never destroys the previous valid results; its files are kept in
results/last_failed_run/ for debugging.
Exit code: 0 ok, 1 failed (e.g. no successful requests, port busy), 3 finished WITH WARNINGS (collection failed)."""
import argparse, os, shutil, subprocess, sys
from experiments.common import server

RESULTS = "results"
STAGING = os.path.join(RESULTS, ".staging")
FAILED_DIR = os.path.join(RESULTS, "last_failed_run")
# every file a run produces; a new successful run replaces ALL of them (so nothing stale from an old run survives)
MANAGED = ["run.jsonl", "run.meta.json", "memory.json", "profile_top_ops.txt", "trace.json", "collect_status.json",
           "report.md", "stage_share.png", "run_server.log", "run_spans.jsonl"]


def promote(staging, final, managed=MANAGED):
    """Moves a finished run from `staging` into `final`. Files the new run did not produce are removed from `final`
    (they belong to an older run); files it did produce replace the old ones atomically."""
    os.makedirs(final, exist_ok=True)
    produced = {n for n in os.listdir(staging) if os.path.isfile(os.path.join(staging, n))}
    for name in managed:
        old = os.path.join(final, name)
        if name not in produced and os.path.exists(old):
            os.remove(old)
    for name in sorted(produced):
        os.replace(os.path.join(staging, name), os.path.join(final, name))
    shutil.rmtree(staging, ignore_errors=True)


def keep_failed(staging, failed_dir):
    """Keeps the files of a failed run for debugging (replacing the previous failed run, never the valid results)."""
    shutil.rmtree(failed_dir, ignore_errors=True)
    os.replace(staging, failed_dir)


def positive(kind, name):
    def conv(s):
        try:
            v = kind(s)
        except ValueError:
            raise argparse.ArgumentTypeError("%s must be a number, got %r" % (name, s))
        if not v > 0:
            raise argparse.ArgumentTypeError("%s must be > 0, got %r" % (name, s))
        return v
    return conv


def build_parser():
    e = os.environ.get
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rps", type=positive(float, "--rps"), default=e("RPS", "0.2"))
    p.add_argument("--duration", type=positive(int, "--duration"), default=e("DUR", "40"))
    p.add_argument("--max-new", type=positive(int, "--max-new"), default=e("MAXNEW", "8"))
    p.add_argument("--mix", choices=["short", "mixed", "long"], default=e("MIX", "mixed"))
    p.add_argument("--seed", type=int, default=e("SEED", "0"))
    p.add_argument("--gpu-price", type=float, default=e("GPU_PRICE", "2.0"), help="ASSUMED GPU price, USD/hour (>= 0)")
    p.add_argument("--sla", type=positive(float, "--sla"), default=e("SLA", "10"))
    p.add_argument("--concurrency", type=positive(int, "--concurrency"), default=e("MAX_CONCURRENCY", "2"))
    p.add_argument("--port", type=int, default=e("PORT", "8000"))
    return p


def parse_args(argv=None):
    p = build_parser()
    a = p.parse_args(argv)
    try:  # env-var defaults bypass argparse's type conversion, so validate them here
        a.rps, a.duration, a.max_new = (positive(float, "RPS")(a.rps), positive(int, "DUR")(a.duration),
                                        positive(int, "MAXNEW")(a.max_new))
        a.sla, a.concurrency = positive(float, "SLA")(a.sla), positive(int, "MAX_CONCURRENCY")(a.concurrency)
        a.seed, a.port, a.gpu_price = int(a.seed), int(a.port), float(a.gpu_price)
    except (argparse.ArgumentTypeError, ValueError) as err:
        p.error(str(err))
    if a.mix not in ("short", "mixed", "long"):
        p.error("MIX must be short, mixed or long, got %r" % a.mix)
    if a.gpu_price < 0:
        p.error("--gpu-price must be >= 0")
    if not 1 <= a.port <= 65535:
        p.error("--port must be 1..65535")
    return a


def main(argv=None):
    a = parse_args(argv)
    py = sys.executable
    shutil.rmtree(STAGING, ignore_errors=True)  # only OUR work folder is cleared; results/ is not touched yet
    os.makedirs(STAGING)
    run, rep = os.path.join(STAGING, "run.jsonl"), os.path.join(STAGING, "report.md")
    collect_rc = 0
    try:
        with server("run", {"MAX_CONCURRENCY": str(a.concurrency)}, port=a.port, results_dir=STAGING) as url:
            print("Server ready. Running load test...")
            load_rc = subprocess.run([py, "-m", "loadgen.load_test", "--url", url, "--rps", str(a.rps),
                                      "--duration", str(a.duration), "--max-new", str(a.max_new), "--mix", a.mix,
                                      "--seed", str(a.seed), "--out", run]).returncode
            if load_rc == 0:
                collect_rc = subprocess.run([py, "-m", "scripts.collect_extras", "--url", url,
                                             "--out-dir", STAGING]).returncode
    except (RuntimeError, ValueError) as err:
        print("FAILED: server did not start.\n", err)
        keep_failed(STAGING, FAILED_DIR)
        print("Details kept in %s. Your previous results in %s/ were not changed." % (FAILED_DIR, RESULTS))
        return 1
    source = run if load_rc == 0 else run + ".failed"
    rep_rc = subprocess.run([py, "-m", "analyzer.report", source, "--gpu-price", str(a.gpu_price), "--sla", str(a.sla),
                             "--out", rep, "--source-name", "results/run.jsonl"]).returncode \
        if os.path.exists(source) else 2
    if load_rc != 0 or rep_rc != 0:
        keep_failed(STAGING, FAILED_DIR)
        print("\nFAILED: the load test had no successful requests. Your previous results in %s/ were NOT changed.\n"
              "See %s (report.failed.md, the server log) for the reason." % (RESULTS, FAILED_DIR))
        return 1
    promote(STAGING, RESULTS)
    if collect_rc != 0:
        print("\nCOMPLETED WITH WARNINGS: memory/profiler collection failed (see results/collect_status.json). "
              "The report is marked incomplete.")
        return 3
    print("\nDone. Open results/report.md and results/stage_share.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
