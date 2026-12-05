"""Overlay several sweeps (e.g. ours vs vllm) on one throughput-latency plot.
Skips failed/invalid rows and tells you which files were unusable instead of crashing.
Usage: python -m experiments.compare results/sweep_ours.json results/sweep_vllm.json [--out results/compare.png]"""
import argparse, json, math, os, sys
from analyzer.fileio import atomic_path


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load_series(path):
    """Returns (label, [(throughput, p95), ...]) or raises ValueError with a clear reason."""
    if not os.path.isfile(path):
        raise ValueError("file not found")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError("not valid JSON (%s)" % e)
    if not isinstance(d, dict) or not isinstance(d.get("rows"), list):
        raise ValueError("expected an object with a 'rows' list (a file written by experiments.sweep)")
    pts = [(r["throughput_tok_s"], r["e2e_p95_s"]) for r in d["rows"]
           if isinstance(r, dict) and r.get("status", "ok") == "ok" and _num(r.get("throughput_tok_s")) and _num(r.get("e2e_p95_s"))]
    if not pts:
        raise ValueError("no usable rows (every rate level failed or has no numbers)")
    label = d.get("label") if isinstance(d.get("label"), str) and d.get("label") else os.path.splitext(os.path.basename(path))[0]
    return label, pts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", help="sweep_*.json files")
    p.add_argument("--out", default="results/compare.png")
    a = p.parse_args(argv)
    series, problems = [], []
    for path in a.files:
        try:
            series.append(load_series(path))
        except ValueError as e:
            problems.append("%s: %s" % (path, e))
    for msg in problems:
        print("SKIPPED", msg, file=sys.stderr)
    if not series:
        print("ERROR: no usable sweep file, nothing plotted.", file=sys.stderr)
        return 1
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 4))
    for label, pts in series:
        plt.plot([x for x, _ in pts], [y for _, y in pts], "o-", label=label)
    plt.xlabel("throughput (tokens/s)"); plt.ylabel("p95 latency (s)"); plt.legend(); plt.title("Comparison")
    plt.tight_layout()
    with atomic_path(a.out) as tmp:
        plt.savefig(tmp, dpi=150, format="png")
    plt.close()
    print("saved", a.out)
    return 0 if not problems else 3


if __name__ == "__main__":
    sys.exit(main())
