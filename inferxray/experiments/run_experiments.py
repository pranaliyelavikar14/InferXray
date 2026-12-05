"""validate: inject known bottlenecks and check the analyzer localises each one (vs a baseline run).
overhead: compare throughput with profiler export/logging on vs off (REPS repetitions, alternating order).
Env: RPS, DUR, MAXNEW, REPS, INJECT_MS, PORT, BACKEND, MODEL_NAME. All values are validated before anything starts.
Usage: python -m experiments.run_experiments validate|overhead"""
import json, os, sys
from analyzer.analyze import analyze, diff_stages, load
from analyzer.fileio import atomic_write_json, positive
from experiments.common import run_load, server

COMMANDS = ("validate", "overhead")


def read_config(environ=None):
    """Parses and validates the experiment settings. Raises ValueError with a clear message."""
    e = (environ if environ is not None else os.environ).get
    cfg = {"rps": positive(e("RPS", "0.5"), "RPS"),
           "dur": positive(e("DUR", "40"), "DUR", integer=True),
           "maxnew": positive(e("MAXNEW", "8"), "MAXNEW", integer=True),
           "reps": positive(e("REPS", "1"), "REPS", integer=True),
           "inject_ms": positive(e("INJECT_MS", "400"), "INJECT_MS"),
           "port": positive(e("PORT", "8000"), "PORT", integer=True)}
    cap = positive(e("MAX_NEW_TOKENS_CAP", "256"), "MAX_NEW_TOKENS_CAP", integer=True)
    if cfg["maxnew"] > cap:
        raise ValueError("MAXNEW=%d is above the server limit MAX_NEW_TOKENS_CAP=%d (every request would be rejected)"
                         % (cfg["maxnew"], cap))
    if cfg["port"] > 65535:
        raise ValueError("PORT must be 1..65535")
    return cfg


def scenarios(inject_ms):
    inj = str(inject_ms)
    return [
        ("baseline", {"MAX_CONCURRENCY": "4"}, None),
        ("slow_tokenizer", {"MAX_CONCURRENCY": "4", "INJECT_SLOW_TOKENIZER_MS": inj}, "tokenize"),
        ("cpu_preprocess", {"MAX_CONCURRENCY": "4", "INJECT_CPU_PREPROCESS_MS": inj}, "preprocess"),
        ("serialized_queue", {"MAX_CONCURRENCY": "1"}, "queue_wait"),
    ]


def run_one(name, env, cfg):
    with server(name, env, port=cfg["port"]) as url:
        out = f"results/{name}.jsonl"
        run_load(url, cfg["rps"], cfg["dur"], cfg["maxnew"], out)
        try:
            res = analyze(load(out))
        except ValueError:
            raise RuntimeError("scenario '%s' had no usable successful requests" % name)
        if not res["has_stages"]:
            raise RuntimeError("scenario '%s' returned no per-stage timings; is this the InferXray server?" % name)
        return res


def validate(cfg):
    results, report, hits, total = {}, [], 0, 0
    sc = scenarios(cfg["inject_ms"])
    for name, env, expected in sc:
        results[name] = run_one(name, env, cfg)
    base = results["baseline"]
    for name, env, expected in sc[1:]:
        d = diff_stages(base, results[name])
        if not d:
            raise RuntimeError("scenario '%s' has no stage data to compare" % name)
        got = d[0]["stage"]
        total += 1; hits += got == expected
        report.append({"scenario": name, "expected_stage": expected, "detected_stage": got,
                       "detected_correctly": got == expected, "injected_stage_in_top3_by_share": expected in results[name]["top3"],
                       "stage_deltas_s": {r["stage"]: round(r["delta_s"], 4) for r in d}})
        print(report[-1])
    summary = {"detection_accuracy": hits / total, "method": "largest increase in mean stage time vs baseline",
               "injected_ms": cfg["inject_ms"], "rps": cfg["rps"], "duration_s": cfg["dur"], "scenarios": report}
    atomic_write_json("results/validation.json", summary, indent=2)  # written only after ALL scenarios succeeded
    print("detection accuracy:", summary["detection_accuracy"])


def overhead(cfg):
    reps = cfg["reps"]
    runs = {"profiler_off": [], "profiler_on": []}
    for i in range(reps):
        order = [("profiler_off", "0"), ("profiler_on", "1")]
        if i % 2:
            order.reverse()
        for label, v in order:
            runs[label].append(run_one(label, {"PROFILER_ENABLED": v, "MAX_CONCURRENCY": "4"}, cfg)["throughput_tok_s"])
    off = sum(runs["profiler_off"]) / reps
    on = sum(runs["profiler_on"]) / reps
    if off <= 0:
        raise RuntimeError("throughput with the profiler OFF was 0 tokens/s, so the overhead cannot be computed "
                           "(no tokens were generated)")
    res = {"throughput_tok_s_off": off, "throughput_tok_s_on": on, "overhead_percent": (off - on) / off * 100,
           "reps": reps, "runs": runs,
           "note": "measures Prometheus export + span logging; cheap stage timers stay on in both modes"}
    atomic_write_json("results/overhead.json", res, indent=2)
    print(res)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in COMMANDS:
        print("usage: python -m experiments.run_experiments %s" % "|".join(COMMANDS), file=sys.stderr)
        return 2
    try:
        cfg = read_config()
    except ValueError as e:
        print("ERROR: %s" % e, file=sys.stderr)
        return 2
    try:
        {"validate": validate, "overhead": overhead}[argv[0]](cfg)
    except (RuntimeError, ValueError) as e:
        print("FAILED: %s" % e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
