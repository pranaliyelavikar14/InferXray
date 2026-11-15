"""validate: inject known bottlenecks and check the analyzer localises each one (vs a baseline run).
overhead: compare throughput with profiler export/logging on vs off (REPS repetitions, alternating order).
Env: RPS, DUR, MAXNEW, REPS, INJECT_MS, BACKEND, MODEL_NAME.
Usage: python -m experiments.run_experiments validate|overhead"""
import json, os, sys
from analyzer.analyze import analyze, diff_stages, load
from experiments.common import run_load, server

RPS, DUR, MAXNEW = os.getenv("RPS", "0.5"), os.getenv("DUR", "40"), os.getenv("MAXNEW", "8")
REPS = int(os.getenv("REPS", "1"))
INJ = os.getenv("INJECT_MS", "400")
SCENARIOS = [
    ("baseline", {"MAX_CONCURRENCY": "4"}, None),
    ("slow_tokenizer", {"MAX_CONCURRENCY": "4", "INJECT_SLOW_TOKENIZER_MS": INJ}, "tokenize"),
    ("cpu_preprocess", {"MAX_CONCURRENCY": "4", "INJECT_CPU_PREPROCESS_MS": INJ}, "preprocess"),
    ("serialized_queue", {"MAX_CONCURRENCY": "1"}, "queue_wait"),
]


def run_one(name, env):
    with server(name, env) as url:
        out = f"results/{name}.jsonl"
        run_load(url, RPS, DUR, MAXNEW, out)
        return analyze(load(out))


def validate():
    results, report, hits, total = {}, [], 0, 0
    for name, env, expected in SCENARIOS:
        results[name] = run_one(name, env)
    base = results["baseline"]
    for name, env, expected in SCENARIOS[1:]:
        d = diff_stages(base, results[name])
        got = d[0]["stage"]
        total += 1; hits += got == expected
        report.append({"scenario": name, "expected_stage": expected, "detected_stage": got,
                       "detected_correctly": got == expected, "injected_stage_in_top3_by_share": expected in results[name]["top3"],
                       "stage_deltas_s": {r["stage"]: round(r["delta_s"], 4) for r in d}})
        print(report[-1])
    summary = {"detection_accuracy": hits / total, "method": "largest increase in mean stage time vs baseline",
               "injected_ms": INJ, "rps": RPS, "duration_s": DUR, "scenarios": report}
    json.dump(summary, open("results/validation.json", "w"), indent=2)
    print("detection accuracy:", summary["detection_accuracy"])


def overhead():
    runs = {"profiler_off": [], "profiler_on": []}
    for i in range(REPS):
        order = [("profiler_off", "0"), ("profiler_on", "1")]
        if i % 2:
            order.reverse()
        for label, v in order:
            runs[label].append(run_one(label, {"PROFILER_ENABLED": v, "MAX_CONCURRENCY": "4"})["throughput_tok_s"])
    off = sum(runs["profiler_off"]) / REPS
    on = sum(runs["profiler_on"]) / REPS
    res = {"throughput_tok_s_off": off, "throughput_tok_s_on": on, "overhead_percent": (off - on) / off * 100,
           "reps": REPS, "runs": runs,
           "note": "measures Prometheus export + span logging; cheap stage timers stay on in both modes"}
    json.dump(res, open("results/overhead.json", "w"), indent=2)
    print(res)


if __name__ == "__main__":
    {"validate": validate, "overhead": overhead}[sys.argv[1]]()
