import json, os
from analyzer.report import main as report_main
from analyzer.analyze import analyze, load_run
import pytest

STAGES = {"preprocess": .001, "tokenize": .01, "queue_wait": .02, "prefill": .1, "decode": .5, "detokenize": .001}


def write_run(tmp, n=10, tokens=8, backend="hf", failed=0, extra_lines=()):
    run = tmp / "run.jsonl"
    with open(run, "w") as f:
        for i in range(n):
            e2e = sum(STAGES.values()) + .01
            f.write(json.dumps({"ok": True, "t_start": i, "t_end": i + e2e, "e2e_s": e2e, "tokens": tokens,
                                "stages": STAGES, "error": ""}) + "\n")
        for i in range(failed):
            f.write(json.dumps({"ok": False, "t_start": i, "t_end": i + 1, "e2e_s": 1, "tokens": 0, "stages": {},
                                "error": "ConnectError: refused"}) + "\n")
        for line in extra_lines:
            f.write(line + "\n")
    meta = {"date_utc": "2026-11-15T09:00:00+00:00", "seed": 7, "target_rps": 0.5, "duration_s": 40, "max_new_tokens": 8,
            "prompt_mix": "mixed", "api": "native",
            "server": {"backend": backend, "model": "Qwen/Qwen2.5-0.5B-Instruct" if backend == "hf" else "mock-model",
                       "device": "cpu" if backend == "hf" else "mock", "max_concurrency": 3}}
    json.dump(meta, open(tmp / "run.meta.json", "w"))
    return run


def build(tmp, run, *args):
    out = tmp / "report.md"
    rc = report_main([str(run), "--out", str(out), *args])
    if rc == 2:   # no successful requests: written to report.failed.md so a previous valid report is never replaced
        assert not out.exists()
        out = tmp / "report.failed.md"
    return rc, out.read_text()


def test_labels_assumptions_and_config(tmp_path):
    rc, t = build(tmp_path, write_run(tmp_path), "--gpu-price", "3.5")
    assert rc == 0 and (tmp_path / "stage_share.png").exists()
    for s in ["Approximate server-side TTFT", "Average decode time per token", "NOT individual inter-token latency",
              "network_other is not pure network latency", "Estimated cost", "not actual billing", "ASSUMED GPU price",
              "Random seed: 7", "Server max concurrency: 3", "Qwen/Qwen2.5-0.5B-Instruct", "Device: cpu",
              "Assumed GPU price (USD/hour): 3.5", "Load test started (UTC)", "Workload: prompt mix: mixed",
              "Top 3 bottlenecks"]:
        assert s in t, s
    assert "SIMULATED" not in t


def test_mock_run_is_clearly_labelled(tmp_path):
    rc, t = build(tmp_path, write_run(tmp_path, backend="mock"))
    assert "SIMULATED (mock) backend" in t and "NOT real LLM or GPU benchmark results" in t


def test_failed_requests_are_visible(tmp_path):
    rc, t = build(tmp_path, write_run(tmp_path, failed=3))
    assert "3 of 13 requests FAILED" in t and "ConnectError: refused" in t and "Successful / failed requests: 10 / 3" in t


def test_stale_memory_and_profile_files_are_not_used(tmp_path):
    run = write_run(tmp_path)
    old = os.path.getmtime(run) - 500
    mem = {"backend": "hf", "model": "OLD-MODEL", "device": "cpu", "dtype": "float32", "weights_bytes": 1,
           "kv_bytes_per_token": 1, "kv_bytes_per_1k_tokens": 1, "process_rss_bytes": 1, "peak_rss_bytes": None}
    for name, content in (("memory.json", json.dumps(mem)), ("profile_top_ops.txt", "OLD PROFILE"),
                          ("collect_status.json", json.dumps({"memory": {"status": "ok"}, "profile": {"status": "ok"}}))):
        p = tmp_path / name
        p.write_text(content)
        os.utime(p, (old, old))
    rc, t = build(tmp_path, run)
    assert "OLD-MODEL" not in t and "OLD PROFILE" not in t and "Memory breakdown" not in t
    assert "No fresh collection status" in t


def test_fresh_memory_is_used_and_labelled_estimate(tmp_path):
    run = write_run(tmp_path)
    mem = {"backend": "hf", "model": "M", "device": "cpu", "dtype": "float32", "weights_bytes": 2e9,
           "kv_bytes_per_token": 12288, "kv_bytes_per_1k_tokens": 12582912, "process_rss_bytes": 3e9, "peak_rss_bytes": None}
    (tmp_path / "memory.json").write_text(json.dumps(mem))
    (tmp_path / "collect_status.json").write_text(json.dumps({"memory": {"status": "ok"}, "profile": {"status": "failed", "error": "boom"}}))
    rc, t = build(tmp_path, run)
    assert "Estimated KV cache" in t and "/ unavailable" in t   # None shown as unavailable, not 0
    assert "COLLECTION FAILED" in t.upper() or "collection FAILED" in t


def test_empty_file_does_not_crash(tmp_path):
    run = tmp_path / "run.jsonl"
    run.write_text("")
    rc, t = build(tmp_path, run)
    assert rc == 2 and "No successful requests" in t


def test_malformed_lines_are_skipped_and_counted(tmp_path):
    run = write_run(tmp_path, extra_lines=["{not json", "[1,2]", '{"ok": true, "e2e_s": "x"}', ""])
    rc, t = build(tmp_path, run)
    assert rc == 0 and "3 malformed line(s)" in t


def test_zero_tokens_zero_throughput_does_not_crash(tmp_path):
    rc, t = build(tmp_path, write_run(tmp_path, tokens=0))
    assert rc == 0 and "n/a (no tokens were generated)" in t and "Throughput: 0.00 tokens/s" in t


def test_analyze_zero_tokens_and_load_run_missing_file(tmp_path):
    recs = load_run(write_run(tmp_path, tokens=0))["ok"]
    res = analyze(recs)
    assert res["throughput_tok_s"] == 0 and res["cost_per_1M_tokens_usd"] is None
    with pytest.raises(FileNotFoundError):
        load_run(str(tmp_path / "nope.jsonl"))
