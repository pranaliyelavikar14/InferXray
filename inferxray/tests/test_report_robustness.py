"""Supplementary files must be validated before use, and a failed run must never destroy a previous valid report."""
import json, os
import pytest
from analyzer import report
from analyzer.analyze import load_run
from test_report import build, write_run


def put(tmp, name, content, newer=True):
    p = tmp / name
    p.write_text(content if isinstance(content, str) else json.dumps(content))
    return p


@pytest.mark.parametrize("meta", [[1, 2], "text", 5, None, {"server": "hf"}, {"server": [1]}, {"server": {"backend": 7}}])
def test_malformed_meta_json_is_ignored(tmp_path, meta):
    run = write_run(tmp_path)
    (tmp_path / "run.meta.json").write_text(json.dumps(meta))
    rc, t = build(tmp_path, run)
    assert rc == 0 and "Benchmark configuration" in t


def test_meta_with_wrong_types_does_not_crash(tmp_path):
    run = write_run(tmp_path)
    (tmp_path / "run.meta.json").write_text(json.dumps({"seed": {"a": 1}, "target_rps": [1], "server": {"model": ["x"]}}))
    rc, t = build(tmp_path, run)
    assert rc == 0 and "Random seed: not recorded" in t


@pytest.mark.parametrize("mem", [[1], "x", 3, {"backend": "hf"},
                                 {"backend": "hf", "model": 5, "device": None, "dtype": [], "weights_bytes": "big",
                                  "kv_bytes_per_token": "n/a", "kv_bytes_per_1k_tokens": None,
                                  "process_rss_bytes": "1", "peak_rss_bytes": float("nan")},
                                 {"backend": "hf", "cuda_max_allocated_bytes": "x", "cuda_device_name": {"a": 1}}])
def test_malformed_memory_json_never_crashes(tmp_path, mem):
    run = write_run(tmp_path)
    (tmp_path / "memory.json").write_text(json.dumps(mem))
    rc, t = build(tmp_path, run)
    assert rc == 0 and "Summary" in t
    if isinstance(mem, dict) and mem.get("backend") == "hf":
        assert "Estimated KV cache" in t and "unavailable" in t


@pytest.mark.parametrize("status", [[1], "x", {"memory": "ok", "profile": 5}, {"memory": [], "profile": {"status": 3}},
                                    {"profile": {"status": "failed", "error": {"a": 1}}}])
def test_malformed_collect_status_never_crashes(tmp_path, status):
    run = write_run(tmp_path)
    (tmp_path / "collect_status.json").write_text(json.dumps(status))
    rc, t = build(tmp_path, run)
    assert rc == 0 and "Data collection status" in t


def test_profile_text_with_bad_bytes_and_non_dict_profile_status(tmp_path):
    run = write_run(tmp_path)
    (tmp_path / "profile_top_ops.txt").write_bytes(b"op table \xff\xfe broken")
    (tmp_path / "collect_status.json").write_text(json.dumps({"profile": "ok"}))
    rc, t = build(tmp_path, run)
    assert rc == 0 and "op table" in t and "No Chrome trace file" in t


def test_failed_run_does_not_overwrite_previous_valid_report(tmp_path):
    rc, good = build(tmp_path, write_run(tmp_path))
    assert rc == 0
    png_before = (tmp_path / "stage_share.png").read_bytes()
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"ok": False, "t_start": 0, "t_end": 1, "e2e_s": 1, "tokens": 0, "stages": {},
                               "error": "ConnectError: refused"}) + "\n")
    out = tmp_path / "report.md"
    assert report.main([str(bad), "--out", str(out)]) == 2
    assert out.read_text() == good                                  # previous valid report untouched
    assert (tmp_path / "stage_share.png").read_bytes() == png_before
    failed = (tmp_path / "report.failed.md").read_text()
    assert "No successful requests" in failed and "ConnectError: refused" in failed


def test_report_survives_chart_failure(tmp_path, monkeypatch):
    def boom(rows, path):
        raise RuntimeError("no matplotlib")
    monkeypatch.setattr(report, "chart", boom)
    rc, t = build(tmp_path, write_run(tmp_path))
    assert rc == 0 and "Chart not created" in t and "![stage share]" not in t
    assert not (tmp_path / "stage_share.png").exists()
    assert not [f for f in os.listdir(tmp_path) if f.startswith(".tmp_")]     # no temp files left


def test_missing_input_file_is_a_clean_error(tmp_path):
    assert report.main([str(tmp_path / "nope.jsonl"), "--out", str(tmp_path / "r.md")]) == 1


@pytest.mark.parametrize("args", [["--gpu-price", "-1"], ["--sla", "0"], ["--sla", "-5"], ["--gpu-price", "nan"]])
def test_invalid_cli_values_are_rejected(tmp_path, args):
    with pytest.raises(SystemExit):
        report.main([str(write_run(tmp_path)), "--out", str(tmp_path / "r.md"), *args])


def test_source_name_and_final_trace_location(tmp_path):
    run = write_run(tmp_path)
    (tmp_path / "profile_top_ops.txt").write_text("op table")
    (tmp_path / "collect_status.json").write_text(json.dumps({"memory": {"status": "ok"},
        "profile": {"status": "ok", "trace_file": "results/.staging/trace.json"}}))
    out = tmp_path / "report.md"
    report.main([str(run), "--out", str(out), "--source-name", "results/run.jsonl"])
    t = out.read_text()
    assert "from `results/run.jsonl`" in t and "`results/trace.json`" in t and ".staging" not in t


def test_bad_stage_values_and_nonsense_records_are_skipped_not_fatal(tmp_path):
    lines = [json.dumps({"ok": True, "t_start": 0, "t_end": 1, "e2e_s": 1, "tokens": 5, "stages": {"decode": "x", "prefill": -1, "tokenize": 0.1}}),
             json.dumps({"ok": True, "t_start": 0, "t_end": 1, "e2e_s": 1, "tokens": -5, "stages": {}}),       # negative tokens
             json.dumps({"ok": True, "t_start": 5, "t_end": 1, "e2e_s": 1, "tokens": 5, "stages": {}}),        # ends before it starts
             '{"ok": true, "t_start": 0, "t_end": 1, "e2e_s": NaN, "tokens": 5}']                               # NaN
    p = tmp_path / "run.jsonl"
    p.write_text("\n".join(lines) + "\n")
    run = load_run(str(p))
    assert len(run["ok"]) == 1 and run["malformed"] == 3
    assert run["ok"][0]["stages"] == {"tokenize": 0.1}
    rc, t = build(tmp_path, p)
    assert rc == 0 and "3 malformed line(s)" in t
