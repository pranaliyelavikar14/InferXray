import json, os, types
import pytest

pytest.importorskip("httpx")
from loadgen import load_test
from scripts import collect_extras


# ---------- load generator ----------
@pytest.mark.parametrize("args", [["--rps", "0"], ["--rps", "-1"], ["--rps", "nan"], ["--rps", "abc"], ["--duration", "0"],
                                  ["--max-new", "0"], ["--url", "localhost:8000"], ["--url", "ftp://x"],
                                  ["--api", "openai"], ["--mix", "huge"], ["--out", " "]])
def test_load_test_rejects_invalid_arguments(args):
    with pytest.raises(SystemExit):
        load_test.parse_args(args)


def test_load_test_accepts_valid_arguments():
    a = load_test.parse_args(["--url", "http://localhost:8000/", "--rps", "0.5", "--api", "openai", "--model", "m"])
    assert a.url == "http://localhost:8000" and a.rps == 0.5


def rec(ok, err=""):
    return {"ok": ok, "t_start": 0, "t_end": 1, "e2e_s": 1, "tokens": 3 if ok else 0, "stages": {}, "error": err}


def test_all_failed_run_does_not_overwrite_previous_results(tmp_path):
    out = tmp_path / "run.jsonl"
    load_test.write_results(str(out), [rec(True)], {"seed": 1})
    good, meta = out.read_text(), (tmp_path / "run.meta.json").read_text()
    written = load_test.write_results(str(out), [rec(False, "ConnectError")], {"seed": 2})
    assert written == str(out) + ".failed"
    assert out.read_text() == good and (tmp_path / "run.meta.json").read_text() == meta
    assert "ConnectError" in (tmp_path / "run.jsonl.failed").read_text()


def test_partial_failure_still_writes_the_run_and_meta(tmp_path):
    out = tmp_path / "sub" / "run.jsonl"
    assert load_test.write_results(str(out), [rec(True), rec(False, "x")], {"seed": 3}) == str(out)
    assert len(out.read_text().splitlines()) == 2
    assert json.loads((tmp_path / "sub" / "run.meta.json").read_text())["seed"] == 3
    assert not [f for f in os.listdir(out.parent) if f.startswith(".tmp_")]


# ---------- collect_extras ----------
class Resp:
    def __init__(self, status=200, body=None, text_ok=True):
        self.status_code, self._body, self._ok = status, body, text_ok

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("HTTP %d" % self.status_code)

    def json(self):
        if not self._ok:
            raise ValueError("not json")
        return self._body


def run_collect(monkeypatch, tmp_path, get, post):
    monkeypatch.setattr(collect_extras.httpx, "get", lambda *a, **k: get)
    monkeypatch.setattr(collect_extras.httpx, "post", lambda *a, **k: post)
    rc = collect_extras.main(["--url", "http://x", "--out-dir", str(tmp_path)])
    return rc, json.loads((tmp_path / "collect_status.json").read_text())


def test_collect_ok_on_mock_style_responses(monkeypatch, tmp_path):
    rc, st = run_collect(monkeypatch, tmp_path, Resp(body={"backend": "mock"}),
                         Resp(501, {"available": False, "reason": "no profiling on mock"}))
    assert rc == 0 and st["memory"]["status"] == "ok"
    assert st["profile"] == {"status": "unavailable", "reason": "no profiling on mock"}
    assert json.loads((tmp_path / "memory.json").read_text())["backend"] == "mock"
    assert not (tmp_path / "profile_top_ops.txt").exists()


@pytest.mark.parametrize("body", [[1, 2], "text", None, {"no_backend": 1}, {"backend": 5}])
def test_collect_rejects_invalid_memory_structure_and_keeps_old_file(monkeypatch, tmp_path, body):
    (tmp_path / "memory.json").write_text('{"backend": "hf", "old": true}')
    rc, st = run_collect(monkeypatch, tmp_path, Resp(body=body), Resp(501, {"reason": "x"}))
    assert rc == 3 and st["memory"]["status"] == "failed"
    assert json.loads((tmp_path / "memory.json").read_text())["old"] is True     # nothing half-written or replaced


def test_collect_non_json_memory_body_is_a_failure_not_a_crash(monkeypatch, tmp_path):
    rc, st = run_collect(monkeypatch, tmp_path, Resp(text_ok=False), Resp(501, ["not", "an", "object"]))
    assert rc == 3 and "not valid JSON" in st["memory"]["error"]
    assert st["profile"]["status"] == "unavailable"            # 501 with a non-object body still handled


@pytest.mark.parametrize("body", [[1], "x", {"top_ops": 5}, {"top_ops": ["a"]}])
def test_collect_rejects_invalid_profile_structure(monkeypatch, tmp_path, body):
    rc, st = run_collect(monkeypatch, tmp_path, Resp(body={"backend": "hf"}), Resp(200, body))
    assert rc == 3 and st["profile"]["status"] == "failed"
    assert not (tmp_path / "profile_top_ops.txt").exists()


def test_collect_valid_profile_writes_file_and_records_missing_trace(monkeypatch, tmp_path):
    rc, st = run_collect(monkeypatch, tmp_path, Resp(body={"backend": "hf"}),
                         Resp(200, {"top_ops": "op table", "chrome_trace": "/nope/trace.json", "trace_error": 7}))
    assert rc == 0 and (tmp_path / "profile_top_ops.txt").read_text() == "op table"
    assert st["profile"]["trace_file"] is None and st["profile"]["trace_error"] is None and "note" in st["profile"]
