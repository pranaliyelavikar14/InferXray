import json, socket, subprocess, types
import pytest
from experiments import common, compare, run_experiments, sweep
from scripts import clean_results, run_all


# ---------- server helper: port conflicts and lifecycle ----------
def listening_socket():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    return s, s.getsockname()[1]


def test_port_in_use_detects_a_listener_and_a_free_port():
    s, port = listening_socket()
    try:
        assert common.port_in_use(port)
    finally:
        s.close()
    assert common.wait_port_free(port, timeout=3)


def test_server_refuses_a_busy_port_before_starting_anything(tmp_path, monkeypatch):
    s, port = listening_socket()
    started = []
    monkeypatch.setattr(common.subprocess, "Popen", lambda *a, **k: started.append(1))
    try:
        with pytest.raises(RuntimeError, match="already in use"):
            with common.server("x", port=port, results_dir=str(tmp_path)):
                pass
    finally:
        s.close()
    assert started == []                 # no server was launched, so we can never measure a foreign server


def test_server_rejects_invalid_port(tmp_path):
    for bad in (0, 70000, -1):
        with pytest.raises(ValueError):
            with common.server("x", port=bad, results_dir=str(tmp_path)):
                pass


class FakeProc:
    def __init__(self, hang=False, exited=None):
        self.hang, self.code, self.log = hang, exited, []

    def poll(self): return self.code

    @property
    def returncode(self): return self.code
    def terminate(self): self.log.append("terminate")
    def kill(self): self.log.append("kill"); self.code = -9

    def wait(self, timeout=None):
        self.log.append("wait")
        if self.hang and "kill" not in self.log:
            raise subprocess.TimeoutExpired("x", timeout)
        self.code = self.code if self.code is not None else 0


def test_stop_process_terminates_then_kills_a_hanging_process():
    p = FakeProc(hang=True)
    common.stop_process(p, grace=0.01)
    assert p.log[:2] == ["terminate", "wait"] and "kill" in p.log and p.code == -9


def test_stop_process_leaves_an_exited_process_alone():
    p = FakeProc(exited=0)
    common.stop_process(p)
    assert p.log == []


def test_server_closes_log_and_stops_process_even_when_startup_fails(tmp_path, monkeypatch):
    proc = FakeProc()
    monkeypatch.setattr(common.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(common, "port_in_use", lambda *a, **k: False)
    def fail(*a, **k):
        raise RuntimeError("server not ready")
    monkeypatch.setattr(common, "wait_ready", fail)
    with pytest.raises(RuntimeError, match="not ready"):
        with common.server("x", port=8123, results_dir=str(tmp_path)):
            pass
    assert "terminate" in proc.log
    (tmp_path / "x_server.log").unlink()          # would fail on Windows if the log file were still open


def test_wait_ready_reports_early_exit_with_log_tail(tmp_path):
    log = tmp_path / "s.log"
    log.write_text("line1\nboom: traceback\n")
    with pytest.raises(RuntimeError, match="boom: traceback"):
        common.wait_ready(FakeProc(exited=1), 9, str(log), timeout=5)


def test_only_our_server_counts_as_ready():
    R = lambda code, body, ok=True: types.SimpleNamespace(status_code=code, json=(lambda: body) if ok else (lambda: (_ for _ in ()).throw(ValueError())))
    assert common._is_our_server(R(200, {"ok": True, "backend": "mock"}))
    assert not common._is_our_server(R(200, {"ok": True}))            # some other app that also answers /health
    assert not common._is_our_server(R(200, [1]))
    assert not common._is_our_server(R(500, {"ok": True, "backend": "x"}))
    assert not common._is_our_server(R(200, None, ok=False))


def test_run_load_rejects_bad_numbers():
    for args in ((0, 10, 8), (1, 0, 8), (1, 10, 0)):
        with pytest.raises(ValueError):
            common.run_load("http://x", *args, out="o.jsonl")


# ---------- experiment scripts: input validation ----------
def test_run_experiments_config_defaults_and_validation():
    cfg = run_experiments.read_config({})
    assert cfg["rps"] == 0.5 and cfg["dur"] == 40 and cfg["maxnew"] == 8 and cfg["reps"] == 1
    for bad in ({"RPS": "0"}, {"RPS": "x"}, {"DUR": "0"}, {"DUR": "1.5"}, {"MAXNEW": "0"}, {"REPS": "0"},
                {"INJECT_MS": "-5"}, {"PORT": "70000"}, {"MAXNEW": "999"}):
        with pytest.raises(ValueError):
            run_experiments.read_config(bad)


def test_run_experiments_main_usage_errors():
    assert run_experiments.main([]) == 2
    assert run_experiments.main(["nonsense"]) == 2
    assert run_experiments.main(["validate", "extra"]) == 2


def test_run_experiments_bad_env_is_exit_2(monkeypatch):
    monkeypatch.setenv("RPS", "0")
    assert run_experiments.main(["validate"]) == 2


@pytest.mark.parametrize("args", [[], ["--rps", "0"], ["--rps", "-1"], ["--rps", "0.1", "0.1"], ["--rps", "1", "--duration", "0"],
                                  ["--rps", "1", "--max-new", "0"], ["--rps", "1", "--label", "../evil"],
                                  ["--rps", "1", "--label", "a b"], ["--rps", "1", "--sla", "0"],
                                  ["--rps", "1", "--gpu-price", "-1"], ["--rps", "1", "--url", "nohost"],
                                  ["--rps", "1", "--api", "openai"], ["--rps", "1", "--port", "99999"]])
def test_sweep_rejects_invalid_arguments(args):
    with pytest.raises(SystemExit):
        sweep.parse_args(args)


def test_sweep_accepts_valid_arguments():
    a = sweep.parse_args(["--rps", "0.1", "0.2", "--label", "vllm_1.0", "--url", "http://h:8001/", "--api", "openai", "--model", "m"])
    assert a.rps == [0.1, 0.2] and a.url == "http://h:8001"


# ---------- compare ----------
def sweep_file(path, rows, label="ours"):
    path.write_text(json.dumps({"label": label, "rows": rows}))
    return str(path)


def test_compare_skips_bad_files_and_failed_rows(tmp_path):
    good = sweep_file(tmp_path / "a.json", [{"status": "ok", "throughput_tok_s": 5, "e2e_p95_s": 1.0},
                                            {"status": "failed", "error": "x"}, {"throughput_tok_s": "x", "e2e_p95_s": 1}])
    broken = tmp_path / "b.json"; broken.write_text("{nope")
    wrong = tmp_path / "c.json"; wrong.write_text("[1, 2]")
    allfailed = sweep_file(tmp_path / "d.json", [{"status": "failed"}])
    out = tmp_path / "out" / "cmp.png"
    rc = compare.main([good, str(broken), str(wrong), allfailed, str(tmp_path / "missing.json"), "--out", str(out)])
    assert rc == 3 and out.exists() and out.stat().st_size > 0      # plotted what was usable, reported the rest


def test_compare_with_nothing_usable_fails_cleanly(tmp_path):
    out = tmp_path / "cmp.png"
    assert compare.main([str(tmp_path / "missing.json"), "--out", str(out)]) == 1 and not out.exists()


def test_compare_all_good_returns_0(tmp_path):
    f = sweep_file(tmp_path / "a.json", [{"throughput_tok_s": 5, "e2e_p95_s": 1.0}, {"throughput_tok_s": 9, "e2e_p95_s": 2.0}])
    assert compare.main([f, "--out", str(tmp_path / "c.png")]) == 0


# ---------- clean_results ----------
def test_clean_results_handles_missing_folder_and_keeps_gitkeep(tmp_path):
    assert clean_results.clean(str(tmp_path / "nope")) is None
    d = tmp_path / "results"; d.mkdir()
    (d / ".gitkeep").write_text(""); (d / "run.jsonl").write_text("x")
    (d / ".staging").mkdir(); (d / ".staging" / "f").write_text("x")
    (d / "last_failed_run").mkdir()
    (d / "my_notes").mkdir()                                       # not ours: must survive
    assert clean_results.clean(str(d)) == 3
    assert sorted(p.name for p in d.iterdir()) == [".gitkeep", "my_notes"]


# ---------- run_all: staging and promotion ----------
def make_dir(path, files):
    path.mkdir(parents=True, exist_ok=True)
    for n, c in files.items():
        (path / n).write_text(c)
    return str(path)


def test_promote_replaces_old_run_and_removes_stale_managed_files(tmp_path):
    final = make_dir(tmp_path / "results", {"run.jsonl": "OLD", "memory.json": "OLD MEMORY", "trace.json": "OLD TRACE",
                                            "report.md": "OLD", "sweep_ours.json": "keep me", ".gitkeep": ""})
    staging = make_dir(tmp_path / "results" / ".staging", {"run.jsonl": "NEW", "report.md": "NEW"})
    run_all.promote(staging, final)
    names = sorted(p.name for p in (tmp_path / "results").iterdir())
    assert (tmp_path / "results" / "run.jsonl").read_text() == "NEW" and (tmp_path / "results" / "report.md").read_text() == "NEW"
    assert "memory.json" not in names and "trace.json" not in names          # stale files of the old run are gone
    assert "sweep_ours.json" in names and ".gitkeep" in names                # unrelated results survive
    assert ".staging" not in names


def test_keep_failed_replaces_only_the_previous_failed_run(tmp_path):
    final = make_dir(tmp_path / "results", {"run.jsonl": "VALID"})
    failed = make_dir(tmp_path / "results" / "last_failed_run", {"old.txt": "x"})
    staging = make_dir(tmp_path / "results" / ".staging", {"run.jsonl.failed": "err"})
    run_all.keep_failed(staging, failed)
    assert (tmp_path / "results" / "run.jsonl").read_text() == "VALID"
    assert sorted(p.name for p in (tmp_path / "results" / "last_failed_run").iterdir()) == ["run.jsonl.failed"]


@pytest.mark.parametrize("args", [["--rps", "0"], ["--duration", "0"], ["--max-new", "-1"], ["--sla", "0"],
                                  ["--concurrency", "0"], ["--mix", "huge"], ["--port", "0"], ["--port", "70000"],
                                  ["--gpu-price", "-1"], ["--rps", "abc"]])
def test_run_all_rejects_invalid_arguments(args, monkeypatch):
    for k in ("RPS", "DUR", "MAXNEW", "MIX", "SEED", "GPU_PRICE", "SLA", "MAX_CONCURRENCY", "PORT"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(SystemExit):
        run_all.parse_args(args)


def test_run_all_invalid_env_default_is_rejected(monkeypatch):
    monkeypatch.setenv("RPS", "fast")
    with pytest.raises(SystemExit):
        run_all.parse_args([])


def test_run_all_defaults(monkeypatch):
    for k in ("RPS", "DUR", "MAXNEW", "MIX", "SEED", "GPU_PRICE", "SLA", "MAX_CONCURRENCY", "PORT"):
        monkeypatch.delenv(k, raising=False)
    a = run_all.parse_args([])
    assert (a.rps, a.duration, a.max_new, a.port, a.concurrency) == (0.2, 40, 8, 8000, 2)
