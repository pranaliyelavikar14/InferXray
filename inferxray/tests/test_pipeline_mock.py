import os, sys, threading, types
import pytest

# Environment (BACKEND=mock, private RESULTS_DIR / SPAN_LOG) is prepared and restored by tests/conftest.py.
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY
import server.app as appmod
import server.backends as backends
from server.app import app


def val(name):
    return REGISTRY.get_sample_value(name) or 0.0


def test_endpoints_and_valid_request():
    with TestClient(app) as c:
        h = c.get("/health").json()
        assert h["backend"] == "mock" and h["supports_profiling"] is False and h["gpu_index"] is None
        r = c.post("/generate", json={"prompt": "hello world", "max_new_tokens": 5})
        assert r.status_code == 200
        d = r.json()
        assert set(d["stages"]) == {"preprocess", "tokenize", "queue_wait", "prefill", "decode", "detokenize"}
        assert d["tokens"] == 5 and d["ttft_s"] > 0
        assert "llm_stage_seconds" in c.get("/metrics/").text
        assert c.get("/memory").json()["backend"] == "mock"
    assert os.path.getsize(os.environ["SPAN_LOG"]) > 0
    assert val("llm_inflight_requests") == 0


def test_invalid_request_is_400_counted_as_rejected_not_error():
    with TestClient(app) as c:
        e0, r0 = val("llm_request_errors_total"), val("llm_request_rejected_total")
        assert c.post("/generate", json={"prompt": "x", "max_new_tokens": 0}).status_code == 400
        assert val("llm_request_rejected_total") == r0 + 1
        assert val("llm_request_errors_total") == e0       # 5xx counter untouched by 4xx
        assert val("llm_inflight_requests") == 0


def test_backend_failure_is_500_counts_error_and_inflight_returns_to_zero(monkeypatch):
    def boom(ids, n):
        raise RuntimeError("simulated backend failure")
    monkeypatch.setattr(appmod.backend, "infer", boom)
    with TestClient(app) as c:
        e0 = val("llm_request_errors_total")
        r = c.post("/generate", json={"prompt": "x", "max_new_tokens": 4})
        assert r.status_code == 500 and "simulated backend failure" in r.json()["detail"]
        assert val("llm_request_errors_total") == e0 + 1
        assert val("llm_inflight_requests") == 0


def test_profile_unavailable_on_mock():
    with TestClient(app) as c:
        r = c.post("/profile", json={"prompt": "x"})
        assert r.status_code == 501
        body = r.json()
        assert body["available"] is False and body["chrome_trace"] is None


class FakeProfilingBackend(backends.MockBackend):
    supports_profiling = True
    write_trace = False

    def profile(self, ids, max_new, trace_path):
        if self.write_trace:
            open(trace_path, "w").write("{}")
        return {"top_ops": "op table", "trace_written": self.write_trace, "error": None}


@pytest.mark.parametrize("write", [False, True])
def test_profile_returns_trace_path_only_if_file_exists(monkeypatch, write):
    fake = FakeProfilingBackend()
    fake.write_trace = write
    monkeypatch.setattr(appmod, "backend", fake)
    with TestClient(app) as c:
        body = c.post("/profile", json={"prompt": "x"}).json()
        assert body["available"] is True and body["top_ops"] == "op table"
        if write:
            assert body["chrome_trace"] and os.path.exists(body["chrome_trace"])
        else:
            assert body["chrome_trace"] is None


def test_invalid_backend_value_is_rejected(monkeypatch):
    monkeypatch.setenv("BACKEND", "moc")
    with pytest.raises(ValueError, match="Invalid BACKEND"):
        backends.make_backend()


def test_backend_value_is_normalised(monkeypatch):
    monkeypatch.setenv("BACKEND", " MOCK ")
    assert backends.make_backend().name == "mock"


def _fake_torch(monkeypatch, cuda):
    t = types.ModuleType("torch")
    t.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    monkeypatch.setitem(sys.modules, "torch", t)


def test_cuda_requested_but_unavailable_gives_clear_error(monkeypatch):
    _fake_torch(monkeypatch, cuda=False)
    monkeypatch.setenv("BACKEND", "hf")
    monkeypatch.setenv("DEVICE", "cuda")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        backends.make_backend()


def test_invalid_device_value(monkeypatch):
    _fake_torch(monkeypatch, cuda=False)
    monkeypatch.setenv("BACKEND", "hf")
    monkeypatch.setenv("DEVICE", "gpu")
    with pytest.raises(ValueError, match="Invalid DEVICE"):
        backends.make_backend()


def _fake_psutil(monkeypatch, **attrs):
    mi = types.SimpleNamespace(rss=100, **attrs)
    ps = types.SimpleNamespace(Process=lambda: types.SimpleNamespace(memory_info=lambda: mi))
    monkeypatch.setitem(sys.modules, "psutil", ps)


def test_windows_peak_memory_uses_peak_working_set(monkeypatch):
    _fake_psutil(monkeypatch, peak_wset=5000)
    monkeypatch.setattr(backends.sys, "platform", "win32")
    assert backends.peak_rss_bytes() == 5000


def test_windows_peak_memory_unavailable_is_none_not_zero(monkeypatch):
    _fake_psutil(monkeypatch)  # no peak_wset attribute
    monkeypatch.setattr(backends.sys, "platform", "win32")
    assert backends.peak_rss_bytes() is None


def test_gpu_poller_is_started_for_the_model_gpu_and_stopped_on_shutdown(monkeypatch):
    seen = {}

    def fake_poller(stop, gpu_index, util, mem, power):
        seen["gpu_index"] = gpu_index
        seen["started"] = True
        stop.wait(30)          # blocks until the server asks it to stop
        seen["stopped"] = True

    class OnGpu1(backends.MockBackend):
        gpu_index = 1

    monkeypatch.setattr(appmod, "run_poller", fake_poller)
    monkeypatch.setattr(appmod, "backend", OnGpu1())
    monkeypatch.setattr(appmod, "PROFILER_ON", True)
    with TestClient(app) as c:
        assert c.get("/health").json()["gpu_index"] == 1
        assert seen.get("started") and seen["gpu_index"] == 1   # the configured GPU, not always GPU 0
    assert seen.get("stopped")                                  # shutdown stopped it (no leaked thread)
    assert not [t for t in threading.enumerate() if t.name == "gpu-poller"]
