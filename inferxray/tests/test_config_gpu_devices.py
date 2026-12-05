import threading, types
import pytest
from server import backends
from server.backends import HFBackend, parse_device
from server.config import env_float, env_int
from server.gpu import resolve_nvml_target, run_poller


# ---------- environment parsing ----------
def test_env_int_validation():
    assert env_int("A", 4, 1, environ={}) == 4
    assert env_int("A", 4, 1, environ={"A": " 7 "}) == 7
    with pytest.raises(ValueError, match="MAX_CONCURRENCY"):
        env_int("MAX_CONCURRENCY", 4, 1, environ={"MAX_CONCURRENCY": "0"})   # 0 would block every request forever
    with pytest.raises(ValueError, match="integer"):
        env_int("A", 4, 1, environ={"A": "two"})


def test_env_float_validation():
    assert env_float("A", 0.0, 0, environ={"A": "12.5"}) == 12.5
    for bad in ("x", "-1", "nan", "inf"):
        with pytest.raises(ValueError):
            env_float("A", 0.0, 0, environ={"A": bad})


# ---------- device selection ----------
def fake_torch(available=True, count=2, current=0):
    calls = {"sync": [], "alloc": [], "reserved": [], "maxalloc": [], "ctx": []}

    class Ctx:
        def __init__(self, i): calls["ctx"].append(i)
        def __enter__(self): return self
        def __exit__(self, *a): return False

    cuda = types.SimpleNamespace(
        is_available=lambda: available, device_count=lambda: count, current_device=lambda: current,
        synchronize=lambda i=None: calls["sync"].append(i),
        memory_allocated=lambda i=None: calls["alloc"].append(i) or 11,
        memory_reserved=lambda i=None: calls["reserved"].append(i) or 22,
        max_memory_allocated=lambda i=None: calls["maxalloc"].append(i) or 33,
        get_device_name=lambda i=None: "Fake GPU %s" % i, device=Ctx)
    return types.SimpleNamespace(cuda=cuda, float16="f16", float32="f32"), calls


def test_parse_device_values():
    t, _ = fake_torch(count=2, current=1)
    assert parse_device(None, t) == "cuda:1"                 # auto: the current CUDA device, written explicitly
    assert parse_device(" CUDA ", t) == "cuda:1"
    assert parse_device("cuda:0", t) == "cuda:0"
    assert parse_device("CPU", t) == "cpu"
    assert parse_device(None, fake_torch(available=False)[0]) == "cpu"


def test_parse_device_errors():
    t, _ = fake_torch(count=2)
    with pytest.raises(RuntimeError, match="only 2 CUDA device"):
        parse_device("cuda:5", t)
    for bad in ("gpu", "cuda:abc", "cuda:", "cuda:-1", "cuda0", ""):
        with pytest.raises(ValueError, match="Invalid DEVICE"):
            parse_device(bad, t)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        parse_device("cuda:0", fake_torch(available=False)[0])


def make_hf(device_index, torch):
    """An HFBackend without loading a model (only the attributes that sync/memory/context use)."""
    b = object.__new__(HFBackend)
    b.torch, b.model_name = torch, "fake-model"
    b.device = "cpu" if device_index is None else "cuda:%d" % device_index
    b.device_index = device_index

    class P:
        def element_size(self): return 2
        def numel(self): return 10
        dtype = "float16"

    b.model = types.SimpleNamespace(
        config=types.SimpleNamespace(num_hidden_layers=2, num_attention_heads=4, hidden_size=64, num_key_value_heads=2),
        parameters=lambda: iter([P()]))
    return b


def test_cuda_sync_and_memory_use_the_configured_device_not_gpu0():
    t, calls = fake_torch(count=3)
    b = make_hf(2, t)
    b._sync()
    assert calls["sync"] == [2]
    mem = b.memory()
    assert calls["alloc"] == [2] and calls["reserved"] == [2] and calls["maxalloc"] == [2]
    assert mem["cuda_device_index"] == 2 and mem["cuda_device_name"] == "Fake GPU 2"
    assert mem["cuda_allocated_bytes"] == 11 and mem["kv_cache_is_estimate"] is True
    assert b.gpu_index == 2


def test_worker_thread_work_runs_inside_the_configured_device_context():
    t, calls = fake_torch(count=2)
    b = make_hf(1, t)
    with b._device_ctx():
        pass
    assert calls["ctx"] == [1]


def test_cpu_backend_has_no_cuda_calls_and_no_gpu_index():
    t, calls = fake_torch()
    b = make_hf(None, t)
    b._sync()
    with b._device_ctx():
        pass
    assert calls["sync"] == [] and calls["ctx"] == [] and b.gpu_index is None
    assert "cuda_allocated_bytes" not in b.memory()
    assert backends.MockBackend().gpu_index is None


# ---------- GPU poller ----------
def test_nvml_target_follows_cuda_visible_devices(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert resolve_nvml_target(0, visible_devices=None) == ("index", 0)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert resolve_nvml_target(1) == ("index", 3)                 # read from the environment when not passed
    assert resolve_nvml_target(1, visible_devices="") == ("index", 1)
    assert resolve_nvml_target(0, visible_devices="3,5") == ("index", 3)
    assert resolve_nvml_target(1, visible_devices="3, 5") == ("index", 5)
    assert resolve_nvml_target(0, visible_devices="GPU-abc,GPU-def") == ("uuid", "GPU-abc")
    assert resolve_nvml_target(4, visible_devices="0,1") == ("index", 4)       # cannot map: fall back


class FakeNvml:
    def __init__(self, fail_init=False, fail_device=False):
        self.fail_init, self.fail_device = fail_init, fail_device
        self.handle = None
        self.shutdown_called = False

    def nvmlInit(self):
        if self.fail_init:
            raise RuntimeError("no driver")

    def nvmlDeviceGetHandleByIndex(self, i):
        if self.fail_device:
            raise RuntimeError("bad index")
        self.handle = ("index", i); return self.handle

    def nvmlDeviceGetHandleByUUID(self, u):
        self.handle = ("uuid", u); return self.handle

    def nvmlDeviceGetUtilizationRates(self, h): return types.SimpleNamespace(gpu=55)
    def nvmlDeviceGetMemoryInfo(self, h): return types.SimpleNamespace(used=1234)
    def nvmlDeviceGetPowerUsage(self, h): return 150000
    def nvmlShutdown(self): self.shutdown_called = True


class Gauge:
    value = None
    def set(self, v): self.value = v


def test_poller_monitors_the_model_gpu_and_shuts_nvml_down(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    nvml, stop = FakeNvml(), threading.Event()
    stop.set()                                   # one poll, then a clean stop
    u, m, p = Gauge(), Gauge(), Gauge()
    assert run_poller(stop, 1, u, m, p, nvml=nvml) == "stopped"
    assert nvml.handle == ("index", 1) and (u.value, m.value, p.value) == (55, 1234, 150.0)
    assert nvml.shutdown_called


def test_poller_does_nothing_without_a_gpu_backend_or_nvml():
    u = Gauge()
    assert run_poller(threading.Event(), None, u, u, u, nvml=FakeNvml()) == "no-gpu-backend"
    assert run_poller(threading.Event(), 0, u, u, u, nvml=FakeNvml(fail_init=True)) == "nvml-unavailable"
    n = FakeNvml(fail_device=True)
    assert run_poller(threading.Event(), 7, u, u, u, nvml=n) == "no-such-device" and n.shutdown_called
    assert u.value is None                        # gauges stay empty instead of showing an unrelated GPU
