"""Model backends. 'hf' = real Hugging Face model. 'mock' = simulated model (sleeps) for fast pipeline tests.
Mock results must NEVER be used as real results in the report."""
import os
import sys
import time

VALID_BACKENDS = ("hf", "mock")


def rss_bytes():
    """Current resident memory of this process in bytes, or None if it cannot be measured."""
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        pass
    try:  # Linux fallback without psutil
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def peak_rss_bytes():
    """Peak resident memory of this process in bytes, or None when it cannot be measured reliably.
    Windows: peak working set via psutil. Linux: ru_maxrss (KB). macOS: ru_maxrss (bytes)."""
    if sys.platform.startswith("win"):
        try:
            import psutil
            v = getattr(psutil.Process().memory_info(), "peak_wset", None)
            return int(v) if v else None
        except Exception:
            return None
    try:
        import resource
        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(v) if sys.platform == "darwin" else int(v) * 1024
    except Exception:
        return None


class MockBackend:
    name = "mock"
    device = "mock"
    model_name = "mock-model"
    supports_profiling = False

    def __init__(self):
        self.prefill_base = float(os.getenv("MOCK_PREFILL_BASE_S", "0.01"))
        self.prefill_per_tok = float(os.getenv("MOCK_PREFILL_PER_TOKEN_S", "0.0005"))
        self.decode_per_tok = float(os.getenv("MOCK_DECODE_PER_TOKEN_S", "0.01"))

    def tokenize(self, text):
        return list(range(max(1, len(text.split()))))

    def prompt_len(self, ids):
        return len(ids)

    def infer(self, ids, max_new):
        t0 = time.perf_counter()
        time.sleep(self.prefill_base + self.prefill_per_tok * len(ids))
        prefill = time.perf_counter() - t0
        t1 = time.perf_counter()
        time.sleep(self.decode_per_tok * max(0, max_new - 1))
        decode = time.perf_counter() - t1
        t2 = time.perf_counter()
        text = " ".join(["tok"] * max_new)
        return text, max_new, prefill, decode, time.perf_counter() - t2

    def memory(self):
        return {"backend": "mock", "note": "SIMULATED backend, numbers are not real",
                "process_rss_bytes": rss_bytes(), "peak_rss_bytes": peak_rss_bytes()}

    def profile(self, ids, max_new, trace_path):
        raise NotImplementedError("profiling is not available with the mock backend")


class HFBackend:
    name = "hf"
    supports_profiling = True

    def __init__(self, model_name, device=None):
        import torch
        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" or device.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError("DEVICE=%s was requested but CUDA is not available on this machine. "
                                   "Install a CUDA build of PyTorch and an NVIDIA driver, or use DEVICE=cpu." % device)
        elif device != "cpu":
            raise ValueError("Invalid DEVICE=%r; expected 'cpu', 'cuda' or 'cuda:N'." % device)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_name = model_name
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.is_cuda else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        except TypeError:  # older transformers
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model = model.to(self.device).eval()

    @property
    def is_cuda(self):
        return self.device.startswith("cuda")

    def tokenize(self, text):
        return self.tokenizer(text, return_tensors="pt").input_ids

    def prompt_len(self, ids):
        return int(ids.shape[1])

    def _sync(self):
        if self.is_cuda:
            self.torch.cuda.synchronize()

    def infer(self, ids, max_new):
        torch = self.torch
        with torch.inference_mode():
            ids = ids.to(self.device)
            self._sync(); t0 = time.perf_counter()
            out = self.model(input_ids=ids, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            self._sync(); prefill = time.perf_counter() - t0
            gen, past = [nxt], out.past_key_values
            t1 = time.perf_counter()
            for _ in range(max_new - 1):
                if nxt.item() == self.tokenizer.eos_token_id:
                    break
                out = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1].argmax(-1, keepdim=True)
                gen.append(nxt)
            self._sync(); decode = time.perf_counter() - t1
            t2 = time.perf_counter()
            text = self.tokenizer.decode(torch.cat(gen, 1)[0], skip_special_tokens=True)
            return text, len(gen), prefill, decode, time.perf_counter() - t2

    def memory(self):
        """ESTIMATED KV cache: bytes/token = 2 x layers x kv_heads x head_dim x bytes per value (formula, not measured)."""
        torch = self.torch
        cfg = self.model.config
        layers = cfg.num_hidden_layers
        heads = cfg.num_attention_heads
        kv_heads = getattr(cfg, "num_key_value_heads", None) or heads
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        p = next(self.model.parameters())
        bpv = p.element_size()
        weights = sum(x.numel() * x.element_size() for x in self.model.parameters())
        kv_tok = 2 * layers * kv_heads * head_dim * bpv
        out = {"backend": "hf", "model": self.model_name, "device": self.device, "dtype": str(p.dtype),
               "weights_bytes": weights, "kv_cache_is_estimate": True,
               "kv_bytes_per_token": kv_tok, "kv_bytes_per_1k_tokens": kv_tok * 1024,
               "process_rss_bytes": rss_bytes(), "peak_rss_bytes": peak_rss_bytes()}
        if self.is_cuda:
            out.update({"cuda_allocated_bytes": torch.cuda.memory_allocated(),
                        "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                        "cuda_max_allocated_bytes": torch.cuda.max_memory_allocated()})
        return out

    def profile(self, ids, max_new, trace_path):
        """Runs one request under torch.profiler. Returns {'top_ops', 'trace_written', 'error'}."""
        from torch.profiler import ProfilerActivity, profile
        if os.path.exists(trace_path):
            os.remove(trace_path)  # never leave a stale trace from an earlier run
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.is_cuda else [])
        with profile(activities=acts, profile_memory=True) as prof:
            self.infer(ids, max_new)
        keys = ["self_cuda_time_total", "self_device_time_total"] if self.is_cuda else ["self_cpu_time_total"]
        table = ""
        for k in keys:
            try:
                table = prof.key_averages().table(sort_by=k, row_limit=15)
                break
            except Exception:
                continue
        error, written = None, False
        try:
            prof.export_chrome_trace(trace_path)
            written = os.path.exists(trace_path) and os.path.getsize(trace_path) > 0
        except Exception as e:
            error = "%s: %s" % (type(e).__name__, e)
        return {"top_ops": table, "trace_written": written, "error": error}


def make_backend():
    kind = os.getenv("BACKEND", "hf").strip().lower()
    if kind not in VALID_BACKENDS:
        raise ValueError("Invalid BACKEND=%r; expected one of %s." % (os.getenv("BACKEND"), ", ".join(VALID_BACKENDS)))
    if kind == "mock":
        return MockBackend()
    device = (os.getenv("DEVICE") or "").strip().lower() or None
    return HFBackend(os.getenv("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct"), device)
