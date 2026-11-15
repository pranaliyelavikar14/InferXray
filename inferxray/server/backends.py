"""Model backends. 'hf' = real Hugging Face model. 'mock' = simulated model (sleeps) for fast pipeline tests.
Mock results must NEVER be used as real results in the report."""
import os
import time


def rss_bytes():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:
        return 0


def peak_rss_bytes():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux reports KB
    except Exception:
        return 0


class MockBackend:
    name = "mock"
    device = "mock"
    model_name = "mock-model"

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
        return {"backend": "mock", "note": "simulated backend, numbers are not real", "process_rss_bytes": rss_bytes(),
                "peak_rss_bytes": peak_rss_bytes()}

    def profile(self, ids, max_new, trace_path):
        return "Profiling is not available with the mock backend."


class HFBackend:
    name = "hf"

    def __init__(self, model_name, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        except TypeError:  # older transformers
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model = model.to(self.device).eval()

    def tokenize(self, text):
        return self.tokenizer(text, return_tensors="pt").input_ids

    def prompt_len(self, ids):
        return int(ids.shape[1])

    def _sync(self):
        if self.device == "cuda":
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
        """Memory model: KV bytes/token = 2 x layers x kv_heads x head_dim x bytes per value."""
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
               "weights_bytes": weights, "kv_bytes_per_token": kv_tok, "kv_bytes_per_1k_tokens": kv_tok * 1024,
               "process_rss_bytes": rss_bytes(), "peak_rss_bytes": peak_rss_bytes()}
        if self.device == "cuda":
            out.update({"cuda_allocated_bytes": torch.cuda.memory_allocated(),
                        "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                        "cuda_max_allocated_bytes": torch.cuda.max_memory_allocated()})
        return out

    def profile(self, ids, max_new, trace_path):
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.device == "cuda" else [])
        with profile(activities=acts, profile_memory=True) as prof:
            self.infer(ids, max_new)
        keys = ["self_cuda_time_total", "self_device_time_total"] if self.device == "cuda" else ["self_cpu_time_total"]
        table = ""
        for k in keys:
            try:
                table = prof.key_averages().table(sort_by=k, row_limit=15)
                break
            except Exception:
                continue
        prof.export_chrome_trace(trace_path)
        return table


def make_backend():
    kind = os.getenv("BACKEND", "hf")
    if kind == "mock":
        return MockBackend()
    return HFBackend(os.getenv("MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct"), os.getenv("DEVICE") or None)
