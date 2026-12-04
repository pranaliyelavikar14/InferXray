"""Reference LLM serving stack with per-stage timing and Prometheus metrics.

Stages: preprocess -> tokenize -> queue_wait -> prefill -> decode -> detokenize.
Network/other time is computed client-side (client e2e minus server stages).

Env vars: BACKEND (hf|mock), MODEL_NAME, DEVICE, MAX_CONCURRENCY, PROFILER_ENABLED, SPAN_LOG, RESULTS_DIR,
MAX_NEW_TOKENS_CAP, MAX_PROMPT_TOKENS, ENABLE_PROFILE_ENDPOINT,
INJECT_SLOW_TOKENIZER_MS, INJECT_CPU_PREPROCESS_MS (bottleneck injection for validation).
"""
import asyncio
import json
import os
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel

from server.backends import make_backend

PROFILER_ON = os.getenv("PROFILER_ENABLED", "1") == "1"
MAX_CONC = int(os.getenv("MAX_CONCURRENCY", "4"))
INJECT_SLOW_TOK_MS = float(os.getenv("INJECT_SLOW_TOKENIZER_MS", "0"))
INJECT_CPU_PRE_MS = float(os.getenv("INJECT_CPU_PREPROCESS_MS", "0"))
RESULTS_DIR = os.getenv("RESULTS_DIR", "results")
SPAN_LOG = os.getenv("SPAN_LOG", os.path.join(RESULTS_DIR, "spans.jsonl"))
MAX_NEW_CAP = int(os.getenv("MAX_NEW_TOKENS_CAP", "256"))
MAX_PROMPT_TOKENS = int(os.getenv("MAX_PROMPT_TOKENS", "1024"))
PROFILE_ENDPOINT = os.getenv("ENABLE_PROFILE_ENDPOINT", "1") == "1"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(SPAN_LOG) or ".", exist_ok=True)

BUCKETS = (.001, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30)
STAGE_HIST = Histogram("llm_stage_seconds", "Time spent per request stage", ["stage"], buckets=BUCKETS)
TTFT_HIST = Histogram("llm_ttft_seconds", "Time to first token (server side)", buckets=BUCKETS)
TOKEN_HIST = Histogram("llm_per_token_seconds", "Mean decode time per generated token",
                       buckets=(.001, .005, .01, .025, .05, .1, .25, .5, 1))
TOKENS = Counter("llm_generated_tokens_total", "Generated tokens")
REQS = Counter("llm_requests_total", "Requests served")
ERRORS = Counter("llm_request_errors_total", "Failed requests")
INFLIGHT = Gauge("llm_inflight_requests", "Requests currently in the server")
GPU_UTIL = Gauge("llm_gpu_util_percent", "GPU utilization")
GPU_MEM = Gauge("llm_gpu_mem_used_bytes", "GPU memory used")
GPU_POWER = Gauge("llm_gpu_power_watts", "GPU power draw")

GPU_UTIL.set(float("nan"))
GPU_MEM.set(float("nan"))
GPU_POWER.set(float("nan"))

backend = make_backend()
sem = None
profile_lock = None
log_lock = threading.Lock()


def _gpu_poller():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:
        return

    while True:
        try:
            GPU_UTIL.set(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        except Exception:
            GPU_UTIL.set(float("nan"))

        try:
            GPU_MEM.set(pynvml.nvmlDeviceGetMemoryInfo(h).used)
        except Exception:
            GPU_MEM.set(float("nan"))

        try:
            GPU_POWER.set(pynvml.nvmlDeviceGetPowerUsage(h) / 1000)
        except Exception:
            GPU_POWER.set(float("nan"))

        time.sleep(1)


@asynccontextmanager
async def lifespan(app):
    global sem, profile_lock
    sem = asyncio.Semaphore(MAX_CONC)
    profile_lock = asyncio.Lock()

    (Path(RESULTS_DIR) / "trace.json").unlink(missing_ok=True)

    if PROFILER_ON and backend.name == "hf" and str(backend.device).split(":")[0] == "cuda":
        threading.Thread(target=_gpu_poller, daemon=True).start()
    yield


app = FastAPI(title="InferXRay reference server", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


class GenReq(BaseModel):
    prompt: str
    max_new_tokens: int = 32


def prepare(prompt: str):
    t0 = time.perf_counter()
    prompt = " ".join(prompt.split())  # normalisation
    if INJECT_CPU_PRE_MS:  # injected CPU-bound work
        end = time.perf_counter() + INJECT_CPU_PRE_MS / 1000
        while time.perf_counter() < end:
            pass
    t1 = time.perf_counter()
    if INJECT_SLOW_TOK_MS:  # injected slow tokenizer
        time.sleep(INJECT_SLOW_TOK_MS / 1000)
    ids = backend.tokenize(prompt)
    if backend.prompt_len(ids) > MAX_PROMPT_TOKENS:
        ids = ids[:, -MAX_PROMPT_TOKENS:] if hasattr(ids, "shape") else ids[-MAX_PROMPT_TOKENS:]
    t2 = time.perf_counter()
    return ids, t1 - t0, t2 - t1


@app.get("/health")
def health():
    return {"ok": True, "backend": backend.name, "model": backend.model_name, "device": backend.device,
            "max_concurrency": MAX_CONC, "profiler": PROFILER_ON}


@app.get("/memory")
def memory():
    return backend.memory()


@app.post("/profile")
async def profile(req: GenReq):
    if not PROFILE_ENDPOINT:
        raise HTTPException(404, "profile endpoint disabled")

    async with profile_lock:
        trace = os.path.join(RESULTS_DIR, "trace.json")
        Path(trace).unlink(missing_ok=True)

        if backend.name == "mock":
            return {
                "profiling_available": False,
                "top_ops": "Profiling is not available with the mock backend.",
                "chrome_trace": None
            }

        ids, _, _ = await asyncio.to_thread(prepare, req.prompt)

        async with sem:
            with tempfile.TemporaryDirectory(dir=RESULTS_DIR) as temp_dir:
                temp_trace = os.path.join(temp_dir, "trace.json")

                table = await asyncio.to_thread(
                    backend.profile,
                    ids,
                    min(req.max_new_tokens, 16),
                    temp_trace
                )

                trace_available = (
                    os.path.isfile(temp_trace)
                    and os.path.getsize(temp_trace) > 0
                )

                if trace_available:
                    os.replace(temp_trace, trace)

        return {
            "profiling_available": trace_available,
            "top_ops": table,
            "chrome_trace": trace if trace_available else None
        }


@app.post("/generate")
async def generate(req: GenReq):
    if not 1 <= req.max_new_tokens <= MAX_NEW_CAP:
        raise HTTPException(400, f"max_new_tokens must be 1..{MAX_NEW_CAP}")
    t_start = time.time()
    INFLIGHT.inc()
    try:
        ids, t_pre, t_tok = await asyncio.to_thread(prepare, req.prompt)
        tq = time.perf_counter()
        async with sem:
            queue_wait = time.perf_counter() - tq
            text, n, prefill, decode, detok = await asyncio.to_thread(backend.infer, ids, req.max_new_tokens)
    except HTTPException:
        raise
    except Exception as e:  # keep the server alive and count the failure
        ERRORS.inc()
        raise HTTPException(500, f"generation failed: {type(e).__name__}: {e}")
    finally:
        INFLIGHT.dec()
    stages = {"preprocess": t_pre, "tokenize": t_tok, "queue_wait": queue_wait,
              "prefill": prefill, "decode": decode, "detokenize": detok}
    ttft = t_pre + t_tok + queue_wait + prefill
    per_token = decode / max(n - 1, 1)
    n_prompt = backend.prompt_len(ids)
    if PROFILER_ON:
        for k, v in stages.items():
            STAGE_HIST.labels(k).observe(v)
        TTFT_HIST.observe(ttft)
        TOKEN_HIST.observe(per_token)
        TOKENS.inc(n); REQS.inc()
        with log_lock, open(SPAN_LOG, "a") as f:
            f.write(json.dumps({"t": t_start, "tokens": n, "prompt_tokens": n_prompt, "ttft_s": ttft,
                                "per_token_s": per_token, **stages}) + "\n")
    return {"text": text, "tokens": n, "prompt_tokens": n_prompt, "stages": stages,
            "ttft_s": ttft, "per_token_s": per_token}
