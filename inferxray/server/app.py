"""Reference LLM serving stack with per-stage timing and Prometheus metrics.

Stages: preprocess -> tokenize -> queue_wait -> prefill -> decode -> detokenize.
Network/other time is computed client-side (client e2e minus server stages).

Env vars: BACKEND (hf|mock), MODEL_NAME, DEVICE, MAX_CONCURRENCY, PROFILER_ENABLED, SPAN_LOG, RESULTS_DIR,
MAX_NEW_TOKENS_CAP, MAX_PROMPT_TOKENS, ENABLE_PROFILE_ENDPOINT, CUDA_VISIBLE_DEVICES (GPU metrics follow the model's GPU),
INJECT_SLOW_TOKENIZER_MS, INJECT_CPU_PREPROCESS_MS (bottleneck injection for validation).
"""
import asyncio
import json
import os
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Gauge, Histogram, make_asgi_app
from pydantic import BaseModel

from server.backends import make_backend
from server.config import env_float, env_int
from server.gpu import run_poller

PROFILER_ON = os.getenv("PROFILER_ENABLED", "1") == "1"
MAX_CONC = env_int("MAX_CONCURRENCY", 4, minimum=1)  # 0 would block every request forever
INJECT_SLOW_TOK_MS = env_float("INJECT_SLOW_TOKENIZER_MS", 0.0, minimum=0)
INJECT_CPU_PRE_MS = env_float("INJECT_CPU_PREPROCESS_MS", 0.0, minimum=0)
RESULTS_DIR = os.getenv("RESULTS_DIR", "results")
SPAN_LOG = os.getenv("SPAN_LOG", os.path.join(RESULTS_DIR, "spans.jsonl"))
MAX_NEW_CAP = env_int("MAX_NEW_TOKENS_CAP", 256, minimum=1)
MAX_PROMPT_TOKENS = env_int("MAX_PROMPT_TOKENS", 1024, minimum=1)
PROFILE_ENDPOINT = os.getenv("ENABLE_PROFILE_ENDPOINT", "1") == "1"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(SPAN_LOG) or ".", exist_ok=True)

BUCKETS = (.001, .005, .01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10, 30)
STAGE_HIST = Histogram("llm_stage_seconds", "Time spent per request stage", ["stage"], buckets=BUCKETS)
TTFT_HIST = Histogram("llm_ttft_seconds", "APPROXIMATE server-side time to first token = preprocess + tokenize + queue wait + "
                      "prefill (no real first-token timestamp is measured; excludes network and streaming)", buckets=BUCKETS)
TOKEN_HIST = Histogram("llm_per_token_seconds", "AVERAGE decode time per generated token for a request "
                       "(decode time / (tokens - 1)); NOT individual inter-token latency",
                       buckets=(.001, .005, .01, .025, .05, .1, .25, .5, 1))
TOKENS = Counter("llm_generated_tokens_total", "Generated tokens")
REQS = Counter("llm_requests_total", "Requests served")
ERRORS = Counter("llm_request_errors_total", "Server-side failed requests only (HTTP 5xx). "
                 "HTTP 4xx rejections are counted in llm_request_rejected_total")
REJECTED = Counter("llm_request_rejected_total", "Requests rejected with HTTP 4xx because of invalid input "
                   "(not counted in llm_request_errors_total)")
INFLIGHT = Gauge("llm_inflight_requests", "Requests currently in the server")
GPU_UTIL = Gauge("llm_gpu_util_percent", "GPU utilization")
GPU_MEM = Gauge("llm_gpu_mem_used_bytes", "GPU memory used")
GPU_POWER = Gauge("llm_gpu_power_watts", "GPU power draw")

backend = make_backend()
sem = None
log_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app):
    global sem
    sem = asyncio.Semaphore(MAX_CONC)
    stop, thread = threading.Event(), None
    if PROFILER_ON:  # polls the GPU the model really runs on; does nothing for the CPU / mock backend
        thread = threading.Thread(target=run_poller, daemon=True, name="gpu-poller",
                                  args=(stop, getattr(backend, "gpu_index", None), GPU_UTIL, GPU_MEM, GPU_POWER))
        thread.start()
    try:
        yield
    finally:
        stop.set()  # clean shutdown: the poller closes NVML and exits
        if thread is not None:
            thread.join(timeout=5)


def make_app():
    """FastAPI's built-in OpenTelemetry layer is switched OFF: this project exports its own Prometheus metrics, and some
    FastAPI / opentelemetry-api version combinations crash every request when an OTel logger provider is configured
    (TypeError: get_logger() takes 1 positional argument ...). Older FastAPI versions without this option still work."""
    kwargs = {"title": "InferXray reference server", "lifespan": lifespan}
    try:
        return FastAPI(telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False}, **kwargs)
    except TypeError:
        return FastAPI(**kwargs)


app = make_app()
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
            "gpu_index": getattr(backend, "gpu_index", None), "max_concurrency": MAX_CONC, "profiler": PROFILER_ON, "supports_profiling": backend.supports_profiling}


@app.get("/memory")
def memory():
    return backend.memory()


@app.post("/profile")
async def profile(req: GenReq):
    """Runs ONE request under torch.profiler (HF backend only). Returns the trace path only if a trace file was written."""
    if not PROFILE_ENDPOINT:
        raise HTTPException(404, "profile endpoint disabled")
    if not backend.supports_profiling:
        return JSONResponse(status_code=501, content={
            "available": False, "reason": "profiling is not available with the '%s' backend" % backend.name,
            "top_ops": None, "chrome_trace": None})
    ids, _, _ = await asyncio.to_thread(prepare, req.prompt)
    trace = os.path.join(RESULTS_DIR, "trace.json")
    try:
        async with sem:
            res = await asyncio.to_thread(backend.profile, ids, min(max(req.max_new_tokens, 1), 16), trace)
    except Exception as e:
        raise HTTPException(500, "profiling failed: %s: %s" % (type(e).__name__, e))
    return {"available": True, "top_ops": res["top_ops"],
            "chrome_trace": trace if res["trace_written"] else None, "trace_error": res["error"]}


@app.post("/generate")
async def generate(req: GenReq):
    if not 1 <= req.max_new_tokens <= MAX_NEW_CAP:
        REJECTED.inc()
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
