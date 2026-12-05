# Metric definitions and caveats (read before presenting results)

| Metric | What it really is |
|---|---|
| **Approximate server-side TTFT** | preprocess + tokenize + queue wait + prefill. No real first-token timestamp is measured. Excludes network and streaming. |
| **Average decode time per token** | decode time / (generated tokens - 1), per request. An average, NOT individual inter-token latency (ITL). |
| **network_other** | Client end-to-end time minus the measured server stages. Includes network, HTTP/JSON overhead, event-loop delay and client overhead. It is NOT pure network latency. |
| **Estimated cost** | Assumed GPU price (USD/hour) x measured wall time / tokens. An estimate, not actual billing. On a CPU-only machine the GPU price is hypothetical. |
| **Estimated KV cache** | Formula: 2 x layers x kv_heads x head_dim x bytes per value. Not measured. |
| **Goodput** | Share of successful requests that finished within the SLA. |
| `llm_request_errors_total` | Server-side failures only (HTTP 5xx). |
| `llm_request_rejected_total` | Requests rejected with HTTP 4xx (invalid input, for example `max_new_tokens=0`). Malformed bodies rejected by FastAPI (HTTP 422) are not counted by either counter. |
| `llm_gpu_*` gauges | NVML values for the GPU the model runs on (`gpu_index` in `/health`). Empty on CPU / mock. See `docs/DASHBOARD.md`. |
| `peak_rss_bytes` | Windows: peak working set (psutil). Linux: ru_maxrss. If it cannot be measured it is `null` and shown as "unavailable", never as 0. |

## Mock vs real
`BACKEND=mock` is a fake model that only sleeps. Its tokens, latency, memory and "GPU" values are **not** LLM or GPU benchmark results.
Reports built from a mock run carry a loud SIMULATED warning. Real results need `BACKEND=hf` (Hugging Face + PyTorch).
`/profile` returns HTTP 501 `{"available": false}` on the mock backend. On the HF backend it returns a trace path only if a trace file was actually written.

## Startup checks
`BACKEND` must be `hf` or `mock`. `DEVICE` must be `cpu`, `cuda` or `cuda:N`; asking for CUDA when it is unavailable stops the server with a clear error.

## Safe outputs
Result files are written atomically. A run with no successful requests never replaces earlier valid results:
`run_all` keeps it in `results/last_failed_run/`, `load_test` writes `run.jsonl.failed`, and the report writes `report.failed.md`.
Memory / profiler files from an older run are never used in a newer report (only files newer than the load test are accepted),
and unexpected content in `run.meta.json`, `memory.json` or `collect_status.json` is ignored instead of crashing the report.
