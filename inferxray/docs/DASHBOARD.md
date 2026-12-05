# Prometheus + Grafana dashboard

Live view of the reference server: where request time goes (per stage), approximate server-side TTFT, average decode time
per token, in-flight requests, error rates, GPU utilisation / memory / power and an estimated cost. It complements the
offline `results/report.md`; the numbers mean the same thing (see `docs/METRICS.md`).

> **Mock backend:** with `BACKEND=mock` the stage / latency panels fill with SIMULATED numbers (a fake model that sleeps)
> and the GPU panels stay empty. They are a pipeline test, never real LLM or GPU results.

## 1. What runs where

```
InferXray server (host, port 8000)  <--scrape every 2 s--  Prometheus (container, :9090)  <--queries--  Grafana (container, :3000)
        /metrics                                                docker/prometheus.yml                    dashboards/grafana_dashboard.json
```

| File | Purpose |
|---|---|
| `docker/docker-compose.yml` | Starts Prometheus (`prom/prometheus`, port 9090) and Grafana (`grafana/grafana`, port 3000). |
| `docker/prometheus.yml` | Scrape config: job `llm_server`, `metrics_path: /metrics`, interval 2 s, target `host.docker.internal:8000`. |
| `dashboards/grafana_dashboard.json` | The dashboard ("InferXRay", 7 panels, schema version 38). |

## 2. Start it

1. Start the server and leave it running (mock is fine for a first look):
   ```
   set BACKEND=mock                          (Windows cmd)    export BACKEND=mock     (Linux/macOS)
   python -m uvicorn server.app:app --port 8000
   ```
   On native **Linux Docker** the container reaches the host through the Docker bridge, so the server may have to listen on all
   interfaces: add `--host 0.0.0.0` (only on a trusted network; the server has no authentication). Docker Desktop on
   Windows/macOS normally works with the default.
2. Start Prometheus and Grafana:
   ```
   cd docker
   docker compose up -d
   ```
3. Check that Prometheus sees the server: open http://localhost:9090/targets. Job `llm_server` must be **UP**.
4. Open Grafana at http://localhost:3000 (login `admin` / `admin`, it asks you to change the password).
   - **Connections > Data sources > Add data source > Prometheus**, URL `http://prometheus:9090`, **Save & test**, and make it the
     **default** data source (the dashboard JSON does not name a data source, so panels use the default one).
   - **Dashboards > New > Import > Upload JSON file**, choose `dashboards/grafana_dashboard.json`, **Import**.
5. Generate traffic so there is something to see, then set the time range to "Last 15 minutes" and refresh to 5 s:
   ```
   python -m loadgen.load_test --rps 2 --duration 120 --out results/dashboard_demo.jsonl
   ```
6. Stop everything: `docker compose down` (in `docker/`), and Ctrl+C the server.

## 3. Panels

| # | Panel | Query (PromQL) | How to read it |
|---|---|---|---|
| 1 | p95 latency per stage (s) | `histogram_quantile(0.95, sum by (le, stage) (rate(llm_stage_seconds_bucket[1m])))` | Slowest 5 % of requests per stage. The stage with the highest line is the bottleneck for tail latency. |
| 2 | Mean time per stage (s) | `sum by (stage) (rate(llm_stage_seconds_sum[1m])) / sum by (stage) (rate(llm_stage_seconds_count[1m]))` | Average time per stage. Compare with panel 1: a big gap means a few very slow requests. |
| 3 | Approx. server-side TTFT p50 / p95 (s) | `histogram_quantile(0.5 / 0.95, sum by (le) (rate(llm_ttft_seconds_bucket[1m])))` | **Approximate** time to first token = preprocess + tokenize + queue wait + prefill. No real first-token timestamp exists; network and streaming are excluded. |
| 4 | Average decode time per token p95 (s) | `histogram_quantile(0.95, sum by (le) (rate(llm_per_token_seconds_bucket[1m])))` | Per request: decode time / (tokens - 1). It is an **average per request, not inter-token latency**. |
| 5 | GPU util % / in-flight / 5xx per s / 4xx per s | `llm_gpu_util_percent`, `llm_inflight_requests`, `rate(llm_request_errors_total[1m])`, `rate(llm_request_rejected_total[1m])` | In-flight should return to 0 when idle. 5xx = server failures; 4xx = rejected input (for example `max_new_tokens=0`). GPU line is empty on CPU / mock. |
| 6 | GPU memory (GB) / power (W) | `llm_gpu_mem_used_bytes/1e9`, `llm_gpu_power_watts` | Whole-GPU memory used (all processes) and power draw from NVML. Empty on CPU / mock. |
| 7 | Estimated cost per 1M tokens (USD) | `2/3600/(rate(llm_generated_tokens_total[2m])+1e-9)*1e6` | **Estimate, not billing:** an ASSUMED $2 per GPU-hour divided by the current token rate. Meaningless (huge) while idle: read it only under steady load. To use another price, change the `2` in the query (panel edit). |

## 4. Metrics exported on `/metrics`

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `llm_stage_seconds` | histogram | `stage` = preprocess, tokenize, queue_wait, prefill, decode, detokenize | Time per request stage. |
| `llm_ttft_seconds` | histogram | | Approximate server-side time to first token. |
| `llm_per_token_seconds` | histogram | | Average decode time per generated token (per request). |
| `llm_generated_tokens_total` | counter | | Generated tokens. |
| `llm_requests_total` | counter | | Successfully served requests. |
| `llm_request_errors_total` | counter | | Server-side failures only (HTTP 5xx). |
| `llm_request_rejected_total` | counter | | Requests rejected with HTTP 4xx because of invalid input. |
| `llm_inflight_requests` | gauge | | Requests currently inside the server. |
| `llm_gpu_util_percent` | gauge | | GPU utilisation (NVML) of the GPU the model runs on. |
| `llm_gpu_mem_used_bytes` | gauge | | GPU memory in use (NVML, whole device). |
| `llm_gpu_power_watts` | gauge | | GPU power draw. |

Histogram buckets (seconds): stage / TTFT `0.001 ... 30`, per token `0.001 ... 1`. Quantiles are therefore estimates between bucket
edges. Malformed request bodies rejected by FastAPI (HTTP 422) are counted by neither the errors nor the rejected counter.

### GPU gauges: which GPU?
The GPU poller watches the GPU the model really runs on (`DEVICE=cuda:N`, shown as `gpu_index` in `/health`), and follows
`CUDA_VISIBLE_DEVICES`. If you set `CUDA_DEVICE_ORDER` away from `PCI_BUS_ID` on a machine with different GPU models, set
`CUDA_DEVICE_ORDER=PCI_BUS_ID` so the PyTorch and NVML numbering agree. With the CPU or mock backend, or without an NVIDIA driver /
`nvidia-ml-py`, the poller does nothing and the three GPU gauges stay empty (never an unrelated GPU).
`PROFILER_ENABLED=0` switches off the histograms, token/request counters and the GPU poller; errors, rejections and in-flight stay.

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| Target `llm_server` is **DOWN** in http://localhost:9090/targets | The server is not running, or not reachable from the container. Linux: start it with `--host 0.0.0.0`. Windows/macOS: Docker Desktop must be running. Check http://localhost:8000/health in a browser first. |
| Target is down with a redirect error | The app serves metrics at `/metrics/`. Set `metrics_path: /metrics/` in `docker/prometheus.yml` and run `docker compose restart prometheus`. |
| `port is already allocated` on `docker compose up` | Another program uses 9090 or 3000. Stop it or change the left side of the port mapping in `docker-compose.yml`. |
| All panels say "No data" | The Prometheus data source is not the default one, or the time range is too old. Send traffic (step 2.5) and use "Last 15 minutes". |
| Panels 1 to 4 empty, panel 5 shows only in-flight | `PROFILER_ENABLED=0` is set, or no request has finished yet. |
| GPU panels empty | CPU / mock backend, no NVIDIA driver, or `nvidia-ml-py` missing. Expected on a CPU-only machine. |
| Cost panel shows a gigantic number | No traffic in the last 2 minutes. It is only meaningful under load, and it is an estimate. |
| Metrics reset to 0 after a restart | Prometheus counters restart with the server; `rate()` handles this automatically. |
