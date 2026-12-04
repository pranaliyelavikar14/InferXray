# InferXRay Monitoring Dashboard

## Overview

The InferXRay monitoring dashboard provides real-time visibility into LLM inference performance using Prometheus and Grafana.

The dashboard contains 15 panels covering inference latency, request throughput, token throughput, GPU telemetry, estimated inference cost, server-side stage contribution and backend metrics connectivity.

## Prerequisites

- Python environment with project dependencies installed
- Docker Desktop or Docker Engine with Docker Compose
- Running InferXRay backend
- Supported CUDA and NVML environment for actual GPU telemetry

Complete installation instructions for Windows PowerShell and Linux/Bash are available in the application README.md.

## Setup

### Start the Backend

From the inferxray application directory with the virtual environment activated, start the mock backend using PowerShell:

```powershell
$env:BACKEND = "mock"
python -m uvicorn server.app:app --port 8000
```

For actual Hugging Face inference on CPU:

```powershell
$env:BACKEND = "hf"
$env:DEVICE = "cpu"
python -m uvicorn server.app:app --port 8000
```

For actual GPU inference, use the Hugging Face backend with DEVICE set to cuda and an appropriate CUDA-compatible PyTorch installation.

Run only one backend configuration at a time.

Mock inference is intended for pipeline testing and does not represent actual model performance.

### Start Monitoring Services

Ensure Docker Desktop or Docker Engine is running.

From the inferxray/docker directory, execute:

```powershell
docker compose up -d
docker compose ps
```

### Service Endpoints

| Service | URL |
|---|---|
| Backend | http://localhost:8000 |
| Health endpoint | http://localhost:8000/health |
| Metrics endpoint | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 |
| Prometheus targets | http://localhost:9090/targets |
| Grafana | http://localhost:3000 |

Verify that the llm_server target is UP in Prometheus.

### Configure Grafana

1. Open Grafana.
2. Add a Prometheus data source.
3. Set the Prometheus URL to http://prometheus:9090.
4. Save and test the connection.
5. Set Prometheus as the default data source.
6. Import dashboards/grafana_dashboard.json from the inferxray application directory.
7. Select a suitable dashboard time range, such as Last 5 minutes.

### Persistent Monitoring Storage

Docker Compose uses named volumes to preserve Grafana configuration, imported dashboards and Prometheus historical metrics.

Normal container recreation using docker compose down followed by docker compose up -d preserves these volumes.

Do not use docker compose down -v unless you intentionally want to remove the stored monitoring data.

Initial Grafana data source configuration and dashboard import are performed manually.

## Dashboard Panels

| ID | Panel | Description |
|---|---|---|
| 1 | p95 latency per stage | Estimated 95th percentile duration of each measured server-side stage, in seconds |
| 2 | Mean time per stage | Average duration of each measured server-side stage, in seconds |
| 3 | Time to first token p50 and p95 | Estimated median and 95th percentile server-side TTFT, in seconds |
| 4 | Average Decode Time per Token (p95) | Estimated 95th percentile of per-request average decode time, in seconds |
| 5 | GPU utilization, in-flight requests and error rate | GPU utilization in percent, active request count and errors per second, displayed with separate axis settings |
| 6 | GPU memory and power | GPU memory usage in GB and power consumption in watts, displayed with separate axis settings |
| 7 | Estimated Cost per 1M Tokens (USD) | Estimated cost based on recent generated-token throughput and an assumed GPU rental rate |
| 8 | Total requests | Cumulative number of successful requests recorded by the backend |
| 9 | Total generated tokens | Cumulative number of generated tokens recorded by the backend |
| 10 | Request throughput | Recent successful requests per second |
| 11 | Token throughput | Recent generated tokens per second |
| 12 | Server-Side Stage Time Contribution (%) | Percentage contribution of each stage to total measured server-side stage time |
| 13 | Top 3 Server-Side Stage Time Contributors (%) | Three stages with the highest relative measured stage time contribution |
| 14 | Backend metrics connection | Prometheus scrape connectivity status |
| 15 | GPU telemetry and cost information | Information about GPU monitoring limitations and cost estimation assumptions |

The dashboard contains 18 PromQL expressions across its metric panels. Panel 15 is an informational text panel.

## Latency Metric Interpretation

Time to first token includes measured preprocessing, tokenization, queue waiting and prefill durations on the server.

Average decode time per token is calculated per request by dividing decode duration by max(generated tokens - 1, 1).

The p95 decode metric represents the estimated 95th percentile of these per-request averages. It does not measure the distribution of individual inter-token latency.

Latency percentile values are estimated using Prometheus histogram buckets.

## Cost Estimation

The dashboard estimates inference cost per million generated tokens assuming one GPU rented at 2 USD per GPU-hour.

Estimated cost = (2 x 1000000) / (3600 x token throughput)

Token throughput is calculated over a two-minute window.

When token throughput is zero, no cost estimate is displayed.

The estimated cost:

- Depends on observed generated-token throughput.
- Assumes one GPU at a fixed rental rate.
- Does not automatically measure infrastructure expenses.
- Does not represent actual cloud billing or invoice cost.
- Is hypothetical when using mock or CPU execution.

The report generator supports a configurable GPU price, while the dashboard uses the fixed 2 USD per GPU-hour assumption.

## Server-Side Stage Contribution

Stage contribution is calculated by dividing the accumulated duration rate of each measured server-side stage by the total accumulated duration rate of all measured server-side stages and multiplying by 100.

The calculation uses a two-minute query window.

The measured stages include:

- Preprocessing
- Tokenization
- Queue waiting
- Prefill
- Decode
- Detokenization

These percentages represent relative accumulated server-side stage durations.

They do not represent an individual request's end-to-end latency breakdown. Concurrent requests may have overlapping execution durations.

The top three stage contributors are displayed separately to identify stages consuming the largest relative share of measured server-side stage time.

The dashboard does not directly measure network latency.

The offline analyzer separately calculates Network / Other as the non-negative residual between client-observed end-to-end latency and measured server-side stage durations. This residual may include communication, serialization, client processing and other unmeasured overhead.

## GPU Telemetry

GPU telemetry requires actual CUDA execution with the Hugging Face backend, enabled instrumentation and supported NVIDIA NVML access.

The monitored GPU metrics include:

- GPU utilization percentage
- GPU memory usage
- GPU power consumption

GPU metrics are initialized as NaN and remain unavailable when supported GPU monitoring is not active.

If an individual NVML measurement fails, its corresponding metric is set to NaN rather than retaining an earlier successful reading.

Unavailable measurements may appear as No data or blank values in Grafana.

A genuine zero reading from supported telemetry is distinct from an unavailable measurement.

GPU telemetry must not be interpreted as actual GPU inference measurements when running in mock or CPU mode.

The current NVML polling implementation monitors GPU index 0 and does not provide multi-GPU aggregation.

Actual GPU telemetry has not yet been runtime-validated.

## Profiling Availability

- Mock mode simulates inference and does not support actual PyTorch profiling.
- In mock mode, the /profile endpoint returns profiling_available as false and chrome_trace as null.
- The Hugging Face backend supports actual PyTorch profiling on CPU or supported GPU devices.
- The server removes an existing trace.json during startup and before each enabled profiling request.
- Profiling requests are serialized to avoid simultaneous writes to the same server-side trace file.
- The /profile endpoint returns a trace path only when a new, non-empty trace file has been generated successfully.
- The collector saves profiling output only when profiling is available.
- A locally accessible trace may be copied into the selected run-specific output directory.
- The report includes collected artifacts only when their SHA-256 fingerprints match the run-specific extras.json manifest.
- Actual CPU profiling results must not be interpreted as GPU profiling results.

Actual Hugging Face CPU and GPU profiling execution remains to be validated.

## Backend Metrics Connection

The dashboard uses the Prometheus up metric for the llm_server job.

- ONLINE: Prometheus successfully scrapes backend metrics.
- OFFLINE: Prometheus cannot successfully scrape backend metrics.
- No data: Connection status cannot currently be determined.

An ONLINE status confirms metrics connectivity but does not independently guarantee successful inference.

## Generate Test Traffic

Execute the following PowerShell commands while the mock backend is running:

```powershell
for ($i = 0; $i -lt 30; $i++) {
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/generate" -Method Post -ContentType "application/json" -Body '{"prompt":"Explain artificial intelligence","max_new_tokens":32}' -ErrorAction Stop | Out-Null
    Start-Sleep -Seconds 1
}
```

Alternatively, from the inferxray application directory, execute:

```powershell
python -m loadgen.load_test --url http://127.0.0.1:8000 --api native --rps 2 --duration 30 --max-new 32 --mix short --out results/run.jsonl
```

Refresh the Grafana dashboard to observe the updated metrics.

The load generator sends an additional warm-up request that is not recorded in its client-side result file. Backend counters may therefore include more requests than the offline report.

## Idle Dashboard Behavior

Latency panels use a one-minute query window.

Request throughput, token throughput, estimated cost, stage contribution and top three contributor panels use a two-minute query window.

During idle periods:

- Request and token throughput may display zero.
- Latency panels may display No data.
- Estimated cost may display No data.
- Stage contribution and top three contributor panels may display No data.
- Cumulative counters retain their current values until the backend restarts.
- Backend connectivity should remain ONLINE while Prometheus continues to scrape successfully.

Missing traffic-dependent measurements during idle periods do not necessarily indicate a monitoring failure.

Running another load test should populate the traffic-dependent panels again.

## Run-Specific Output Files

The load generator, artifact collector and report generator support separate experiment output directories.

The collector generates extras.json containing SHA-256 fingerprints of the load-test input and collected artifacts.

The report rejects artifacts associated with a different load-test file or artifacts that fail fingerprint verification.

Run load testing and artifact collection sequentially against the same backend. The manifest verifies file association and integrity, not server identity.

See README.md for complete PowerShell commands, output file descriptions and overwrite behavior.

## Validation Results

The following results were recorded during development and final post-review integration testing using the mock backend.

| Test | Result |
|---|---|
| Dashboard JSON validation | Passed |
| Docker Compose configuration validation | Passed |
| PromQL query execution | 18/18 successful |
| Dashboard panel rendering | 15/15 visually verified |
| Mock inference traffic | Passed |
| Request and token counters | Passed |
| Idle throughput behavior | Passed |
| Cost estimation during idle periods | Passed |
| Server-side stage contribution visualization | Passed |
| Top three stage contributors | Passed |
| Backend health verification | Passed |
| Backend failure detection | Passed |
| Backend recovery detection | Passed |
| Post-recovery inference | Passed |
| Prometheus target connectivity | Passed |
| Grafana datasource connectivity | Passed |
| Mock GPU telemetry unavailable handling | Passed |
| Mock profiling availability handling | Passed |
| Grafana configuration persistence | Passed |
| Prometheus historical metrics persistence | Passed |
| Run-specific output directory creation | Passed |
| Cross-run stale artifact rejection | Passed |
| Fresh artifact acceptance | Passed |
| Stale profiling artifact cleanup | Passed |
| Point 11 mock load tests | 44 successful requests, 0 failures |
| Final mock load test | 179 successful requests, 0 failures |
| Final artifact collection | Passed |
| Final report generation | Passed |
| Final output file verification | Passed |
| Root-level regression tests | 24/24 passed |
| Application-level regression tests | 8/8 passed |
| Final post-review regression tests | 32/32 passed |
| Actual Hugging Face profiling validation | Pending |
| Actual GPU telemetry validation | Pending |

All existing regression tests passed after the implementation changes. Mock-mode validation confirms monitoring and pipeline functionality but does not establish actual model or GPU performance.
## Limitations

- Mock inference measurements do not represent actual model performance.
- Actual GPU telemetry requires supported CUDA and NVML access.
- GPU monitoring currently targets GPU index 0.
- Cost estimates are based on assumptions and do not represent actual billing.
- Stage contribution percentages describe relative accumulated server-side stage time, not individual end-to-end latency.
- Prometheus histogram percentiles are estimates.
- Request and token counters reset when the backend process restarts.
- Traffic-dependent panels require recent inference activity.
- GPU panels may display unavailable values in mock or CPU mode.
- Backend metrics connectivity does not guarantee successful inference.
- Server-side span logs are append-only unless explicitly cleared.
- Artifact manifests do not independently verify inference server identity.
- Actual Hugging Face CPU and GPU profiling and real GPU telemetry remain unvalidated.

## Summary

The InferXRay dashboard integrates inference metrics, performance visualization, estimated cost, server-side stage contribution and backend connectivity monitoring into a unified interface containing 15 panels.

The monitoring pipeline has been validated using mock inference workloads, backend failure and recovery scenarios, persistent monitoring storage and run-specific artifact handling.

All 32 final regression tests passed successfully. Actual model profiling and GPU telemetry validation remain pending and must be completed before making corresponding production performance claims.