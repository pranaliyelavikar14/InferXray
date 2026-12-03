# InferXRay Monitoring Dashboard

## Overview

The InferXRay monitoring dashboard provides real-time visibility into LLM inference performance using Prometheus and Grafana.

The dashboard monitors inference latency, request throughput, token throughput, GPU telemetry, estimated inference cost, latency bottlenecks and backend metrics connectivity.

## Prerequisites

- Python environment with project dependencies installed
- Docker Desktop or Docker Engine with Docker Compose
- Running InferXRay backend
- Prometheus
- Grafana

## Setup

### Start the Backend

From the inferxray application directory with the virtual environment activated, start the mock backend using PowerShell:

```powershell
$env:BACKEND = "mock"
python -m uvicorn server.app:app --port 8000
```

### Start Monitoring Services

From the inferxray/docker directory, execute:

```powershell
docker compose up -d
```

### Service Endpoints

| Service | URL |
|---|---|
| Backend | http://localhost:8000 |
| Health endpoint | http://localhost:8000/health |
| Metrics endpoint | http://localhost:8000/metrics |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

### Configure Grafana

1. Open Grafana.
2. Add a Prometheus data source.
3. Set the Prometheus URL to http://prometheus:9090.
4. Save and test the connection.
5. Set Prometheus as the default data source.
6. Import inferxray/dashboards/grafana_dashboard.json.
7. Select a suitable dashboard time range.

## Dashboard Panels

| ID | Panel |
|---|---|
| 1 | p95 latency per stage |
| 2 | Mean time per stage |
| 3 | Time to first token p50 and p95 |
| 4 | Decode time per token p95 |
| 5 | GPU utilization, in-flight requests and error rate |
| 6 | GPU memory and power |
| 7 | Estimated cost per million tokens |
| 8 | Total requests |
| 9 | Total generated tokens |
| 10 | Request throughput |
| 11 | Token throughput |
| 12 | Stage-wise latency contribution |
| 13 | Top three latency contributors |
| 14 | Backend metrics connection |
| 15 | GPU telemetry and cost information |

## Cost Estimation

The dashboard estimates inference cost per million generated tokens using an assumed GPU rental rate of 2 USD per hour.

Estimated cost = (2 x 1000000) / (3600 x token throughput)

Token throughput is calculated over a two-minute window.

When token throughput is zero, no cost estimate is displayed.

The estimated cost is hypothetical when using mock or CPU execution and does not represent actual billing.

## Bottleneck Visualization

Stage-wise latency contribution is calculated by dividing the accumulated duration rate of each inference stage by the total duration rate of all inference stages.

The top three latency contributors are displayed separately to help identify stages that consume the largest share of measured inference time.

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

Refresh the Grafana dashboard to observe the updated metrics.

## Validation Results

| Test | Result |
|---|---|
| Dashboard JSON validation | Passed |
| PromQL query testing | 18/18 passed |
| Dashboard panel rendering | 15/15 passed |
| Mock inference traffic | Passed |
| Request and token counters | Passed |
| Idle throughput behavior | Passed |
| Cost estimation during idle periods | Passed |
| Latency contribution visualization | Passed |
| Top three latency contributors | Passed |
| Backend failure detection | Passed |
| Backend recovery detection | Passed |
| Post-recovery inference | Passed |
| Root-level regression tests | 24/24 passed |
| Application-level regression tests | 8/8 passed |

## Limitations

- Actual GPU telemetry validation requires a supported GPU environment and remains pending.
- Zero GPU readings may indicate unavailable telemetry rather than an idle GPU.
- Mock inference measurements do not represent actual model performance.
- Cost estimates depend on the assumed GPU rental rate and observed token throughput.
- Request and token counters reset when the backend process restarts.
- Rate-based latency and throughput measurements depend on recent inference traffic.
- Latency contribution panels may display no data during idle periods.

## Summary

The dashboard integrates inference metrics, performance visualization, cost estimation, latency contributor identification and backend connectivity monitoring into a unified monitoring interface.

The monitoring pipeline has been validated using mock inference workloads, backend failure and recovery scenarios, and the existing regression test suites.