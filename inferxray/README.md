# InferXRay: X-ray for LLM serving (Project 6, serving-stack side)

InferXRay shows where an LLM request spends its time and money. It includes an instrumented reference LLM server, load generator, bottleneck analyzer (stage shares, TTFT, per-token latency, goodput, cost),
memory breakdown, torch.profiler deep dive, load sweeps, vLLM comparison hooks, injected-bottleneck validation, overhead test,
Prometheus/Grafana dashboard.

## Quick start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build from pytorch.org
pip install -r requirements.txt
python -m scripts.check_env          # RAM / disk / GPU check
bash scripts/smoke_test.sh           # ~2 min, simulated model, proves the pipeline works (NOT real results)
find results -type f ! -name .gitkeep -delete
bash scripts/run_all.sh              # REAL run: server + load + memory + profiler + report
```

## Windows Quick Start (PowerShell)

Run the following commands from the inferxray application directory containing requirements.txt.

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m scripts.check_env
```

The commands above install the CPU build of PyTorch. For GPU experiments, install the appropriate CUDA-compatible PyTorch build.

### 3. Select the backend

For simulated inference and pipeline testing:

```powershell
$env:BACKEND = "mock"
```

For actual Hugging Face model inference on CPU:

```powershell
$env:BACKEND = "hf"
$env:DEVICE = "cpu"
```

For actual GPU inference on a supported CUDA environment:

```powershell
$env:BACKEND = "hf"
$env:DEVICE = "cuda"
```

Choose only one of the above configurations. Mock results are simulated and must not be presented as real model performance.

### 4. Start the backend server

In Terminal 1, after selecting the backend, execute:

```powershell
python -m uvicorn server.app:app --port 8000
```

Keep Terminal 1 running. The first Hugging Face model startup may require downloading model files.

Open Terminal 2 in the same application directory, activate the virtual environment and verify backend health:

```powershell
.\.venv\Scripts\Activate.ps1
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
```

The health endpoint should return ok as True.

### 5. Start Prometheus and Grafana

Ensure Docker Desktop is running.

In Terminal 2, execute:

```powershell
cd docker
docker compose up -d
docker compose ps
cd ..
```

Open the following services in your browser:

- Prometheus: http://localhost:9090
- Prometheus targets: http://localhost:9090/targets
- Grafana: http://localhost:3000

Verify that the llm_server target is UP in Prometheus.

In Grafana, configure the Prometheus data source using http://prometheus:9090, set it as the default data source and import dashboards/grafana_dashboard.json.

Named Docker volumes preserve Grafana configuration, dashboards and Prometheus historical metrics across normal container recreation.

Do not use docker compose down -v unless you intentionally want to delete the stored monitoring data.

### 6. Run a load test

In Terminal 2, from the inferxray application directory, execute:

```powershell
New-Item -ItemType Directory -Force -Path results | Out-Null
python -m loadgen.load_test --url http://127.0.0.1:8000 --api native --rps 2 --duration 30 --max-new 32 --mix short --out results/run.jsonl
```

For actual Hugging Face inference on CPU, use a lighter workload:

```powershell
python -m loadgen.load_test --url http://127.0.0.1:8000 --api native --rps 0.2 --duration 40 --max-new 8 --mix short --out results/run.jsonl
```

Verify that the load test completes with zero failed requests.

Set the Grafana dashboard time range to Last 5 minutes and refresh it to observe the updated metrics.

### 7. Collect additional metrics and generate the report

In Terminal 2, execute:

```powershell
python -m scripts.collect_extras --url http://127.0.0.1:8000
python -m analyzer.report results/run.jsonl --gpu-price 2.0 --sla 10 --out results/report.md
```

In mock mode, PyTorch profiling is unavailable and no new profiling trace is generated. Actual PyTorch profiling is supported by the Hugging Face backend.

The estimated cost assumes one GPU at 2 USD per GPU-hour and does not represent actual cloud billing.

Open the generated report and stage breakdown graph:

```powershell
Invoke-Item results/report.md
Invoke-Item results/stage_share.png
```

### 8. Output files

Generated files are stored in the results/ directory.

| File | Description |
|---|---|
| run.jsonl | Client-side load-test results |
| spans.jsonl | Server-side inference stage timings |
| report.md | Performance and estimated cost report |
| stage_share.png | Stage contribution visualization |
| memory.json | Backend memory information |
| extras.json | SHA-256 verification manifest linking collected artifacts to the load-test result file |
| profile_top_ops.txt | Actual PyTorch profiling output, when available |
| trace.json | Chrome profiling trace, when successfully generated |

Mock mode does not generate actual PyTorch profiling output or a new trace file.

### 9. Run-specific outputs and stale artifact prevention

To preserve independent experiment results, use a separate output directory for each run.

```powershell
$runDir = "results/run_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
python -m loadgen.load_test --rps 2 --duration 30 --max-new 16 --out "$runDir/run.jsonl"
python -m scripts.collect_extras --run "$runDir/run.jsonl"
python -m analyzer.report "$runDir/run.jsonl" --out "$runDir/report.md"
```

Output directories are created automatically.

The collector generates extras.json containing SHA-256 fingerprints of the load-test file and collected artifacts. The analyzer excludes artifacts that do not match the manifest.

Run load testing and artifact collection sequentially against the same backend without restarting or changing it between steps.

When reusing an output directory:

- Existing load-test results at the selected output path are replaced.
- Previous memory, profiling and verification files are removed before artifact collection.
- Existing reports and stage contribution graphs are replaced during report generation.
- The server-side trace.json is removed during server startup and before each enabled profiling request.
- The server-side spans.jsonl is append-only unless explicitly cleared.

Use separate output directories and archive important server-side artifacts before starting another experiment.

Mock mode does not generate actual PyTorch profiling results.

## Real experiments
```bash
RPS=0.5 DUR=40 MAXNEW=8 REPS=3 python -m experiments.run_experiments validate
RPS=0.5 DUR=40 MAXNEW=8 REPS=3 python -m experiments.run_experiments overhead
python -m experiments.sweep --rps 0.1 0.2 0.4 --duration 40 --max-new 8 --label ours
```
Outputs go to `results/` (report.md, stage_share.png, validation.json, overhead.json, sweep_ours.png/json, memory.json, profile_top_ops.txt, trace.json).

## Compare with vLLM (needs a GPU machine with vLLM; optional)
```bash
python -m experiments.sweep --rps 0.1 0.2 0.4 --label vllm --url http://localhost:8001 --api openai --model YOUR_MODEL_NAME
python -m experiments.compare results/sweep_ours.json results/sweep_vllm.json
```

## Dashboard
```bash
uvicorn server.app:app --port 8000   # leave running
cd docker && docker compose up -d
```
Grafana http://localhost:3000 (initial default credentials: admin/admin): add the Prometheus data source http://prometheus:9090, set it as default and import dashboards/grafana_dashboard.json.

The dashboard contains 15 panels and 18 PromQL expressions.

### Dashboard Interpretation and Limitations

- Decode latency p95 represents the percentile of per-request average decode times, not individual inter-token latency.
- Stage contribution represents relative accumulated server-side stage durations, not an individual request's end-to-end latency.
- Estimated cost assumes one GPU at 2 USD per GPU-hour and does not represent actual billing.
- GPU telemetry requires supported CUDA and NVIDIA NVML access. Unavailable measurements are represented as NaN.
- GPU monitoring currently targets GPU index 0.
- Mock inference and CPU execution do not provide actual GPU inference measurements.
- Traffic-dependent panels may display No data during idle periods.
- Named Docker volumes preserve Grafana configuration and Prometheus historical metrics during normal container recreation.

See [Dashboard Documentation](docs/DASHBOARD.md) for all 15 panel descriptions, setup instructions, metric interpretation, validation results and limitations.

## Environment variables (server)
BACKEND=hf|mock, MODEL_NAME, DEVICE, MAX_CONCURRENCY, PROFILER_ENABLED, MAX_NEW_TOKENS_CAP, MAX_PROMPT_TOKENS, RESULTS_DIR,
INJECT_SLOW_TOKENIZER_MS, INJECT_CPU_PREPROCESS_MS.

## Profiling and Validation

Mock mode is intended for simulated inference and pipeline testing. Actual PyTorch profiling is supported by the Hugging Face backend on CPU or supported GPU devices.

The report includes memory and profiling artifacts only when their fingerprints match the run-specific verification manifest.

| Validation | Status |
|---|---|
| Dashboard panels | 15/15 visually verified |
| PromQL expressions | 18/18 executed successfully |
| Root-level regression tests | 24/24 passed |
| Application-level regression tests | 8/8 passed |
| Docker Compose configuration | Passed |
| Docker storage persistence | Passed |
| Prometheus connectivity | Passed |
| Grafana datasource connectivity | Passed |
| Run-specific artifact handling | Passed |
| Cross-run stale artifact rejection | Passed |
| Final mock load test | 179 successful requests, 0 failures |
| Final report generation | Passed |
| Final output file verification | Passed |
| Final post-review regression tests | 32/32 passed |
| Actual Hugging Face profiling | Pending |
| Actual GPU telemetry validation | Pending |

## Honesty rules

- Mock-backend numbers must never be presented as actual model performance.
- Clearly distinguish CPU inference from GPU inference.
- Estimated inference costs do not represent actual billing.
- Server-side stage contribution is not an individual request's end-to-end latency breakdown.
- Unavailable GPU telemetry must not be interpreted as genuine zero utilization.
- Report only validation results that have actually been obtained.

See docs/METHODOLOGY.md and docs/DASHBOARD.md for metric definitions and limitations.

## Structure
server/ loadgen/ analyzer/ experiments/ scripts/ tests/ dashboards/ docker/ docs/ results/
