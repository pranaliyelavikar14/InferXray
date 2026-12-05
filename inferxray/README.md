# InferXRay: X-ray for LLM serving (Project 6, serving-stack side)

InferXRay shows where an LLM request spends its time and money. It includes an instrumented reference LLM server, load generator, bottleneck analyzer (stage shares, TTFT, per-token latency, goodput, cost),
memory breakdown, torch.profiler deep dive, load sweeps, vLLM comparison hooks, injected-bottleneck validation, overhead test,
Prometheus/Grafana dashboard.

## Quick start (Windows cmd, Linux, macOS)
```
python -m venv .venv
.venv\Scripts\activate            (Windows cmd)        source .venv/bin/activate   (Linux/macOS)
pip install torch                   (CUDA build from pytorch.org if you have an NVIDIA GPU)
pip install -r requirements.txt
python -m scripts.check_env
python -m pytest -q
python -m scripts.smoke_test        (~2 min, SIMULATED model, proves the pipeline works, NOT real results)
python -m scripts.clean_results     (delete the fake outputs)
python -m scripts.run_all           (REAL run: server + load + memory + profiler + report)
```
Exit codes of `run_all`: 0 = ok, 1 = failed (no successful requests, or the port is busy), 3 = finished WITH WARNINGS (memory/profiler collection failed).
`run_all` builds the run in `results/.staging` and moves it into `results/` only if it had successful requests, so a failed run never
destroys the previous valid results (its files are kept in `results/last_failed_run/`). `load_test` and the report behave the same way:
an all-failed load test is written to `run.jsonl.failed`, and a report with no successful requests to `report.failed.md`.

## Real experiments
Linux/macOS: `RPS=0.5 DUR=40 MAXNEW=8 REPS=3 python -m experiments.run_experiments validate`
Windows cmd:
```
set RPS=0.5
set DUR=40
set MAXNEW=8
set REPS=3
python -m experiments.run_experiments validate
python -m experiments.run_experiments overhead
python -m experiments.sweep --rps 0.1 0.2 0.4 --duration 40 --max-new 8 --label ours
```
Outputs go to `results/` (report.md, stage_share.png, validation.json, overhead.json, sweep_ours.png/json, memory.json, profile_top_ops.txt, trace.json, collect_status.json).
Read `docs/METRICS.md` for what each metric really means. Experiment scripts validate their inputs (rates, durations, labels, URLs) and exit with a clear error instead of a traceback.

## Compare with vLLM (needs a GPU machine with vLLM; optional)
```bash
python -m experiments.sweep --rps 0.1 0.2 0.4 --label vllm --url http://localhost:8001 --api openai --model YOUR_MODEL_NAME
python -m experiments.compare results/sweep_ours.json results/sweep_vllm.json
```

## Dashboard (Prometheus + Grafana)
```bash
python -m uvicorn server.app:app --port 8000   # leave running (Linux Docker: add --host 0.0.0.0)
cd docker && docker compose up -d
```
Grafana http://localhost:3000 (admin/admin): add Prometheus data source `http://prometheus:9090` (make it the default), import `dashboards/grafana_dashboard.json`.
Panel-by-panel explanation, the full metric list, GPU-gauge behaviour and troubleshooting: **`docs/DASHBOARD.md`**.

## Environment variables (server)
BACKEND=hf|mock, MODEL_NAME, DEVICE (`cpu`, `cuda` or `cuda:N`; unset = auto), MAX_CONCURRENCY (>= 1), PROFILER_ENABLED, MAX_NEW_TOKENS_CAP,
MAX_PROMPT_TOKENS, RESULTS_DIR, INJECT_SLOW_TOKENIZER_MS, INJECT_CPU_PREPROCESS_MS. Invalid values stop the server with a clear message.
Experiment helpers also read `SERVER_START_TIMEOUT` (seconds to wait for the server, default 900) and `PORT`; a busy port is reported before anything starts.

## Honesty rules
Mock-backend numbers are never real results (see docs/METRICS.md). Say whether results are CPU or GPU. See docs/METHODOLOGY.md for limits.

## Structure
server/ loadgen/ analyzer/ experiments/ scripts/ tests/ dashboards/ docker/ docs/ results/
