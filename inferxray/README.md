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
Grafana http://localhost:3000 (admin/admin): add Prometheus data source `http://prometheus:9090`, import `dashboards/grafana_dashboard.json`.

## Environment variables (server)
BACKEND=hf|mock, MODEL_NAME, DEVICE, MAX_CONCURRENCY, PROFILER_ENABLED, MAX_NEW_TOKENS_CAP, MAX_PROMPT_TOKENS, RESULTS_DIR,
INJECT_SLOW_TOKENIZER_MS, INJECT_CPU_PREPROCESS_MS.

## Honesty rules
Mock-backend numbers are never real results. Say whether results are CPU or GPU. See docs/METHODOLOGY.md for limits.

## Structure
server/ loadgen/ analyzer/ experiments/ scripts/ tests/ dashboards/ docker/ docs/ results/
