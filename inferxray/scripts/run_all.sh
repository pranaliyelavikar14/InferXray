#!/usr/bin/env bash
# One command: start server, wait until ready, run load test, collect memory + profiler deep dive, build report.
# Examples:
#   bash scripts/run_all.sh
#   RPS=0.5 DUR=60 MAXNEW=16 bash scripts/run_all.sh
#   BACKEND=mock RPS=5 DUR=10 bash scripts/run_all.sh      (fast pipeline test, NOT real results)
set -e
cd "$(dirname "$0")/.."
RPS=${RPS:-0.2}; DUR=${DUR:-40}; MAXNEW=${MAXNEW:-8}; GPU_PRICE=${GPU_PRICE:-2.0}; SLA=${SLA:-10}; MIX=${MIX:-mixed}
PORT=${PORT:-8000}
mkdir -p results
rm -f results/spans.jsonl
SPAN_LOG=results/spans.jsonl MAX_CONCURRENCY=${MAX_CONCURRENCY:-2} \
  python -m uvicorn server.app:app --port "$PORT" > results/server.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
echo "Waiting for the server (first real-model start downloads the model, be patient)..."
ready=0
for i in $(seq 1 450); do
  if python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:$PORT/health').status_code==200 else 1)" 2>/dev/null; then ready=1; break; fi
  if ! kill -0 $SRV 2>/dev/null; then echo "Server stopped. Last log lines:"; tail -15 results/server.log; exit 1; fi
  sleep 2
done
[ "$ready" = 1 ] || { echo "Server not ready in time"; tail -15 results/server.log; exit 1; }
echo "Server ready. Running load test (rps=$RPS, duration=${DUR}s, max_new=$MAXNEW)..."
python -m loadgen.load_test --url "http://localhost:$PORT" --rps "$RPS" --duration "$DUR" --max-new "$MAXNEW" --mix "$MIX" --out results/run.jsonl
python -m scripts.collect_extras --url "http://localhost:$PORT"
python -m analyzer.report results/run.jsonl --gpu-price "$GPU_PRICE" --sla "$SLA" --out results/report.md
echo "Done. Open results/report.md and results/stage_share.png"
