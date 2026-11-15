#!/usr/bin/env bash
# Fast end-to-end test of the whole pipeline with the SIMULATED backend (no model download, ~2 minutes).
# Proves the code, load generator, analyzer, report and validation work on this machine. NOT real results.
set -e
cd "$(dirname "$0")/.."
export BACKEND=mock
pytest -q
RPS=5 DUR=8 MAXNEW=16 PORT=8011 bash scripts/run_all.sh
RPS=12 DUR=10 MAXNEW=16 INJECT_MS=150 python -m experiments.run_experiments validate
echo "SMOKE TEST PASSED. Now delete mock outputs before real runs:  find results -type f ! -name .gitkeep -delete"
