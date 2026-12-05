# Changelog (review fixes)
- 4xx rejections now counted in `llm_request_rejected_total`; `llm_request_errors_total` documented as server-side (5xx) only. 500 behaviour unchanged.
- Windows-compatible peak memory (peak working set); `null`/"unavailable" instead of a misleading 0.
- `BACKEND` and `DEVICE` validated with clear errors (invalid value, CUDA requested but unavailable).
- Honest labels: approximate server-side TTFT, average decode time per token, estimated KV cache, estimated cost, network_other explanation.
- Report: failed requests, benchmark configuration (model, workload, seed, concurrency, device, date, GPU price), assumptions section, mock warning.
- Stale `memory.json` / `profile_top_ops.txt` / `trace.json` can no longer leak into a new report.
- Empty, malformed and zero-token inputs handled without crashing.
- Collection/profiling failures are recorded in `collect_status.json`, shown in the report, and make `run_all` finish with warnings (exit code 3).
- `/profile`: HTTP 501 on mock; trace path returned only when a trace file exists.
- Cross-platform runners: `python -m scripts.run_all`, `scripts.smoke_test`, `scripts.clean_results` (work in Windows cmd).
- FastAPI built-in OpenTelemetry layer disabled (fixes 'get_logger() takes 1 positional argument' crash on new FastAPI + opentelemetry-api 1.46); regression test added (tests/test_otel_compat.py).

## Second review round
- **CUDA device handling:** `DEVICE=cuda:N` is validated (format, availability, index range) and normalised; `synchronize()` and all memory queries use that device instead of the thread's default `cuda:0`; model calls and profiling run inside that device's context. `/health` shows `gpu_index`.
- **GPU poller:** monitors the GPU the model runs on (follows `CUDA_VISIBLE_DEVICES`), does nothing on CPU / mock, and is stopped (NVML shut down, thread joined) when the server stops.
- **Safer outputs:** atomic writes everywhere (`analyzer/fileio.py`); `run_all` builds each run in `results/.staging` and promotes it only on success (failed runs go to `results/last_failed_run/`); an all-failed `load_test` writes `run.jsonl.failed`; a report without successful requests writes `report.failed.md`; `collect_extras` validates before writing. Previous valid results are never destroyed.
- **Validated supplementary JSON:** meta / memory / collect-status files must be JSON objects; wrong types or missing fields are shown as "unavailable" / "not recorded" instead of crashing. Stage timings and records with NaN, negative or inconsistent values are skipped and counted as malformed.
- **Experiment helpers:** busy-port check before starting the server, readiness only when the answering app is InferXray, log file always closed, process always stopped (terminate, then kill), port released before the next scenario; `127.0.0.1` instead of `localhost`.
- **Input validation:** `load_test`, `run_all`, `run_experiments`, `sweep`, `compare`, `clean_results` and server env settings (`MAX_CONCURRENCY=0` etc.) reject bad values with clear messages; sweep labels cannot contain path characters; a failed rate level no longer crashes a sweep.
- **Docs:** new `docs/DASHBOARD.md` (setup, every panel and metric, GPU gauges, troubleshooting) replaces the removed detailed dashboard notes; README, METRICS, ARCHITECTURE updated.
- **Tests:** environment set-up moved to `tests/conftest.py` (restored and cleaned at session end, no import-time side effects); new tests for devices, GPU poller, atomic writes, failed-run protection, malformed supplementary JSON, collection validation, port conflicts, process cleanup, argument validation and run_all staging.
