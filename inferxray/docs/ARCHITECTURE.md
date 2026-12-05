# Architecture

```
load generator --HTTP--> FastAPI server ------------------------------------------+
  (Poisson, mixed         |  preprocess -> tokenize -> [queue_wait] -> prefill -> decode -> detokenize
   prompt lengths)        |       each stage timed ----> Prometheus histograms + results/spans.jsonl
                          |  /metrics  /memory  /profile (torch.profiler)  /health
                          +-- GPU poller (pynvml): util, memory, power of the GPU the model runs on (GPU backend only)
                                         |
              Prometheus -> Grafana dashboard           analyzer -> report.md (+ chart)
                                                         experiments: validate | overhead | sweep | compare
```
- `server/backends.py`: `hf` (real model, KV-cache decode loop; CUDA sync and memory queries are pinned to the configured `cuda:N`) and `mock` (simulated, for fast pipeline tests only).
- `server/gpu.py`: GPU metrics poller that follows the model's GPU and stops cleanly; `server/config.py`: validated env settings.
- `analyzer/fileio.py`: atomic writes, so a failed run never destroys earlier valid results.
- `scripts/run_all.py`: builds a run in `results/.staging` and moves it into `results/` only when it succeeded.
- `analyzer/analyze.py`: stage shares, TTFT, per-token latency, goodput, cost, and `diff_stages` (regression localisation).
- `experiments/`: injected-bottleneck validation, profiler overhead, load sweep, comparison with vLLM.
