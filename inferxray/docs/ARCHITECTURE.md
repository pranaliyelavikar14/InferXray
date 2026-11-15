# Architecture

```
load generator --HTTP--> FastAPI server ------------------------------------------+
  (Poisson, mixed         |  preprocess -> tokenize -> [queue_wait] -> prefill -> decode -> detokenize
   prompt lengths)        |       each stage timed ----> Prometheus histograms + results/spans.jsonl
                          |  /metrics  /memory  /profile (torch.profiler)  /health
                          +-- GPU poller (pynvml): util, memory, power
                                         |
              Prometheus -> Grafana dashboard           analyzer -> report.md (+ chart)
                                                         experiments: validate | overhead | sweep | compare
```
- `server/backends.py`: `hf` (real model, KV-cache decode loop) and `mock` (simulated, for fast pipeline tests only).
- `analyzer/analyze.py`: stage shares, TTFT, per-token latency, goodput, cost, and `diff_stages` (regression localisation).
- `experiments/`: injected-bottleneck validation, profiler overhead, load sweep, comparison with vLLM.
