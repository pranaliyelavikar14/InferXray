# Report: Inference Cost and Latency Profiler (LLM serving side)
## 1. Problem and research question
## 2. System design (use docs/ARCHITECTURE.md diagram)
## 3. Setup (machine, CPU/GPU, driver, CUDA, PyTorch, transformers versions, model and licence)
## 4. Results (every number from YOUR runs)
- 4.1 Per-stage breakdown and top 3 bottlenecks (results/report.md, stage_share.png)
- 4.2 TTFT, per-token latency, goodput, cost per 1M tokens
- 4.3 Load sweep / throughput-latency curve (results/sweep_ours.png) [+ vLLM comparison if done]
- 4.4 Injected-bottleneck validation (results/validation.json)
- 4.5 Profiler overhead (results/overhead.json, state REPS)
- 4.6 Memory breakdown and torch.profiler top operators
## 5. Limitations (CPU vs GPU, no real batching, VM noise)
## 6. Future work
## 7. Reproduction commands (copy from README)
