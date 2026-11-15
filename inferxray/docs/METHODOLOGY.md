# Methodology

## Goal
Show that lightweight instrumentation attributes most request latency to named stages and finds injected bottlenecks.

## Reference stack
FastAPI + Hugging Face Transformers (default Qwen2.5-0.5B-Instruct, check its licence) with a manual KV-cache decode loop,
so prefill and per-token decode are timed separately. Requests share the model under an asyncio semaphore
(`MAX_CONCURRENCY`); this is NOT continuous batching. A `mock` backend (sleeps) exists only to test the pipeline fast.

## Stages and metrics
preprocess, tokenize, queue_wait, prefill, decode, detokenize (server side); network_other = client e2e minus server stages.
Metrics: stage shares, share of e2e explained, TTFT p50/p95/p99, decode time per token, e2e p50/p95/p99, throughput,
goodput within an SLA, cost per 1M tokens and per 1k requests (= GPU $/hr x wall time / tokens), memory breakdown, profiler overhead.

## Bottleneck validation
Three faults are injected (slow tokenizer, CPU-bound preprocessing, serialized queue). Detection = the stage with the largest increase
in mean time versus a baseline run (`diff_stages`). We also record whether the injected stage appears in the top 3 by share.
Detection accuracy = detected / injected. Report the injection size (`INJECT_MS`) and load used.

## Overhead
Throughput with `PROFILER_ENABLED=0` vs `1` (Prometheus export + span logging), alternating order over `REPS` repetitions.
The cheap stage timers stay on in both modes. Use several repetitions: on a small VM the noise can exceed the real overhead.

## Load sweep and comparison
`experiments.sweep` runs several request rates and plots a throughput-latency curve and goodput.
Run it against our server and (optionally) a vLLM server (`--url ... --api openai --model NAME`) and overlay with `experiments.compare`.
Compare at equal latency, not only equal throughput.

## Protocol
Warm-up request, fixed seed, same prompts and load per scenario, record GPU/driver/CUDA/PyTorch versions (the report prints what it can).

## Limitations (state them in the report)
Single machine and small model, greedy decoding, no real batching, assumed GPU price, CPU-only results if no GPU was used,
Nsight traces are a manual step (docs/NSIGHT.md), the vLLM comparison path and Dockerfile were not exercised in the author's sandbox.
