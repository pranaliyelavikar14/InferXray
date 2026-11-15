# Notes to explain the LLM part (use your own words)

1. **Problem**: nobody can say where an LLM request spends its time. We measure it per stage.
2. **Server**: FastAPI + a real model (Qwen2.5-0.5B). We wrote the decode loop by hand with the KV cache so prefill (reading the prompt) and decode (one token at a time) are timed separately.
3. **Stages**: preprocess, tokenize, queue wait, prefill, decode, detokenize. Client time minus server time = network/other, so all time is attributed.
4. **Load generator**: requests arrive at random times (Poisson) with different prompt lengths, like real traffic.
5. **Analyzer**: share of latency per stage, top 3 bottlenecks with advice, TTFT, per-token latency, goodput (requests within SLA), cost per 1M tokens = GPU price x time / tokens.
6. **Validation**: we inject slow tokenizer, CPU-heavy preprocessing, and a serialized queue, then check the analyzer finds the stage that got slower versus a baseline run.
7. **Overhead**: we run with the metrics/logging on and off and compare throughput (goal: under 5%).
8. **Memory**: weights + KV-cache size per token from the formula 2 x layers x kv_heads x head_dim x bytes.
9. **Honest limits**: reference server (no real continuous batching); say whether results are CPU or GPU; mock backend numbers are never reported.
Questions to be ready for: why delta instead of top stage? (decode dominates, so a 150 ms tokenizer would hide in the shares); why separate prefill and decode? (different bottlenecks: compute-bound vs memory-bound).
