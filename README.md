# InferXray

## Inference Cost & Latency Profiler for LLM Serving Stacks

InferXray is a profiling and performance analysis project for understanding the behaviour of Large Language Model (LLM) inference.

Instead of looking only at the overall latency of an inference request, InferXray focuses on understanding **where the latency comes from, how GPU and memory resources are being used, and which parts of the inference workload contribute to performance bottlenecks**.

The project uses **vLLM** as the LLM serving stack and combines stage-level timing with GPU and system-level profiling to build a structured view of inference performance.

---

## The Problem

LLM inference is not a single operation. A request passes through different stages such as tokenization, prefill and decode, and each stage can behave differently depending on the model, workload, batch size and hardware.

A single end-to-end latency value can tell us that a request is slow, but it does not explain **why** it is slow.

For example, performance may be affected by:

- High latency in a particular inference stage
- Low or uneven GPU utilization
- High GPU memory usage
- Memory bandwidth limitations
- Expensive CUDA operations or kernels
- Differences in behaviour across models and workloads

Existing monitoring and serving metrics provide useful information, but the project focuses on connecting these measurements at a more detailed level for performance analysis.

---

## What is InferXray?

InferXray is designed to profile an LLM inference workload and organize the collected information into a form that can be analysed for performance bottlenecks.

The main inference stages considered are:

- **Tokenization** — converting input text into tokens
- **Prefill** — processing the input context before generation
- **Decode** — generating output tokens step by step

The profiling pipeline is designed around the following flow:

~~~text
                    LLM Request
                         |
                         v
                       vLLM
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
       Tokenization   Prefill     Decode
             |           |           |
             +-----------+-----------+
                         |
                         v
                  Profiling Data
                         |
                         v
                Performance Analysis
                         |
                         v
                Bottleneck Detection
                         |
                         v
                  Top-3 Findings
                         |
                         v
                     Dashboard
~~~

The exact stage-level instrumentation is refined around the actual vLLM serving and profiling setup.

---

## What does the project measure?

InferXray combines several types of performance information.

### Request and Latency Metrics

- End-to-end latency
- Time to First Token (TTFT)
- Inter-Token Latency (ITL)
- Time Per Output Token (TPOT)
- Input token count
- Output token count
- Throughput
- Stage-wise latency
- P95 latency

### GPU and Memory Metrics

- GPU utilization
- GPU memory usage
- Memory utilization
- CUDA activity
- CUDA kernel timing
- CUDA memory operations
- CPU/GPU execution behaviour

### Cost

Inference cost is considered as a separate analysis dimension.

The planned cost estimation will use execution time, hardware usage and workload characteristics rather than treating cost itself as a direct performance bottleneck.

---

## How InferXray identifies bottlenecks

The objective is not only to collect profiling numbers.

The collected metrics are analysed to answer questions such as:

~~~text
Where is the performance issue?
            |
            v
Which inference stage is affected?
            |
            v
Which operation or kernel is involved?
            |
            v
What evidence supports the finding?
            |
            v
What is the impact on latency,
GPU utilization or memory?
            |
            v
Top-3 Bottleneck Report
~~~

The bottleneck detection logic will be based on actual profiling results from the experiments.

The project does not assume a bottleneck in advance. Instead, the profiling data is used to identify and explain the observed behaviour.

---

## System Workflow

The overall project workflow is:

~~~text
LLM Serving
     |
     v
Inference Workload
     |
     v
InferXray Profiling
     |
     +-------------------+
     |                   |
     v                   v
Stage Metrics       GPU / Memory Metrics
     |                   |
     +---------+---------+
               |
               v
       Performance Analysis
               |
               v
      Bottleneck Detection
               |
               v
       Structured Results
               |
               v
           Dashboard
~~~

This also defines the dependency between the main team components:

~~~text
Sharvani
Serving + Workload
        |
        v
Pranali
Core Profiling + Analysis
        |
        v
Metrics
        |
        v
Bottleneck Detection
        |
        v
Chinmay
Dashboard
~~~

---

## Technology Stack

| Area | Technology |
|---|---|
| Programming Language | Python |
| LLM Serving | vLLM |
| ML / Profiling | PyTorch Profiler |
| System Profiling | NVIDIA Nsight Systems |
| Kernel Analysis | NVIDIA Nsight Compute |
| Monitoring / Visualization | Grafana |
| Version Control | Git + GitHub |
| Execution Environment | Remote GPU infrastructure |

The local development environment is mainly used for developing and testing the profiling components. Heavy LLM serving and detailed GPU profiling are intended to run on remote GPU infrastructure.

---

## Project Structure

The repository is being developed incrementally as the different components are implemented.

~~~text
InferXray/
|
+-- src/
|   +-- profiler/
|       +-- stage_timer.py
|       +-- profiling_result.py
|       +-- inference_profiler.py
|
+-- tests/
|   +-- test_stage_timer.py
|   +-- test_profiling_result.py
|   +-- test_inference_profiler.py
|
+-- serving/          # LLM serving and workload configuration
+-- collectors/       # Metric collection
+-- analysis/         # Performance analysis
+-- dashboard/        # Result visualization
+-- benchmarks/       # Benchmark configurations
+-- configs/          # Project configurations
+-- scripts/          # Utility scripts
+-- results/          # Profiling results
+-- docs/             # Project documentation
|
+-- README.md
+-- .gitignore
~~~

The repository structure will continue to grow as the serving, metric collection, analysis and dashboard components are integrated.

---

## Current Implementation

The first part of InferXray focuses on building the profiling foundation before connecting it to a real LLM serving workload.

### Implemented

#### Stage Timing

`StageTimer` measures the execution time of an individual inference stage.

It currently provides:

- Stage name
- Duration in milliseconds
- Start / stop timing
- Validation for incorrect timer usage

#### Structured Profiling Results

`ProfilingResult` stores the timing information collected from multiple stages.

It currently supports:

- Total duration
- Per-stage timing
- Stage percentage contribution
- JSON-friendly output

Example structure:

~~~json
{
  "stages": [
    {
      "stage": "tokenization",
      "duration_ms": 2.0
    },
    {
      "stage": "prefill",
      "duration_ms": 40.0
    },
    {
      "stage": "decode",
      "duration_ms": 100.0
    }
  ],
  "total_duration_ms": 142.0
}
~~~

The values above are example test data and are **not real LLM profiling measurements**.

#### Inference Profiler

`InferenceProfiler` provides a simple layer for measuring multiple inference stages and returning a structured `ProfilingResult`.

This establishes the basic interface that will later be connected to the actual inference workload.

---

## Testing

The current profiling foundation is covered by automated tests using `pytest`.

Current test coverage includes:

- Stage timing
- Multiple inference stages
- Profiling result creation
- Total duration calculation
- Stage percentage calculation
- Structured result conversion
- Inference profiler behaviour

Current local test result:

~~~text
6 passed
~~~

These tests validate the profiling components themselves. They do **not** represent real vLLM, GPU or LLM performance measurements.

---

## Serving and Profiling Plan

The next stage is to connect the profiling foundation with the actual LLM serving environment.

The planned flow is:

~~~text
Remote GPU Environment
        |
        v
       vLLM
        |
        v
Reference LLM Workload
        |
        v
Baseline Inference
        |
        v
Request-level Metrics
        |
        v
Stage-level Profiling
        |
        v
GPU / Memory Profiling
        |
        v
Performance Analysis
        |
        v
Bottleneck Detection
~~~

The project will first validate the complete pipeline with a manageable reference workload before expanding the experiments.

---

## Reference Research

The main reference paper for the project is:

**Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference**

The paper studies GPU bottlenecks in large-batch LLM inference using vLLM and NVIDIA profiling tools.

It provides useful direction for studying:

- GPU utilization
- GPU memory behaviour
- Memory bandwidth
- Attention-related execution
- CUDA kernel behaviour
- Large-batch inference performance

The paper is used as a research reference for designing our experiments and profiling approach.

InferXray does not assume that the same bottlenecks will occur in every workload. The project will use its own profiling experiments to determine where and why bottlenecks occur.

---

## Development Roadmap

### Phase 1 — Profiling Foundation

- [x] Stage timing
- [x] Structured profiling results
- [x] Stage percentage calculation
- [x] Basic inference profiler
- [x] Unit tests

### Phase 2 — LLM Serving

- [ ] Remote GPU environment
- [ ] vLLM setup
- [ ] Reference model
- [ ] Working inference workload
- [ ] Baseline measurements

### Phase 3 — Real Profiling

- [ ] Stage-wise latency profiling
- [ ] TTFT / ITL / TPOT measurements
- [ ] GPU utilization
- [ ] GPU memory measurements
- [ ] CUDA profiling
- [ ] Kernel-level analysis

### Phase 4 — Performance Analysis

- [ ] Combine stage and GPU metrics
- [ ] Analyse performance behaviour
- [ ] Identify bottleneck candidates
- [ ] Generate Top-3 bottleneck findings

### Phase 5 — Multi-Model Experiments

- [ ] Run experiments across selected reference models
- [ ] Compare model and workload behaviour
- [ ] Study the effect of batch size and workload characteristics

### Phase 6 — Dashboard and Final Analysis

- [ ] Connect processed results to dashboard
- [ ] Visualize latency and resource usage
- [ ] Add P95 analysis
- [ ] Add cost estimation
- [ ] Validate final results

---

## Current Status

The project is currently in the **profiling foundation and serving-integration stage**.

The core local profiler has been implemented and tested. The next major milestone is to connect it with the vLLM serving workload on remote GPU infrastructure and collect the first real profiling results.

The current local test data is only used to validate the profiler implementation. Real LLM performance conclusions will be made only after the remote serving and profiling experiments are completed.

---

## Team

| Member | Responsibility |
|---|---|
| Pranali Yelavikar | Core Profiling & Performance Analysis |
| Sharvani | LLM Serving & Backend Integration |
| Chinmay | Metrics Pipeline & Dashboard |

The components are designed to integrate rather than operate as separate projects.

---

## Expected Outcome

The final version of InferXray aims to provide a structured view of LLM inference performance by connecting:

**Inference Stage → Latency → GPU/Memory Behaviour → Performance Analysis → Bottleneck**

The intended result is a profiling workflow that can help answer not only:

> "How long did the inference take?"

but also:

> "Which stage or operation contributed to the latency, what was happening on the GPU and memory side, and what evidence supports the identified bottleneck?"

---

## Project Status

InferXray is currently under active development.

The repository is private during development while the profiling, serving and analysis components are being integrated.
