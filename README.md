हो 👍 खाली **पूर्ण README.md एकाच code block मध्ये** दिला आहे.
फक्त **या पूर्ण block ला Ctrl+A → Ctrl+C → README.md मध्ये Ctrl+V** कर.

````markdown
# 🔍 InferXray

### Inference Cost & Latency Profiler for LLM Serving Stacks

> **Measure where LLM inference time, GPU resources, memory, and cost are spent — and identify the top performance bottlenecks.**

InferXray is a profiling and performance-analysis system for Large Language Model (LLM) inference workloads.

Instead of looking only at overall request latency, InferXray aims to provide **stage-wise and GPU-level visibility** across the LLM inference pipeline, helping identify where performance bottlenecks occur and how they affect latency, memory usage, GPU utilization, and estimated inference cost.

---

## 🎯 Why InferXray?

LLM serving systems can provide overall request-level metrics such as latency and throughput, but these values alone do not always explain **why an inference request is slow or expensive**.

An inference request passes through multiple stages, including:

- Tokenization
- Prefill
- Decode

Different stages can behave differently in terms of:

- Execution time
- GPU utilization
- GPU memory usage
- CPU/GPU activity
- Kernel execution
- Memory access
- Inference cost

InferXray focuses on breaking down this behavior so that performance problems can be analyzed at a more meaningful level.

---

# 📌 Problem Statement

Existing LLM monitoring and serving systems commonly provide aggregate metrics such as:

- End-to-end latency
- Throughput
- Token counts
- GPU utilization
- Memory usage

However, aggregate metrics may not clearly answer questions such as:

- Which inference stage contributes most to latency?
- Is the workload compute-bound or memory-bound?
- Where is GPU utilization low or underutilized?
- Which operation or kernel is consuming significant execution time?
- How does memory pressure affect inference performance?
- Which bottlenecks have the greatest performance impact?
- How does inference behavior change across different models and workloads?

### InferXray aims to address this gap by providing:

**Stage-aware profiling → Performance analysis → Bottleneck detection → Structured results → Dashboard visualization**

---

# 🚀 Project Approach

InferXray follows a staged profiling and analysis workflow:

```text
LLM Request
     ↓
vLLM Serving Stack
     ↓
Stage-aware InferXray Instrumentation
     ↓
Tokenization / Prefill / Decode
     ↓
Latency + GPU Utilization + Memory + Cost
     ↓
Performance Analysis
     ↓
Bottleneck Detection
     ↓
Top-3 Bottleneck Report
     ↓
Dashboard
````

The exact stage-level measurements will depend on the final serving and profiling setup.

---

# 🧠 LLM Inference Pipeline

InferXray focuses on the major stages of LLM inference.

### 1. Tokenization

The input text is converted into tokens that can be processed by the model.

**Example metrics:**

* Tokenization latency
* Input token count

---

### 2. Prefill

The model processes the complete input/context sequence.

Prefill is generally associated with processing the prompt and establishing the required context for generation.

**Example metrics:**

* Prefill latency
* Input tokens
* GPU utilization
* GPU memory activity
* Important kernels/operations

---

### 3. Decode

The model generates output tokens iteratively.

Decode can become performance-sensitive because generation happens token-by-token.

**Example metrics:**

* Decode latency
* Output tokens
* Inter-token latency
* GPU utilization
* Memory behavior
* Kernel execution

---

# 📊 What InferXray Measures

InferXray is designed around four major metric categories.

## 1. Latency Metrics

* End-to-end latency
* Time To First Token (TTFT)
* Inter-Token Latency (ITL)
* Time Per Output Token (TPOT)
* Stage-wise latency
* P95 latency

P95 latency will be considered after the basic profiling pipeline is stable.

---

## 2. GPU & Memory Metrics

* GPU utilization
* GPU memory usage
* GPU memory utilization
* GPU activity
* CPU/GPU timeline
* CUDA kernel execution
* CUDA memory operations
* Memory-related performance behavior

These metrics help determine whether a workload is primarily affected by computation or memory behavior.

---

## 3. LLM Performance Metrics

* Input token count
* Output token count
* Throughput
* Requests processed
* Tokens processed
* Batch-related behavior
* Model-specific performance

---

## 4. Cost Metrics

InferXray will also consider approximate inference cost based on:

* Hardware usage
* Execution time
* Workload characteristics
* Model usage
* Number of processed requests/tokens

Cost estimation will be implemented after the core profiling pipeline and hardware methodology are stable.

> **Note:** Cost is treated as a performance/economic metric. It is not itself a bottleneck category.

---

# 🔎 Bottleneck Detection

One of the main goals of InferXray is to move from:

> **"The LLM is slow."**

to:

> **"This stage/operation is contributing significantly to the observed performance problem."**

The bottleneck analysis will examine:

```text
Bottleneck
    ↓
Where?
    ↓
Which Stage?
    ↓
Which Operation / Kernel?
    ↓
Why?
    ↓
What is the Impact?
    ├── Latency
    ├── GPU Utilization
    ├── Memory
    └── Cost
```

The final system will generate a **Top-3 Bottleneck Report** based on measured profiling data.

Actual bottlenecks and numerical results will be determined through benchmark and profiling experiments rather than assumed in advance.

---

# 🏗️ System Architecture

```text
                    ┌──────────────────────┐
                    │      LLM Request     │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │    vLLM Serving      │
                    │       Stack          │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ InferXray Profiling  │
                    │   Instrumentation    │
                    └──────────┬───────────┘
                               │
                 ┌─────────────┼─────────────┐
                 │             │             │
                 ▼             ▼             ▼
          Tokenization      Prefill       Decode
                 │             │             │
                 └─────────────┼─────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Metrics Collection   │
                    │                      │
                    │ Latency              │
                    │ GPU Utilization      │
                    │ Memory               │
                    │ Throughput           │
                    │ Cost                 │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Performance Analysis │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ Bottleneck Detection │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │   Top-3 Bottlenecks  │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │      Dashboard       │
                    └──────────────────────┘
```

---

# 🛠️ Technology Stack

| Component            | Technology                |
| -------------------- | ------------------------- |
| Programming Language | Python                    |
| LLM Serving          | vLLM                      |
| CPU/GPU Profiling    | PyTorch Profiler          |
| System Profiling     | NVIDIA Nsight Systems     |
| Kernel Analysis      | NVIDIA Nsight Compute     |
| Metrics              | vLLM / profiling outputs  |
| Dashboard            | Grafana                   |
| Version Control      | Git & GitHub              |
| Compute Environment  | Remote GPU infrastructure |

---

# 👥 Team & Responsibilities

| Team Member           | Responsibility                        |
| --------------------- | ------------------------------------- |
| **Pranali Yelavikar** | Core Profiling & Performance Analysis |
| **Sharvani**          | LLM Serving & Backend Integration     |
| **Chinmay**           | Metrics Pipeline & Dashboard          |

---

# 🔄 Team Workflow

The project components are connected through the following workflow:

```text
SHARVANI
Serving + Workload
       │
       ▼
PRANALI
Profiling
       │
       ▼
Metrics
       │
       ▼
Performance Analysis
       │
       ▼
Bottleneck Detection
       │
       ▼
CHINMAY
Dashboard
```

This allows each team member to work on a clearly defined component while keeping the overall pipeline connected.

---

# 📂 Repository Structure

```text
InferXray/
│
├── src/
│   ├── profiler/
│   │   ├── stage_timer.py
│   │   ├── profiling_result.py
│   │   └── inference_profiler.py
│   │
│   ├── collectors/
│   │
│   ├── analysis/
│   │
│   └── utils/
│
├── serving/
│
├── dashboard/
│
├── benchmarks/
│
├── configs/
│
├── scripts/
│
├── tests/
│   ├── test_stage_timer.py
│   ├── test_profiling_result.py
│   └── test_inference_profiler.py
│
├── results/
│
├── docs/
│
├── README.md
└── .gitignore
```

The repository structure may evolve as the implementation progresses.

---

# 🧩 Folder Ownership

## Pranali — Core Profiling & Performance Analysis

Primary areas:

```text
src/profiler/
src/analysis/
tests/
```

Responsibilities:

* Stage-level timing
* Profiling data structures
* Inference profiling
* Performance analysis
* Bottleneck detection
* Profiling validation
* Profiling-related tests

---

## Sharvani — LLM Serving & Backend Integration

Primary areas:

```text
serving/
configs/
```

Responsibilities:

* vLLM setup
* Model serving
* Inference workload
* Serving configuration
* Backend integration
* Remote GPU serving environment

---

## Chinmay — Metrics Pipeline & Dashboard

Primary areas:

```text
src/collectors/
dashboard/
results/
```

Responsibilities:

* Metrics collection
* Metrics processing
* Dashboard integration
* Visualization
* Processed profiling results

---

# 📈 Dashboard Vision

The final dashboard is intended to provide an easy-to-understand view of LLM performance.

Possible dashboard sections include:

### Request Overview

* Total requests
* End-to-end latency
* TTFT
* ITL / TPOT
* Input tokens
* Output tokens
* Throughput

### Stage-wise Performance

```text
Tokenization   → Latency
Prefill        → Latency
Decode         → Latency
```

### GPU & Memory

* GPU utilization
* GPU memory usage
* Memory utilization
* GPU activity

### Bottleneck Analysis

```text
Top 1 → Bottleneck
Top 2 → Bottleneck
Top 3 → Bottleneck
```

Each bottleneck should provide supporting evidence from profiling data.

### Cost

* Approximate execution cost
* Cost per request
* Cost-related observations

The dashboard should consume **processed profiling data** rather than requiring users to interpret raw profiler traces.

---

# 🧪 Profiling & Experimentation Strategy

InferXray will use a controlled experimentation workflow.

## Step 1 — Serving Validation

* Configure remote GPU environment
* Install required dependencies
* Verify CUDA/PyTorch/vLLM
* Start vLLM server
* Verify successful inference

---

## Step 2 — Baseline Benchmark

Capture basic serving metrics before detailed profiling.

Example metrics:

* TTFT
* ITL / TPOT
* End-to-end latency
* Input tokens
* Output tokens
* Throughput

---

## Step 3 — Stage Profiling

Measure:

```text
Tokenization
     ↓
Prefill
     ↓
Decode
```

and calculate their contribution to overall execution time.

---

## Step 4 — GPU Profiling

Use appropriate profiling tools to investigate:

* GPU utilization
* CUDA kernels
* Memory operations
* CPU/GPU timeline
* Memory behavior
* Important performance-sensitive operations

---

## Step 5 — Performance Analysis

Convert profiling information into structured metrics.

Example:

```text
Stage
Duration
Percentage of Total Time
GPU Utilization
Memory Usage
Important Operations
```

---

## Step 6 — Bottleneck Detection

Use the measured metrics to identify significant performance bottlenecks.

The system should answer:

```text
Where is the bottleneck?
Why is it occurring?
What evidence supports it?
What is its performance impact?
```

---

# 🧠 Reference Research

The primary reference paper for the project is:

> **"Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference"**

The paper investigates GPU bottlenecks in large-batch LLM inference using vLLM and NVIDIA profiling tools.

The paper studies models including:

* OPT-1.3B
* OPT-2.7B
* Llama-2-7B
* Llama-2-13B

and uses profiling tools such as:

* NVIDIA Nsight Systems
* NVIDIA Nsight Compute

The paper reports memory-related performance behavior in large-batch decode attention workloads.

InferXray will use this research as a reference point and will **measure the behavior of its own workloads rather than assuming that the same bottlenecks will occur**.

---

# 🧪 Model & Workload Strategy

The project will initially validate the profiling pipeline using **one manageable reference model** before expanding the experiments.

The broader experimental plan is to evaluate the reference models used in the selected research paper where the available remote compute environment allows it.

This staged approach helps validate the complete pipeline before increasing model and workload complexity.

---

# 🗺️ Development Roadmap

## Phase 1 — Project Setup

* [x] Define project objective
* [x] Finalize vLLM as serving stack
* [x] Define team responsibilities
* [x] Create GitHub repository
* [x] Define initial architecture

---

## Phase 2 — Core Profiling Foundation

* [x] Implement stage timer
* [x] Create structured profiling result
* [x] Calculate stage percentages
* [x] Implement inference profiler
* [x] Add automated tests

---

## Phase 3 — Remote Serving Environment

* [ ] Select available remote GPU environment
* [ ] Configure environment
* [ ] Verify CUDA
* [ ] Verify PyTorch
* [ ] Verify vLLM
* [ ] Deploy reference model
* [ ] Run successful inference

---

## Phase 4 — Real Profiling

* [ ] Capture baseline metrics
* [ ] Measure stage-level latency
* [ ] Collect GPU utilization
* [ ] Collect GPU memory metrics
* [ ] Capture CUDA profiling information
* [ ] Analyze important operations/kernels

---

## Phase 5 — Bottleneck Analysis

* [ ] Build performance-analysis pipeline
* [ ] Identify stage-level bottlenecks
* [ ] Analyze GPU/memory behavior
* [ ] Generate Top-3 bottleneck report
* [ ] Validate results across workloads

---

## Phase 6 — Multi-Model Experiments

* [ ] Expand to reference models
* [ ] Run controlled workloads
* [ ] Compare performance
* [ ] Analyze model-dependent behavior

---

## Phase 7 — Dashboard

* [ ] Prepare processed metrics
* [ ] Connect metrics to dashboard
* [ ] Add latency visualizations
* [ ] Add GPU/memory visualizations
* [ ] Add bottleneck section
* [ ] Add cost information

---

## Phase 8 — Final Validation

* [ ] Validate profiling accuracy
* [ ] Validate benchmark results
* [ ] Add P95 latency analysis
* [ ] Add cost estimation
* [ ] Compare results with reference research
* [ ] Finalize documentation

---

# 📅 6-Week Execution Plan

| Week       | Main Focus                                                                |
| ---------- | ------------------------------------------------------------------------- |
| **Week 1** | Project setup, architecture, team responsibilities, profiling foundation  |
| **Week 2** | Remote GPU environment, vLLM serving, reference model, baseline inference |
| **Week 3** | Stage-level profiling and GPU/memory metric collection                    |
| **Week 4** | Performance analysis and Top-3 bottleneck detection                       |
| **Week 5** | Multi-model experiments and dashboard integration                         |
| **Week 6** | Validation, P95/cost analysis, documentation and final integration        |

The exact timeline may be adjusted based on remote compute availability and serving integration.

---

# 📌 Current Project Status

### Completed

* Project scope and objective defined
* vLLM finalized as serving stack
* Team responsibilities defined
* Initial repository structure created
* Core stage timing implemented
* Structured profiling result implemented
* Stage percentage calculation implemented
* Basic inference profiler implemented
* Automated tests implemented
* Local profiler foundation validated

### Current Local Test Status

```text
6 passed in 0.04s
```

Current tests validate the local profiling components and data structures.

### Example Structured Profiling Output

```json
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
```

> **Important:** The above values are synthetic/local test values. They are not real vLLM profiling measurements.

---

# 🚧 Current Development Focus

The next major step is to connect the existing profiling foundation with the actual LLM serving environment.

Current focus:

```text
Remote GPU
    ↓
vLLM
    ↓
Reference Model
    ↓
Successful Inference
    ↓
Baseline Metrics
    ↓
Real Stage Profiling
    ↓
GPU Profiling
    ↓
Performance Analysis
```

Real LLM profiling, GPU metric collection, bottleneck detection, dashboard integration, and final cost/P95 analysis are still in progress.

---

# 💻 Local Development Environment

The development laptop is primarily used for:

* Python development
* Profiling code development
* Unit testing
* Git/GitHub
* Documentation
* Project coordination

Heavy LLM serving and detailed GPU profiling are intended to run on remote GPU infrastructure because the local GPU has limited VRAM.

---

# 🔬 Expected Final Outcome

The final InferXray system should provide:

### 1. Stage-Level Visibility

Understand how much time is spent in:

```text
Tokenization
Prefill
Decode
```

### 2. GPU-Level Visibility

Understand:

* GPU utilization
* GPU memory behavior
* CUDA activity
* Important kernels/operations

### 3. Performance Analysis

Connect stage-level and GPU-level measurements to understand performance behavior.

### 4. Bottleneck Detection

Automatically identify the most significant bottlenecks and generate a:

```text
Top-3 Bottleneck Report
```

### 5. Cost Awareness

Estimate inference cost based on measured execution and hardware usage.

### 6. Dashboard

Present the profiling and analysis results in an accessible visual interface.

---

# 🎯 Final Goal

InferXray aims to transform LLM performance analysis from:

> **"The model is slow."**

into:

> **"This is where the time is spent, this is how the GPU and memory are behaving, and these are the major measured bottlenecks."**

---

# 📚 Documentation

Project documentation will include:

* Project architecture
* Profiling methodology
* Serving setup
* Experiment configuration
* Benchmark methodology
* Metric definitions
* Bottleneck detection methodology
* Results
* Analysis
* Final observations

---

# 🔐 Repository

The project repository is currently maintained as a **private GitHub repository** during development.

Repository:

**InferXray — Inference Cost & Latency Profiler for LLM Serving Stacks**

---

# 👥 Team

| Name                  | Role                                  |
| --------------------- | ------------------------------------- |
| **Pranali Yelavikar** | Core Profiling & Performance Analysis |
| **Sharvani**          | LLM Serving & Backend Integration     |
| **Chinmay**           | Metrics Pipeline & Dashboard          |

---

## ⭐ InferXray

**Measure. Analyze. Identify. Optimize.**

```
```
