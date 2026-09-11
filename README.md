# 🔍 InferXray

### See What's Really Happening Inside LLM Inference

> **InferXray is an LLM inference profiling and performance analysis platform that helps identify where latency, GPU resources, memory, and inference cost are being spent across an LLM serving stack.**

---

##  What are we building?

When an LLM generates a response, we usually see only the **total response time**.

But behind that response, multiple stages are involved:

```text
                  User Request
                       ↓
                  Tokenization
                       ↓
                  Prefill
                       ↓
                  Decode
                       ↓
                  Generated Response

InferXray aims to look inside this inference pipeline and answer:

Where is the time going? Where are GPU and memory resources being used? And what is causing the performance bottleneck?

We will build a profiling and analysis pipeline that collects performance data, processes it, identifies important bottlenecks, and presents the findings through a dashboard.

🎯 Problem Statement

Teams lack visibility into where GPU time and memory are spent across an LLM serving stack, making performance optimization difficult.

Knowing that an LLM inference request is slow is not enough.

We want visibility into:

Question :**
          What InferXray aims to show?
          Where is latency coming from?	Stage-wise latency?
          How is the GPU being used?	GPU utilization & execution metrics?
          Where is memory being consumed?	GPU memory metrics?
          How efficiently is output being generated?	Token & throughput metrics?
          What are the major performance issues?	Bottleneck analysis?
          What should be investigated first?	Bottleneck ranking?**


💡 Our Approach
                                      LLM Serving Workload
                                               ↓
                                           PROFILING
                                               ↓
                                       METRIC COLLECTION
                                               ↓
                                         DATA PROCESSING
                                               ↓
                                     PERFORMANCE ANALYSIS
                                               ↓
                                     BOTTLENECK DETECTION
                                               ↓
                                          DASHBOARD


In short:

Profile → Collect → Process → Analyze → Identify → Visualize



🔬 LLM Inference Pipeline

              InferXray will focus on understanding the major stages involved in LLM inference:
              
              1. Tokenization
              
                  Converts the input text into tokens before model execution.
              
              2. Prefill
              
                  Processes the input/context before output generation begins.
              
              3. Decode
              
                  Generates output tokens iteratively.
                  
    The exact stage-level measurements will depend on the selected LLM serving stack and profiling setup.


📊 Key Metrics

⚡ Latency
    Total inference latency
    Tokenization latency
    Prefill latency
    Decode latency
    P50 latency
    P95 latency
    P99 latency

🖥️ GPU & Memory
    GPU utilization
    GPU execution time
    GPU memory usage
    Peak GPU memory

🤖 LLM Performance
    Input tokens
    Output tokens
    Total tokens
    Tokens per second

💰 Cost
    Estimated inference cost
    Cost per request
    Relevant derived cost metrics

Final metrics will depend on the selected serving stack and what can be reliably collected from the profiling environment.

🛠️ Technology Stack

Technology	Role
            
            🐍 Python            	Profiling, processing & analysis
            🔥 PyTorch           Profiler	Model/runtime profiling
            🟢 NVIDIA Nsight	    GPU/system-level profiling
            📈 Grafana	          Metrics & performance visualization
            🤖 LLM                Serving Stack	Reference workload

The exact model, serving stack, and supporting components will be finalized during the initial setup phase.


👥 Team & Ownership

The project is divided into three closely connected areas.

👩‍💻 Pranali — Core Profiling & Performance Analysis
Focus
              Profiling
                 ↓
              Metric Collection
                 ↓
              Performance Analysis
                 ↓
              Bottleneck Detection

Main Responsibilities:
              Build and maintain the core profiling workflow
              Work with PyTorch Profiler and NVIDIA Nsight
              Collect latency, GPU, and memory metrics
              Analyze inference performance
              Process profiling data
              Identify and rank major bottlenecks
              Validate profiling results
              Coordinate profiling requirements with the serving and dashboard components

Primary Areas:
src/profiler/
src/collectors/
src/analysis/

👩‍💻 Sharvani — LLM Serving & Backend Integration
Focus
            LLM Model
               ↓
            Serving Environment
               ↓
            Inference Workload
               ↓
            Profiler Integration

Main Responsibilities
              Set up the reference LLM serving environment
              Work on model/workload configuration
              Create repeatable inference requests
              Manage serving configuration
              Integrate the serving environment with the profiling workflow
              Help reproduce different performance scenarios
              Provide the required workload information for profiling and analysis

Primary Area:
serving/

👨‍💻 Chinmay — Metrics Pipeline & Dashboard
Focus
          Processed Metrics
                 ↓
          Visualization
                 ↓
          Grafana Dashboard

Main Responsibilities: 
              Design the Grafana dashboard
              Create performance visualization panels
              Visualize latency metrics
              Visualize GPU utilization
              Visualize GPU memory usage
              Visualize throughput/token performance
              Visualize stage-wise performance
              Present identified bottlenecks clearly
              Add useful performance trends and comparisons

Primary Area:
dashboard/


🤝 Shared Responsibilities

Some parts of the project will be collaborative:

                                Benchmarking
                                Testing
                                Validation
                                Experiment design
                                Result interpretation
                                Documentation
                                Final integration
                                Demo preparation

Primary ownership helps organize development, but the components are connected and will be integrated and reviewed together.


📁 Repository Structure


                                  InferXray/
                                  │
                                  ├── 📄 README.md
                                  ├── 📄 requirements.txt
                                  ├── 📄 .gitignore
                                  │
                                  ├── 📚 docs/
                                  │   ├── PROJECT_OVERVIEW.md
                                  │   ├── ARCHITECTURE.md
                                  │   ├── TEAM_RESPONSIBILITIES.md
                                  │   ├── METRICS.md
                                  │   ├── ROADMAP.md
                                  │   └── TECH_STACK.md
                                  │
                                  ├── ⚙️ src/
                                  │   ├── profiler/
                                  │   ├── collectors/
                                  │   ├── analysis/
                                  │   └── utils/
                                  │
                                  ├── 🤖 serving/
                                  ├── 📊 dashboard/
                                  ├── 🧪 benchmarks/
                                  ├── 🔧 configs/
                                  ├── 📜 scripts/
                                  ├── ✅ tests/
                                  └── 📈 results/


🗂️ Folder Ownership


                          Folder   	        Main Purpose & Primary Contributor

                        src/profiler/	    Core profiling implementation	Pranali
                        src/collectors/  	Performance metric collection	Pranali
                        src/analysis/	    Performance & bottleneck analysis	Pranali
                        serving/	        LLM serving setup & integration	Sharvani
                        dashboard/      	Grafana dashboard & visualization	Chinmay
                        benchmarks/      	Benchmark workloads & experiments	Team
                        configs/	        Configuration files	Team
                        scripts/        	Helper / execution scripts	Team
                        tests/          	Testing	Team
                        results/	        Profiling & benchmark results	Team
                        docs/	            Project documentation	Team



🖥️ Dashboard Vision

The final dashboard should bring the most important performance information together in one place.
  
                            ┌─────────────────────────────────────────────┐
                            │           InferXray Overview                │
                            ├──────────┬──────────┬──────────┬────────────┤
                            │ Latency  │   P95    │ GPU Util │ GPU Memory │
                            ├──────────┴──────────┴──────────┴────────────┤
                            │                                             │
                            │           Stage-wise Latency                │
                            │                                             │
                            ├─────────────────────────────────────────────┤
                            │                                             │
                            │          GPU / Memory Usage                 │
                            │                                             │
                            ├─────────────────────────────────────────────┤
                            │                                             │
                            │        Top Performance Bottlenecks          │
                            │                                             │
                            ├─────────────────────────────────────────────┤
                            │                                             │
                            │          Performance Trends                 │
                            │                                             │
                            └─────────────────────────────────────────────┘



🎯 Expected Final Outcome

InferXray should help us move from:

"The LLM is slow."

to:

"Here is where the latency is coming from, how GPU and memory resources are being used, and which bottlenecks have the highest impact."

The final system should provide:

Visibility → Measurement → Analysis → Bottleneck Identification → Actionable Performance Insights

Actual bottlenecks and numerical results will be determined from our profiling and benchmark experiments.

🗓️ Development Roadmap

Phase	        Focus	                                  Status
Phase 1    	Project understanding & planning    	✅ Completed
Phase 2    	Environment & serving setup	            🔄 Starting
Phase 3    	Profiling & metric collection        	⬜ Upcoming
Phase 4    	Performance analysis	                ⬜ Upcoming
Phase 5    	Bottleneck detection	                ⬜ Upcoming
Phase 6    	Dashboard & visualization	            ⬜ Upcoming
Phase 7    	Benchmarking & validation	            ⬜ Upcoming
Phase 8    	Final refinement & demo	                ⬜ Upcoming


📅 6-Week Execution Plan :

Week 1 — Understand & Setup
Finalize architecture
Finalize serving stack
Finalize model/workload
Confirm GPU environment
Define initial metrics
Set up development environment

Week 2 — Baseline
Complete serving setup
Run baseline inference workload
Establish reproducible benchmark conditions
Capture initial performance measurements

Week 3 — Profiling
Implement profiling workflow
Collect latency metrics
Collect GPU metrics
Collect memory metrics
Organize profiling data

Week 4 — Analysis
Process profiling data
Analyze performance
Develop bottleneck identification logic
Begin dashboard integration

Week 5 — Benchmark & Validate
Run controlled experiments
Compare performance
Validate bottleneck findings
Refine profiling pipeline
Improve dashboard

Week 6 — Finalize
Final testing
Dashboard refinement
Documentation
Final results
Demo preparation
Project review


# 📌 Current Status

### Project Setup

- [.] Project identified
- [.] Project name finalized — **InferXray**
- [.] GitHub repository created
- [.] Repository kept private during development
- [.] Team responsibilities defined
- [.] Initial project structure planned
- [ ] Finalize LLM serving stack
- [ ] Finalize model/workload
- [ ] Confirm GPU environment
- [ ] Finalize profiling methodology
- [ ] Establish baseline benchmark
- [ ] Implement profiling pipeline
- [ ] Implement bottleneck analysis
- [ ] Build dashboard
- [ ] Validate results
- [ ] Final integration
🚦 Start Here

The immediate goal is to get the three project areas moving in parallel while keeping them connected.



📚 Documentation

Detailed project documentation will be maintained inside the docs/ directory.

Document	Purpose:

PROJECT_OVERVIEW.md	      -Complete project overview
ARCHITECTURE.md	          -System architecture & data flow
TEAM_RESPONSIBILITIES.md  -Team ownership & responsibilities
METRICS.md	              -Metrics and measurement definitions
ROADMAP.md	              -Development plan
TECH_STACK.md	            -Technology decisions & setup


🔐 Development Repository

This repository is currently private during development.

Source code, experimental results, and project materials should not be made public without appropriate team/staff approval.

👥 Team

Member	            Responsibility

Pranali 	    Core Profiling & Performance Analysis
Sharvani       LLM Serving & Backend Integration
Chinmay        Metrics Pipeline & Dashboard
