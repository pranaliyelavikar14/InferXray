# GPU deep dives (needs an NVIDIA GPU machine)

torch.profiler is automatic: `/profile` runs one request and `run_all.sh` saves `results/profile_top_ops.txt` and `results/trace.json`
(open the trace in https://ui.perfetto.dev).

Nsight Systems (timeline of CPU/GPU activity), run from the project folder:
```bash
nsys profile -o results/nsys_trace --trace=cuda,nvtx,osrt python -m uvicorn server.app:app --port 8000
# in another terminal send ONE request, then stop the server with Ctrl+C
python -c "import httpx; print(httpx.post('http://localhost:8000/generate', json={'prompt':'hello','max_new_tokens':16}, timeout=600).json()['stages'])"
```
Open `results/nsys_trace.nsys-rep` in the Nsight Systems app. Profiling may need permissions (on Linux you may need sudo or to lower `perf_event_paranoid`).
Describe in the report what the timeline shows (gaps between kernels = CPU overhead, long kernels = compute).
