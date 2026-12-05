"""Fast end-to-end test of the whole pipeline with the SIMULATED backend (no model download, ~2 minutes).
Proves the code works on this machine. NOT real results. Run: python -m scripts.smoke_test"""
import os, subprocess, sys

env = {**os.environ, "BACKEND": "mock"}
py = sys.executable
steps = [
    ([py, "-m", "pytest", "-q"], {}),
    ([py, "-m", "scripts.run_all", "--rps", "5", "--duration", "8", "--max-new", "16", "--port", "8011"], {}),
    ([py, "-m", "experiments.run_experiments", "validate"],
     {"RPS": "12", "DUR": "10", "MAXNEW": "16", "INJECT_MS": "150"}),
]
for cmd, extra in steps:
    print("\n>>>", " ".join(cmd))
    if subprocess.run(cmd, env={**env, **extra}).returncode != 0:
        print("SMOKE TEST FAILED at:", " ".join(cmd))
        sys.exit(1)
print("\nSMOKE TEST PASSED (simulated backend). Now clean the fake outputs:  python -m scripts.clean_results")
