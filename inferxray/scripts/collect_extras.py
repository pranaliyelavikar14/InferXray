import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.parse import urlparse

import httpx


def file_digest(path):
    digest = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000")
p.add_argument("--run", default="results/run.jsonl")
p.add_argument("--out-dir", default=None)
a = p.parse_args()

run_path = Path(a.run)

if not run_path.is_file() or run_path.stat().st_size == 0:
    raise SystemExit("A non-empty load-test result file is required.")

run_digest = file_digest(run_path)

output_dir = Path(a.out_dir) if a.out_dir else run_path.parent
output_dir.mkdir(parents=True, exist_ok=True)

memory_path = output_dir / "memory.json"
profile_path = output_dir / "profile_top_ops.txt"
trace_path = output_dir / "trace.json"
manifest_path = output_dir / "extras.json"

output_paths = [
    memory_path,
    profile_path,
    trace_path,
    manifest_path
]

if run_path.resolve() in {path.resolve() for path in output_paths}:
    raise SystemExit("Load-test input must not overlap with artifact paths.")

for path in output_paths:
    path.unlink(missing_ok=True)

artifacts = {}

try:
    response = httpx.get(
        a.url + "/memory",
        timeout=60
    )

    response.raise_for_status()
    mem = response.json()

    if not isinstance(mem, dict):
        raise ValueError("Invalid memory response.")

    memory_path.write_text(
        json.dumps(mem, indent=2),
        encoding="utf-8"
    )

    artifacts["memory.json"] = file_digest(memory_path)

    print("saved", memory_path)

except Exception as e:
    print("memory breakdown failed:", e)

try:
    response = httpx.post(
        a.url + "/profile",
        json={
            "prompt": "The quick brown fox jumps over the lazy dog. " * 8,
            "max_new_tokens": 8
        },
        timeout=900
    )

    response.raise_for_status()
    r = response.json()

    if r.get("profiling_available") and r.get("chrome_trace"):
        profile_text = r.get("top_ops", "")

        if isinstance(profile_text, str) and profile_text.strip():
            profile_path.write_text(
                profile_text,
                encoding="utf-8"
            )

            artifacts["profile_top_ops.txt"] = file_digest(profile_path)

            print("saved", profile_path)

            if urlparse(a.url).hostname in {
                "localhost", "127.0.0.1", "::1"
            }:
                source_trace = Path(r["chrome_trace"])

                if source_trace.is_file() and source_trace.stat().st_size > 0:
                    if source_trace.resolve() != trace_path.resolve():
                        shutil.copyfile(source_trace, trace_path)

                    artifacts["trace.json"] = file_digest(trace_path)

                    print("saved", trace_path)

        if "trace.json" not in artifacts:
            print("No verified local trace file available.")

    else:
        print(
            "Profiling unavailable:",
            r.get("top_ops") or "No trace generated."
        )

except Exception as e:
    print("profile failed:", e)

if file_digest(run_path) != run_digest:
    raise SystemExit("Load-test results changed during artifact collection.")

manifest = {
    "run_sha256": run_digest,
    "artifacts": artifacts
}

manifest_path.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)

print("saved", manifest_path)