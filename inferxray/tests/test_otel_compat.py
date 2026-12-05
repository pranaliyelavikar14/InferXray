"""Regression test: the server must work even when an OpenTelemetry logger provider is configured
(newer FastAPI + opentelemetry-api combinations used to crash every request with a get_logger TypeError)."""
import os, subprocess, sys, tempfile
import pytest

pytest.importorskip("opentelemetry.sdk._logs")

SCRIPT = """
from opentelemetry import _logs
from opentelemetry.sdk._logs import LoggerProvider
_logs.set_logger_provider(LoggerProvider())
from fastapi.testclient import TestClient
from server.app import app
with TestClient(app) as c:
    assert c.get("/health").status_code == 200
    r = c.post("/generate", json={"prompt": "hello", "max_new_tokens": 3})
    assert r.status_code == 200, r.text
print("OTEL_COMPAT_OK")
"""


def test_server_works_with_configured_opentelemetry_provider():
    tmp = tempfile.mkdtemp()
    env = {**os.environ, "BACKEND": "mock", "RESULTS_DIR": tmp, "SPAN_LOG": os.path.join(tmp, "s.jsonl")}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", SCRIPT], env=env, capture_output=True, text=True)
    assert "OTEL_COMPAT_OK" in r.stdout, r.stdout + r.stderr
