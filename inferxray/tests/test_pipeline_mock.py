import os, tempfile
_tmp = tempfile.mkdtemp()
os.environ.update({"BACKEND": "mock", "RESULTS_DIR": _tmp, "SPAN_LOG": os.path.join(_tmp, "spans.jsonl"),
                   "MOCK_DECODE_PER_TOKEN_S": "0.001"})
from fastapi.testclient import TestClient
from server.app import app


def test_generate_stages_metrics_memory_and_log():
    with TestClient(app) as c:
        assert c.get("/health").json()["backend"] == "mock"
        r = c.post("/generate", json={"prompt": "hello world", "max_new_tokens": 5})
        assert r.status_code == 200
        d = r.json()
        assert set(d["stages"]) == {"preprocess", "tokenize", "queue_wait", "prefill", "decode", "detokenize"}
        assert d["tokens"] == 5 and d["ttft_s"] > 0
        assert "llm_stage_seconds" in c.get("/metrics/").text
        assert c.get("/memory").json()["backend"] == "mock"
        assert c.post("/profile", json={"prompt": "x"}).status_code == 200
        assert c.post("/generate", json={"prompt": "x", "max_new_tokens": 0}).status_code == 400
    assert os.path.getsize(os.environ["SPAN_LOG"]) > 0
