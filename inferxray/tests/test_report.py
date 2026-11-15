import json
from analyzer.report import main as report_main
import sys


def test_report_builds(tmp_path, monkeypatch):
    run = tmp_path / "run.jsonl"
    with open(run, "w") as f:
        for i in range(10):
            st = {"preprocess": .001, "tokenize": .01, "queue_wait": .02, "prefill": .1, "decode": .5, "detokenize": .001}
            e2e = sum(st.values()) + .01
            f.write(json.dumps({"ok": True, "t_start": i, "t_end": i + e2e, "e2e_s": e2e, "tokens": 8, "stages": st}) + "\n")
    out = tmp_path / "report.md"
    monkeypatch.setattr(sys, "argv", ["report", str(run), "--out", str(out)])
    report_main()
    text = out.read_text()
    assert "Top 3 bottlenecks" in text and (tmp_path / "stage_share.png").exists()
