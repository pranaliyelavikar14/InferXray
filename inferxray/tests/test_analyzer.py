from analyzer.analyze import analyze, diff_stages

STAGE_KEYS = ["preprocess", "tokenize", "queue_wait", "prefill", "decode", "detokenize"]


def rec(i, tokens=32, **stages):
    base = {s: 0.01 for s in STAGE_KEYS}
    base.update(stages)
    e2e = sum(base.values()) + 0.01
    return {"t_start": i, "t_end": i + e2e, "e2e_s": e2e, "tokens": tokens, "stages": base}


def test_finds_injected_tokenizer():
    assert analyze([rec(i, tokenize=0.2) for i in range(20)])["top3"][0] == "tokenize"


def test_finds_queue():
    assert analyze([rec(i, queue_wait=1.0) for i in range(20)])["top3"][0] == "queue_wait"


def test_cost_positive_and_shares_sum_to_one():
    res = analyze([rec(i) for i in range(10)])
    assert res["cost_per_1M_tokens_usd"] > 0
    assert abs(sum(r["share_of_e2e"] for r in res["stages_ranked"]) - 1) < 1e-6


def test_ttft_and_per_token():
    res = analyze([rec(i, decode=0.31) for i in range(10)])
    assert abs(res["ttft_p50_s"] - 0.04) < 1e-6
    assert abs(res["per_token_p50_s"] - 0.01) < 1e-6


def test_diff_localises_even_when_decode_dominates():
    base = analyze([rec(i, decode=5.0) for i in range(10)])
    test = analyze([rec(i, decode=5.0, tokenize=0.15) for i in range(10)])
    assert test["top3"][0] == "decode"            # share alone would miss it
    assert diff_stages(base, test)[0]["stage"] == "tokenize"  # delta finds it


def test_external_server_without_stages():
    recs = [{"t_start": i, "t_end": i + 1, "e2e_s": 1.0, "tokens": 10, "stages": {}} for i in range(5)]
    res = analyze(recs)
    assert not res["has_stages"] and res["top3"] == []
