
from src.profiler.profiling_result import ProfilingResult


STAGE_SUGGESTIONS = {
    "tokenization": (
        "Profile tokenizer performance and input preprocessing."
    ),
    "queue": (
        "Inspect queue wait time, request concurrency and batching."
    ),
    "prefill": (
        "Analyse prompt length, batch size and prefill performance."
    ),
    "decode": (
        "Inspect inter-token latency, output length and GPU activity."
    ),
    "detokenization": (
        "Profile output processing and detokenization overhead."
    ),
    "network": (
        "Measure request transfer time and network overhead."
    ),
}


def detect_bottlenecks(
    result: ProfilingResult,
    top_n: int = 3
) -> list[dict]:
    """
    Identify the stages contributing the most to total latency.

    Returns the top N stages ranked by measured duration.
    """

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    if not result.stages:
        return []

    percentages = result.get_stage_percentages()

    ranked_stages = sorted(
        result.stages,
        key=lambda stage: stage.duration_ms,
        reverse=True
    )

    findings = []

    for stage in ranked_stages[:top_n]:
        percentage = percentages.get(stage.stage, 0.0)

        findings.append({
            "stage": stage.stage,
            "duration_ms": round(stage.duration_ms, 3),
            "percentage": round(percentage, 2),
            "evidence": (
                f"{stage.stage} took {stage.duration_ms:.3f} ms "
                f"({percentage:.2f}% of measured stage time)."
            ),
            "suggestion": STAGE_SUGGESTIONS.get(
                stage.stage.lower(),
                "Investigate this stage using detailed profiling traces."
            )
        })

    return findings
