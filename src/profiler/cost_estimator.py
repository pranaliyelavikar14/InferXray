
def estimate_cost_per_million_tokens(
    elapsed_seconds: float,
    total_tokens: int,
    gpu_hourly_price: float
) -> float:
    """
    Estimate the GPU cost per one million tokens.

    Args:
        elapsed_seconds: Time taken for the measured workload.
        total_tokens: Total input and output tokens processed.
        gpu_hourly_price: Configured GPU price per hour.

    Returns:
        Estimated cost per one million tokens.
    """

    if elapsed_seconds < 0:
        raise ValueError("Elapsed time cannot be negative.")

    if total_tokens <= 0:
        raise ValueError("Total tokens must be greater than zero.")

    if gpu_hourly_price < 0:
        raise ValueError("GPU hourly price cannot be negative.")

    workload_cost = (
        elapsed_seconds * gpu_hourly_price
    ) / 3600

    cost_per_million_tokens = (
        workload_cost * 1_000_000
    ) / total_tokens

    return cost_per_million_tokens
