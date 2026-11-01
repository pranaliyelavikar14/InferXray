
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    start_http_server,
)


# ==================================================
# INFERXRAY PROMETHEUS METRICS
# ==================================================

# Total inference requests
REQUESTS = Counter(
    "inferxray_requests_total",
    "Total number of inference requests."
)

# End-to-end request latency
REQUEST_LATENCY = Histogram(
    "inferxray_request_latency_seconds",
    "Inference request latency in seconds."
)

# Individual stage latency
STAGE_LATENCY = Histogram(
    "inferxray_stage_latency_seconds",
    "Latency of individual inference stages in seconds.",
    ["stage"]
)

# Token counters
INPUT_TOKENS = Counter(
    "inferxray_input_tokens_total",
    "Total number of input tokens processed."
)

OUTPUT_TOKENS = Counter(
    "inferxray_output_tokens_total",
    "Total number of output tokens generated."
)

# GPU metrics (collector integration pending)
GPU_UTILIZATION = Gauge(
    "inferxray_gpu_utilization_percent",
    "GPU utilization percentage."
)

GPU_MEMORY = Gauge(
    "inferxray_gpu_memory_used_mb",
    "GPU memory used in MB."
)

GPU_POWER = Gauge(
    "inferxray_gpu_power_watts",
    "GPU power consumption in watts."
)


# ==================================================
# RECORD REQUEST METRICS
# ==================================================

def record_request(
    duration_seconds: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> None:

    if duration_seconds < 0:
        raise ValueError("Request duration cannot be negative.")

    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")

    REQUESTS.inc()
    REQUEST_LATENCY.observe(duration_seconds)

    INPUT_TOKENS.inc(input_tokens)
    OUTPUT_TOKENS.inc(output_tokens)


# ==================================================
# RECORD STAGE METRICS
# ==================================================

def record_stage(stage: str, duration_ms: float) -> None:

    if not stage or not stage.strip():
        raise ValueError("Stage name cannot be empty.")

    if duration_ms < 0:
        raise ValueError("Stage duration cannot be negative.")

    STAGE_LATENCY.labels(
        stage=stage.strip().lower()
    ).observe(duration_ms / 1000)


# ==================================================
# UPDATE GPU METRICS
# ==================================================

def update_gpu_metrics(
    utilization_percent: float,
    memory_used_mb: float,
    power_watts: float | None = None,
) -> None:

    if not 0 <= utilization_percent <= 100:
        raise ValueError("GPU utilization must be between 0 and 100.")

    if memory_used_mb < 0:
        raise ValueError("GPU memory cannot be negative.")

    if power_watts is not None and power_watts < 0:
        raise ValueError("GPU power cannot be negative.")

    GPU_UTILIZATION.set(utilization_percent)
    GPU_MEMORY.set(memory_used_mb)

    if power_watts is not None:
        GPU_POWER.set(power_watts)


# ==================================================
# START PROMETHEUS METRICS SERVER
# ==================================================

def start_metrics_server(port: int = 8000):

    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")

    return start_http_server(
        port,
        addr="127.0.0.1"
    )
