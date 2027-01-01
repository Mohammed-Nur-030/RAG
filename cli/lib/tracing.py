"""OpenTelemetry tracing setup (Day 5, step T1).

Which exporter is used is decided by environment variables (same names the OTel SDK uses):
    OTEL_TRACES_EXPORTER=console              print finished spans to stdout (local debugging)
    OTEL_EXPORTER_OTLP_ENDPOINT=http://...    send spans over OTLP/HTTP to a collector or Jaeger
    (neither set)                             tracing off: the API's no-op tracer, ~zero overhead
    OTEL_SERVICE_NAME                         how this service is named in the trace UI (default k8s-rag)
"""
import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter


def setup_tracing(default_service: str = "k8s-rag") -> str:
    """Install a tracer provider if an exporter is configured. Returns what was set up."""
    wanted = os.environ.get("OTEL_TRACES_EXPORTER", "").strip().lower()
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if wanted == "console":
        exporter = ConsoleSpanExporter()
    elif endpoint and wanted != "none":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        exporter = OTLPSpanExporter()          # reads OTEL_EXPORTER_OTLP_ENDPOINT, adds /v1/traces
    else:
        return "off"

    service = os.environ.get("OTEL_SERVICE_NAME", "").strip() or default_service
    provider = TracerProvider(resource=Resource.create({"service.name": service}))
    # Batch: spans are queued and sent in the background, so a slow backend never slows a request.
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return "console" if wanted == "console" else f"otlp -> {endpoint}"
