"""Prometheus metrics for the RAG API (Day 5, step M1). Exposed at GET /metrics.

Labels stay LOW-cardinality (a handful of fixed values). Never put the question text,
a user ID or a trace ID in a label: every distinct value becomes a new time series.
"""
from prometheus_client import Counter, Histogram

# Seconds. Retrieval is ~10-70 ms warm, the LLM ~1-3 s, so the buckets cover both ends.
BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 20)

REQUEST_SECONDS = Histogram(
    "rag_request_duration_seconds", "End-to-end time of POST /query", buckets=BUCKETS)
STAGE_SECONDS = Histogram(
    "rag_stage_duration_seconds", "Time per pipeline stage", ["stage"], buckets=BUCKETS)
ANSWERS = Counter(
    "rag_answers_total", "Answers by outcome", ["outcome"])
TOKENS = Counter(
    "rag_llm_tokens_total", "LLM tokens used (cost)", ["direction", "model"])

# Create the fixed series at 0, so graphs and rate() work before the first event happens.
for stage in ("retrieve", "generate"):
    STAGE_SECONDS.labels(stage)
for outcome in ("answered", "refusal", "uncited", "error"):
    ANSWERS.labels(outcome)
