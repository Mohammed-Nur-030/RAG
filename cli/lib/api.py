"""HTTP API for the RAG pipeline (lesson 4.3).

    uv run cli/rag_cli.py serve                 # http://127.0.0.1:8000/docs for the interactive docs

POST /query   {"question": "...", "version": "1.32", "k": 7}  -> answer + numbered sources
GET  /healthz                                              -> for Kubernetes probes (Day 4.5)

The models and indexes load ONCE at startup (lifespan), not per request: loading takes seconds,
a query takes milliseconds + the LLM call.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from lib.config import LATEST_VERSION, load_env
from lib.llm import LLMError
from lib.metrics import ANSWERS, REQUEST_SECONDS
from lib.pipeline import answer_question, build_searcher, default_settings
from lib.tracing import setup_tracing

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_env()
    searcher, name = build_searcher(default_settings())
    STATE.update(searcher=searcher, name=name,
                 versions=sorted({c["version"] for c in searcher.dense.chunks}))
    from lib.llm import warm_up
    print(f"llm: {warm_up()}")   # create the client now, not on the first user's request
    yield
    STATE.clear()


app = FastAPI(title="K8s Docs RAG", version="0.1.0", lifespan=lifespan)

# Tracing: install the provider first, then auto-instrument FastAPI (one span per HTTP request,
# the parent of rag.answer). /healthz is excluded: probes hit it every 5 s and would bury real traces.
load_env()
print(f"tracing: {setup_tracing()}")
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor  # noqa: E402
FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,metrics")   # scrapes every 30 s: not traced


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    version: str = LATEST_VERSION
    k: int = Field(default=7, ge=1, le=20)


class Source(BaseModel):
    n: int
    title: str
    section: str
    path: str
    version: str
    cited: bool


class Answer(BaseModel):
    answer: str
    sources: list[Source]
    cited: list[int]
    invalid: list[int]
    refusal: bool
    mixed_refusal: bool
    uncited: bool
    model: str
    tokens: dict[str, int]
    latency_ms: dict[str, int]


@app.get("/healthz")
def healthz() -> dict:
    """Ready once the lifespan finished loading (uvicorn doesn't serve before that)."""
    return {"status": "ok", "retrieval": STATE.get("name"), "versions": STATE.get("versions")}


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus scrapes this: current values of every counter and histogram, as plain text."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/query", response_model=Answer)
def query(q: Query) -> dict:
    # A plain `def`, not `async def`: retrieval and the LLM call block, so FastAPI runs
    # this in its thread pool and the server keeps accepting other requests meanwhile.
    if q.version not in STATE["versions"]:
        raise HTTPException(400, f"unknown version {q.version!r}; indexed: {STATE['versions']}")
    with REQUEST_SECONDS.time():          # observes the duration even if an error is raised
        try:
            return answer_question(STATE["searcher"], q.question, q.version, q.k)
        except LLMError as e:
            ANSWERS.labels("error").inc()
            raise HTTPException(503, f"LLM unavailable: {e}") from e
