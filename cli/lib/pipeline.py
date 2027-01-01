"""The shared pipeline: build a searcher, answer one question (Day 4.3).

Used by both the CLI (rag_cli.py) and the API (api.py), so they can never drift apart.
"""
import time
from types import SimpleNamespace

from opentelemetry import trace

from lib.chunk import chunk_all
from lib.config import LATEST_VERSION
from lib.ingest import load_docs

# Until setup_tracing() installs a provider, this is OTel's no-op tracer: spans cost ~nothing.
tracer = trace.get_tracer("k8s-rag.pipeline")


def default_settings(**overrides) -> SimpleNamespace:
    """The frozen Day 3 retrieval (D22): hybrid, structured 175/o20, stop words from the query."""
    settings = dict(strategy="structured", chunk_size=None, overlap=None, method="hybrid",
                    stop_words="query", rerank="none")
    settings.update(overrides)
    return SimpleNamespace(**settings)


def build_searcher(args):
    """Chunk with the given settings, then build the searcher for `args.method`.
    Returns the searcher and the run name, e.g. "structured_175_o20" (dense) or
    "bm25_structured_175_o20", used in the results filenames so runs never overwrite.
    Imported here, not at the top, so `fetch`/`ingest`/`chunk` don't load torch."""
    from lib.embed import ChunkSearch, embed_text

    if args.chunk_size is None:                   # D17 baseline for structured
        args.chunk_size = 180 if args.strategy == "naive" else 175
    if args.overlap is None:
        args.overlap = 30 if args.strategy == "naive" else 20
    name = f"{args.strategy}_{args.chunk_size}_o{args.overlap}"

    docs, _, _ = load_docs()
    chunks = chunk_all(docs, args.strategy, chunk_size=args.chunk_size, overlap=args.overlap)

    method = getattr(args, "method", "dense")
    bm25 = None
    if method in ("bm25", "hybrid"):
        from lib.bm25 import BM25Search
        # Same text dense reads: title / section header + chunk text (your design).
        # No cache: building the index takes about a second, so a cache isn't worth it.
        bm25 = BM25Search(chunks, embed_text, args.stop_words)
        print(f"bm25 (stop words: {args.stop_words}): index built, {len(bm25.postings)} distinct terms")
        if method == "bm25":
            prefix = "bm25" if args.stop_words == "keep" else f"bm25-stop-{args.stop_words}"
            return with_rerank(args, bm25, f"{prefix}_{name}")

    dense = ChunkSearch()
    print(f"{name}: {dense.load_or_create_chunk_embeddings(chunks, name)}")
    searcher, run_name = dense, name
    if method == "hybrid":
        from lib.hybrid import HybridSearch
        searcher, run_name = HybridSearch(dense, bm25), f"hybrid-stop-{args.stop_words}_{name}"
    return with_rerank(args, searcher, run_name)


def with_rerank(args, searcher, run_name):
    """Wrap any searcher in the cross-encoder when --rerank is set (lesson 3.3)."""
    if getattr(args, "rerank", "none") == "none":
        return searcher, run_name
    from lib.embed import embed_text
    from lib.rerank import RerankSearch
    print(f"rerank: {args.rerank} on the top 20")
    return RerankSearch(searcher, args.rerank, embed_text), f"{run_name}+rerank-{args.rerank}"


def answer_question(searcher, question: str, version: str = LATEST_VERSION, k: int = 7) -> dict:
    """Retrieve -> prompt -> LLM -> citation check. Raises LLMError if the LLM fails.
    Timings are split per stage: Day 5 traces/metrics will want exactly these."""
    from lib.evaluate import doc_path
    from lib.generate import build_prompt, check_citations
    from lib.llm import complete
    from lib.metrics import ANSWERS, STAGE_SECONDS, TOKENS

    start = time.perf_counter()
    # One parent span per question. Under FastAPI it becomes a child of the HTTP request span.
    # The question text is NOT recorded (it could contain user data); only its length.
    with tracer.start_as_current_span("rag.answer") as span:
        span.set_attribute("rag.version", version)
        span.set_attribute("rag.k", k)
        span.set_attribute("rag.question_chars", len(question))

        with tracer.start_as_current_span("retrieve") as s:
            chunks = searcher.search_docs(question, k, version)
            s.set_attribute("rag.sources", len(chunks))
        retrieve_ms = (time.perf_counter() - start) * 1000
        STAGE_SECONDS.labels("retrieve").observe(retrieve_ms / 1000)

        system, user = build_prompt(question, chunks, version)
        with tracer.start_as_current_span("generate") as s:   # an LLMError is recorded on this span
            result = complete(system, user)
            s.set_attribute("llm.provider", result.provider)
            s.set_attribute("llm.model", result.model)
            s.set_attribute("llm.tokens.input", result.input_tokens)
            s.set_attribute("llm.tokens.output", result.output_tokens)
        STAGE_SECONDS.labels("generate").observe(result.ms / 1000)
        TOKENS.labels("input", result.model).inc(result.input_tokens)
        TOKENS.labels("output", result.model).inc(result.output_tokens)

        check = check_citations(result.text, len(chunks))
        span.set_attribute("rag.refusal", check["refusal"])
        span.set_attribute("rag.uncited", check["uncited"])
        span.set_attribute("rag.cited_count", len(check["cited"]))
        outcome = "refusal" if check["refusal"] else "uncited" if check["uncited"] else "answered"
        ANSWERS.labels(outcome).inc()
    return {
        "answer": result.text,
        "sources": [
            {"n": n, "title": c["title"], "section": c.get("section", ""), "path": doc_path(c["source"]),
             "version": c["version"], "cited": n in check["cited"]}
            for n, c in enumerate(chunks, start=1)
        ],
        **check,
        "model": f"{result.provider}:{result.model}",
        "tokens": {"input": result.input_tokens, "output": result.output_tokens},
        "latency_ms": {"retrieve": round(retrieve_ms), "generate": round(result.ms),
                       "total": round((time.perf_counter() - start) * 1000)},
    }
