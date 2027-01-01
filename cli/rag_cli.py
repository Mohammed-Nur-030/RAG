import argparse
from collections import Counter

from lib.chunk import CHUNKERS, chunk_all
from lib.config import LATEST_VERSION, MAX_TOKENS, load_env
from lib.fetch import fetch_corpus
from lib.ingest import load_docs
from lib.pipeline import build_searcher


def main() -> None:
    load_env()   # LLM_PROVIDER, LLM_MODEL, ANTHROPIC_API_KEY from .env (gitignored)
    from lib.tracing import setup_tracing
    setup_tracing()  # off unless OTEL_TRACES_EXPORTER=console or OTEL_EXPORTER_OTLP_ENDPOINT is set
    parser = argparse.ArgumentParser(description="Kubernetes docs RAG CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    fetch_parser = subparsers.add_parser("fetch", help="Download one Kubernetes docs version")
    fetch_parser.add_argument("version", type=str, help="for example 1.32")

    subparsers.add_parser("ingest", help="Load all fetched docs and print stats")

    chunk_parser = subparsers.add_parser("chunk", help="Chunk all docs and print stats")
    chunk_parser.add_argument("--strategy", choices=list(CHUNKERS), default="naive",help="chunking strategy (default: naive)")
    chunk_parser.add_argument("--chunk-size", type=int, default=180, help="words per chunk")
    chunk_parser.add_argument("--overlap", type=int, default=30, help="words shared between chunks")
    chunk_parser.add_argument("--min-words", type=int, default=30,help="structured only: merge sections smaller than this")
    chunk_parser.add_argument("--stats", action="store_true", help="also print a sample chunk")

    embed_parser = subparsers.add_parser("embed", help="Embed all chunks (or load them from cache)")
    add_chunk_args(embed_parser)

    search_parser = subparsers.add_parser("search", help="Search the chunks (dense or BM25)")
    search_parser.add_argument("query", type=str, help="question in plain words")
    add_chunk_args(search_parser)
    add_method_arg(search_parser)
    search_parser.add_argument("--k", type=int, default=5, help="number of results")
    search_parser.add_argument("--version", default=LATEST_VERSION,
                               help=f"only search this version (default {LATEST_VERSION}); 'all' = no filter")

    eval_parser = subparsers.add_parser("eval", help="Score retrieval against the golden set")
    add_chunk_args(eval_parser)
    add_method_arg(eval_parser)
    eval_parser.add_argument("--limit", type=int, default=5, help="k: top-k documents to score")
    eval_parser.add_argument("--no-version-filter", action="store_true",
                             help="search all versions (to measure how many wrong-version results the filter removes)")
    eval_parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev",
                             help="dev while tuning; holdout only once, at the end")

    answer_parser = subparsers.add_parser("answer", help="Answer a question with cited sources (Day 4)")
    answer_parser.add_argument("question", type=str)
    add_chunk_args(answer_parser)
    add_method_arg(answer_parser)
    answer_parser.set_defaults(method="hybrid")            # D22: the frozen Day 3 retrieval
    answer_parser.add_argument("--k", type=int, default=7, help="number of sources (D17: k=7)")
    answer_parser.add_argument("--version", default=LATEST_VERSION, help=f"default {LATEST_VERSION}")
    answer_parser.add_argument("--dry-run", action="store_true",
                               help="print the prompt that would be sent, without calling an LLM")

    faith_parser = subparsers.add_parser("faith", help="Answer golden questions and judge faithfulness (4.2)")
    add_chunk_args(faith_parser)
    add_method_arg(faith_parser)
    faith_parser.set_defaults(method="hybrid")
    faith_parser.add_argument("--limit", type=int, default=10, help="how many golden questions (LLM calls cost time)")
    faith_parser.add_argument("--k", type=int, default=7)
    faith_parser.add_argument("--split", choices=["dev", "holdout", "all"], default="dev")

    serve_parser = subparsers.add_parser("serve", help="Run the HTTP API (4.3)")
    serve_parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    match args.command:
        case "fetch":
            fetch_corpus(args.version)

        case "ingest":
            docs, skipped_empty, missing_title = load_docs()
            print(f"Loaded {len(docs)} | skipped_empty={skipped_empty} | missing_title={missing_title}")
            print("versions:", dict(Counter(d["version"] for d in docs)))
            print(docs[123])

        case "chunk":
            docs, _, _ = load_docs()
            chunks = chunk_all(docs, args.strategy, chunk_size=args.chunk_size, overlap=args.overlap, min_words=args.min_words)
            
            sizes = [len(c["text"].split()) for c in chunks]
            print(f"{args.strategy}: {len(chunks)} chunks from {len(docs)} docs | "
                  f"avg {sum(sizes) / len(sizes):.0f} words | size={args.chunk_size} overlap={args.overlap}")
            # F8 lesson: an average hides the tail, so always show both ends
            print(f"max {max(sizes)} | over {args.chunk_size}: {sum(s > args.chunk_size for s in sizes)} | "
                  f"under 10: {sum(s < 10 for s in sizes)}")
         
            if args.stats:
                sample = chunks[256]
                print({**sample, "text": sample["text"][:200]})

        case "embed":
            searcher, name = build_searcher(args)
            print(f"{name}: embeddings {searcher.embeddings.shape} | "
                  f"over {MAX_TOKENS} tokens (truncated): {searcher.count_over_token_limit()}")
            
        case "search":
            searcher, _ = build_searcher(args)
            version = None if args.version == "all" else args.version
            for rank, r in enumerate(searcher.search(args.query, args.k, version), start=1):
                print(f"{rank}. {r['score']:.3f}  [{r['version']}] {r['id']}")
                print(f"   {r['title']} / {r.get('section', '')}")
                print(f"   {r['text'][:150]!r}")

        case "eval":
            from lib.evaluate import load_golden, print_report, run_eval, save_results

            if args.split != "dev":
                print("WARNING: holdout is the final exam. Score it once, after tuning is done.")
            questions, version = load_golden(args.split)
            searcher, name = build_searcher(args)
            rows = run_eval(searcher, questions, args.limit, not args.no_version_filter)
            if args.no_version_filter:
                name += "_nofilter"
            print_report(rows, name, args.limit, args.split, version)
            settings = {"method": args.method, "stop_words": args.stop_words, "rerank": args.rerank,
                        "version_filter": not args.no_version_filter, "strategy": args.strategy,
                        "chunk_size": args.chunk_size, "overlap": args.overlap}
            print(f"\nsaved {save_results(rows, name, args.limit, args.split, version, settings)}")

        case "answer":
            from lib.generate import build_prompt
            from lib.llm import LLMError
            from lib.pipeline import answer_question

            searcher, name = build_searcher(args)
            if args.dry_run:
                chunks = searcher.search_docs(args.question, args.k, args.version)
                system, user = build_prompt(args.question, chunks, args.version)
                print(f"\n===== SYSTEM =====\n{system}\n\n===== USER =====\n{user}")
                words = len(system.split()) + len(user.split())
                print(f"\n===== {len(chunks)} sources | {words} words (~{int(words * 2.2)} tokens at 2.2 tokens/word, F13) | {name}")
            else:
                try:
                    out = answer_question(searcher, args.question, args.version, args.k)
                except LLMError as e:
                    raise SystemExit(f"LLM error: {e}")
                print(f"\n{out['answer']}\n")
                print("Sources (* = cited in the answer):")
                for src in out["sources"]:
                    mark = "*" if src["cited"] else " "
                    print(f" {mark}[{src['n']}] {src['title']} / {src['section']} (v{src['version']})")
                verdict = ("refusal (no citation needed)" if out["refusal"]
                           else "NO CITATIONS (rule 2 broken)" if out["uncited"]
                           else f"cites {out['cited']}")
                if out["mixed_refusal"]:
                    verdict += " | also tacked on the refusal sentence"
                if out["invalid"]:
                    verdict += f" | INVALID source numbers {out['invalid']}"
                lat = out["latency_ms"]
                print(f"\ncitations: {verdict}")
                print(f"{out['model']} | {out['tokens']['input']} in / {out['tokens']['output']} out tokens | "
                      f"retrieve {lat['retrieve']} ms + generate {lat['generate']} ms")

        case "faith":
            import json
            from lib.evaluate import RESULTS_DIR, load_golden
            from lib.faithfulness import run_faith, summarize
            from lib.llm import settings

            questions, golden = load_golden(args.split)
            questions = questions[: args.limit]
            searcher, name = build_searcher(args)
            answer_model, judge_model = ":".join(settings("LLM")), ":".join(settings("JUDGE"))
            print(f"\nfaith | {name} k={args.k} | answers {answer_model} | judge {judge_model} | "
                  f"{len(questions)} {args.split} questions | golden {golden}")
            rows = run_faith(searcher, questions, args.k)
            summary = summarize(rows)
            print(f"\n  {summary}")
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            tag = f"{answer_model}_judge-{judge_model}".replace(":", "-").replace("/", "-")
            path = RESULTS_DIR / f"faith_{tag}_n{len(rows)}_{args.split}.json"
            path.write_text(json.dumps({"retrieval": name, "k": args.k, "golden_version": golden,
                                        "answer_model": answer_model, "judge_model": judge_model,
                                        "summary": summary, "questions": rows}, indent=2))
            print(f"  saved {path.relative_to(path.parents[2])}  <- read the claims and check 5 verdicts by hand")

        case "serve":
            import uvicorn
            uvicorn.run("lib.api:app", host=args.host, port=args.port)

        case _:
            parser.print_help()


def add_chunk_args(p: argparse.ArgumentParser) -> None:
    """The chunking knobs, shared by embed/search/eval so every run says exactly what it used."""
    p.add_argument("--strategy", choices=list(CHUNKERS), default="structured")
    p.add_argument("--chunk-size", type=int, default=None,
                   help="words per chunk (default: naive 180, structured 175 = D17 baseline)")
    p.add_argument("--overlap", type=int, default=None,
                   help="words repeated between chunks (default: naive 30, structured 20)")


def add_method_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--method", choices=["dense", "bm25", "hybrid"], default="dense",
                   help="dense = MiniLM vectors, bm25 = keyword (3.1), hybrid = both fused with RRF (3.2)")
    p.add_argument("--stop-words", choices=["keep", "query", "both"], default="query",
                   help="bm25/hybrid: remove stop words nowhere / from the query (default, D18) / everywhere")
    p.add_argument("--rerank", choices=["none", "tinybert", "minilm"], default="none",
                   help="re-sort the top 20 with a cross-encoder (lesson 3.3)")


if __name__ == "__main__":
    main()
