import argparse
from collections import Counter

from lib.chunk import CHUNKERS, chunk_all
from lib.config import LATEST_VERSION, MAX_TOKENS
from lib.fetch import fetch_corpus
from lib.ingest import load_docs


def main() -> None:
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


if __name__ == "__main__":
    main()
