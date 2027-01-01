"""Ad hoc: why did hybrid rank a question's relevant docs where it did?

    uv run python eval/why_hybrid.py q37
    uv run python eval/why_hybrid.py q37 --k 7

For each relevant doc: its doc rank in dense and in BM25 (over ALL docs, not just the top 50),
whether it made each top-50 candidate list, its RRF votes, and its final hybrid rank.
Then the docs that beat it, with their two ranks, so you can see who outvoted it.
Uses the default settings of rag_cli.py (structured 175/o20, BM25 stop words: query).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cli"))

from lib.bm25 import BM25Search                  # noqa: E402
from lib.chunk import chunk_all                  # noqa: E402
from lib.embed import ChunkSearch, embed_text    # noqa: E402
from lib.evaluate import GOLDEN_PATH, doc_path   # noqa: E402
from lib.hybrid import DEPTH, RRF_K              # noqa: E402
from lib.ingest import load_docs                 # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("qid")
p.add_argument("--k", type=int, default=5)
p.add_argument("--chunk-size", type=int, default=175)
p.add_argument("--overlap", type=int, default=20)
p.add_argument("--stop-words", default="query", choices=["keep", "query", "both"])
args = p.parse_args()

q = next((json.loads(l) for l in GOLDEN_PATH.read_text().splitlines()
          if l.strip() and json.loads(l)["id"] == args.qid), None)
if q is None:
    sys.exit(f"{args.qid} not in golden set")

docs, _, _ = load_docs()
chunks = chunk_all(docs, "structured", chunk_size=args.chunk_size, overlap=args.overlap)
dense = ChunkSearch()
name = f"structured_{args.chunk_size}_o{args.overlap}"
print(f"{name}: {dense.load_or_create_chunk_embeddings(chunks, name)}")
bm25 = BM25Search(chunks, embed_text, args.stop_words)

# Full doc rankings (every doc, best chunk each), so we can see ranks beyond the top 50.
ALL = len(docs)
dense_rank = {doc_path(r["source"]): i for i, r in enumerate(dense.search_docs(q["question"], ALL, q["version"]), 1)}
bm25_rank = {doc_path(r["source"]): i for i, r in enumerate(bm25.search_docs(q["question"], ALL, q["version"]), 1)}


def votes(doc: str) -> tuple[float, float]:
    """RRF votes, exactly as HybridSearch gives them: only ranks within the top DEPTH count."""
    d, b = dense_rank.get(doc), bm25_rank.get(doc)
    return (1 / (RRF_K + d) if d and d <= DEPTH else 0.0,
            1 / (RRF_K + b) if b and b <= DEPTH else 0.0)


fused = sorted(set(dense_rank) | set(bm25_rank), key=lambda d: sum(votes(d)), reverse=True)
final_rank = {doc: i for i, doc in enumerate(fused, 1)}


def fmt(rank):
    if rank is None:
        return "  not found"
    return f"{rank:5}" + (" (top 50)" if rank <= DEPTH else " (OUT)   ")


print(f"\n{q['id']} [{q['type']}] {q['question']}")
print(f"RRF: 1/({RRF_K} + rank), top {DEPTH} docs from each method\n")
print(f"{'relevant doc':58} {'dense':>15} {'bm25':>15}  votes d + b = RRF      final")
for doc in q["relevant"]:
    d, b = votes(doc)
    hit = "HIT" if final_rank.get(doc, 10**9) <= args.k else "miss"
    print(f"{doc[:58]:58} {fmt(dense_rank.get(doc)):>15} {fmt(bm25_rank.get(doc)):>15}"
          f"  {d:.4f} + {b:.4f} = {d + b:.4f}  #{final_rank.get(doc, '-')} {hit}")

best_relevant = min(final_rank.get(doc, 10**9) for doc in q["relevant"])
print(f"\ndocs that beat the best relevant doc (top {min(best_relevant - 1, 10)}):")
for doc in fused[: min(best_relevant - 1, 10)]:
    d, b = votes(doc)
    print(f"  #{final_rank[doc]:<3} {doc[:58]:58} dense {dense_rank.get(doc, '-')!s:>5}  "
          f"bm25 {bm25_rank.get(doc, '-')!s:>5}  RRF {d + b:.4f}")
