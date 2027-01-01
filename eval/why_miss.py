"""Ad hoc: look inside ONE golden question. What came back, and where did the right doc end up?

    uv run python eval/why_miss.py q33
    uv run python eval/why_miss.py q33 --chunk-size 170 --overlap 30 --k 7

Prints (1) the question and its labels, (2) the top-k docs the searcher returned, with the
chunk that won each doc, and (3) for every relevant doc: its doc rank, its best chunk and
that chunk's score. Uses the same cache as `rag_cli.py eval`, so it's fast after an eval run.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cli"))   # so `lib.*` imports work like in rag_cli.py

import numpy as np                      # noqa: E402

from lib.chunk import chunk_all         # noqa: E402
from lib.embed import ChunkSearch       # noqa: E402
from lib.evaluate import GOLDEN_PATH, doc_path  # noqa: E402
from lib.ingest import load_docs        # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("qid", help="golden question id, e.g. q33")
p.add_argument("--strategy", default="structured", choices=["naive", "structured"])
p.add_argument("--chunk-size", type=int, default=180)
p.add_argument("--overlap", type=int, default=None)
p.add_argument("--k", type=int, default=5)
args = p.parse_args()
if args.overlap is None:
    args.overlap = 30 if args.strategy == "naive" else 0

q = None
for line in GOLDEN_PATH.read_text().splitlines():
    if line.strip() and json.loads(line)["id"] == args.qid:
        q = json.loads(line)
if q is None:
    sys.exit(f"{args.qid} not in {GOLDEN_PATH}")

name = f"{args.strategy}_{args.chunk_size}_o{args.overlap}"
docs, _, _ = load_docs()
chunks = chunk_all(docs, args.strategy, chunk_size=args.chunk_size, overlap=args.overlap)
searcher = ChunkSearch()
print(f"{name}: {searcher.load_or_create_chunk_embeddings(chunks, name)}")


def short(text: str, n: int = 220) -> str:
    return " ".join(text.split())[:n]


print(f"\n{q['id']} [{q['type']}] {q['question']}")
print(f"  relevant: {', '.join(q['relevant'])}")
if q.get("answer"):
    print(f"  answer:   {q['answer']}")

# ---- (2) what the searcher returned ----
print(f"\n--- top {args.k} docs (each doc's best chunk) ---")
relevant = set(q["relevant"])
for rank, r in enumerate(searcher.search_docs(q["question"], args.k, q["version"]), start=1):
    mark = "HIT " if doc_path(r["source"]) in relevant else "    "
    print(f"{mark}{rank}. {r['score']:.3f}  {doc_path(r['source'])}")
    print(f"       section: {r.get('section', '')}")
    print(f"       {short(r['text'])}")

# ---- (3) where each relevant doc actually is ----
scores = searcher._scores(q["question"], q["version"])   # same version filter as eval (D21)
order = np.argsort(-scores)                  # every chunk, best first
print("\n--- where the relevant docs are ---")
for want in q["relevant"]:
    doc_rank, seen = 0, set()
    for chunk_rank, i in enumerate(order, start=1):
        if searcher.chunks[i]["version"] != q["version"]:
            continue
        src = doc_path(searcher.chunks[i]["source"])
        if src not in seen:
            seen.add(src)
            doc_rank += 1
        if src == want:
            c = searcher.chunks[i]
            print(f"{want}")
            print(f"   doc rank {doc_rank} | best chunk rank {chunk_rank} | score {scores[i]:.3f}"
                  f" | {c['id'].rsplit('/', 1)[-1]}")
            print(f"   section: {c.get('section', '')}")
            print(f"   {short(c['text'], 400)}")
            break
    else:
        print(f"{want}\n   NOT IN THE INDEX (path typo, or the doc was skipped at ingest)")
