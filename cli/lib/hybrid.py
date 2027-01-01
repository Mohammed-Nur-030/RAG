"""Hybrid search: fuse dense and BM25 with Reciprocal Rank Fusion (lesson 3.2, Boot.dev CH6).

RRF uses RANKS, not scores: a cosine of 0.37 and a BM25 score of 22.6 can't be compared,
but "rank 2 in BM25" and "rank 9 in dense" can. A doc high in BOTH lists wins.
"""
from collections import defaultdict

RRF_K = 60       # the standard constant; not tuned (46 questions would just fit noise)
DEPTH = 50       # how many docs each method contributes before fusing


class HybridSearch:
    def __init__(self, dense, bm25, depth: int = DEPTH):
        self.dense = dense
        self.bm25 = bm25
        self.depth = depth

    def search_docs(self, query: str, k: int = 5, version: str | None = None) -> list[dict]:
        """Fuse DOCUMENTS, not chunks: each method first picks its best chunk per doc, so a
        doc gets both votes even when dense and BM25 liked different chunks of it."""
        rrf = defaultdict(float)    # source -> fused score
        best = {}                   # source -> (best rank seen, that method's result)

        for searcher in (self.dense, self.bm25):
            for rank, result in enumerate(searcher.search_docs(query, self.depth, version), start=1):
                source = result["source"]
                rrf[source] += 1 / (RRF_K + rank)
                if source not in best or rank < best[source][0]:
                    best[source] = (rank, result)   # keep the chunk from the method that liked it most

        results = []
        for source in sorted(rrf, key=rrf.get, reverse=True)[:k]:
            result = dict(best[source][1])
            result["score"] = rrf[source]
            results.append(result)
        return results

    def search(self, query: str, k: int = 5, version: str | None = None) -> list[dict]:
        """For the `search` command: hybrid only works at the doc level."""
        return self.search_docs(query, k, version)
