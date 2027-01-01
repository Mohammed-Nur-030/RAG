"""Cross-encoder rerank on top of another searcher (lesson 3.3, Boot.dev CH6).

A bi-encoder (dense) embeds question and chunk SEPARATELY and compares vectors: fast, approximate.
A cross-encoder reads question + chunk TOGETHER and outputs one relevance score: precise, slow.
So: take a cheap candidate list from hybrid, then let the cross-encoder re-sort only that list.
"""
from sentence_transformers import CrossEncoder

RERANKERS = {
    "tinybert": "cross-encoder/ms-marco-TinyBERT-L2-v2",   # 2 layers: very fast (Boot.dev's)
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",       # 6 layers: slower, usually better
}
CANDIDATES = 20   # how many docs from the base searcher the cross-encoder re-scores


class RerankSearch:
    def __init__(self, base, model_key: str, text_of, candidates: int = CANDIDATES):
        """`base` = any searcher with search_docs (here: hybrid). `text_of(chunk)` = the text
        the cross-encoder reads next to the question (title / section header + chunk text)."""
        self.base = base
        self.model = CrossEncoder(RERANKERS[model_key])
        self.text_of = text_of
        self.candidates = candidates

    def search_docs(self, query: str, k: int = 5, version: str | None = None) -> list[dict]:
        pool = self.base.search_docs(query, max(k, self.candidates), version)
        if not pool:
            return []
        pairs = [(query, self.text_of(result)) for result in pool]   # one (question, chunk) pair per doc
        scores = self.model.predict(pairs)                          # one relevance score per pair

        reranked = []
        for result, score in zip(pool, scores):
            result = dict(result)
            result["base_score"] = result["score"]   # keep the hybrid score for debugging
            result["score"] = float(score)
            reranked.append(result)
        reranked.sort(key=lambda r: r["score"], reverse=True)
        return reranked[:k]

    def search(self, query: str, k: int = 5, version: str | None = None) -> list[dict]:
        return self.search_docs(query, k, version)
