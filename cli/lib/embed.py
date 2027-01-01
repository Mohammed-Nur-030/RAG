import hashlib
import json

import numpy as np
from sentence_transformers import SentenceTransformer

from lib.config import CACHE_DIR, MAX_TOKENS

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def embed_text(chunk: dict) -> str:
    """What the model reads. Like Boot.dev's f"{title}: {description}" for movies:
    page title + section path on top of the chunk text (the contextual header from F9)."""
    parts = []
    for key in ("title", "section"):
        val = (chunk.get(key) or "").strip()
        if val and val not in parts:
            parts.append(val)

    header = " / ".join(parts)

    return f"{header}\n{chunk['text']}"


def _fingerprint(texts: list[str]) -> str:
    """Changes whenever the model or any chunk text changes, so a stale cache gets rebuilt."""
    h = hashlib.sha256(MODEL_NAME.encode())
    for t in texts:
        h.update(t.encode())
    return h.hexdigest()


class ChunkSearch:
    """Port of Boot.dev's ChunkedSemanticSearch (CH5). A class, because it holds state:
    the loaded model, the embedding matrix and the chunk list (D14)."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None  # shape (n_chunks, 384); row i belongs to self.chunks[i]
        self.chunks = []

    def load_or_create_chunk_embeddings(self, chunks: list[dict], name: str) -> str:
        """`name` = strategy + settings (e.g. "structured_120_o30"): one cache per setting."""
        emb_path = CACHE_DIR / f"{name}_embeddings.npy"
        meta_path = CACHE_DIR / f"{name}_metadata.json"
        texts = [embed_text(c) for c in chunks]
        fingerprint = _fingerprint(texts)

        if emb_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta["fingerprint"] == fingerprint:
                self.embeddings = np.load(emb_path)
                self.chunks = meta["chunks"]
                return "loaded from cache"

        self.embeddings = self.model.encode(
            texts, batch_size=64, show_progress_bar=True,
            normalize_embeddings=True,  # unit length, so cosine = a plain dot product
        )
        self.chunks = chunks
        CACHE_DIR.mkdir(exist_ok=True)
        np.save(emb_path, self.embeddings)
        meta_path.write_text(json.dumps({
            "model": MODEL_NAME,
            "fingerprint": fingerprint,
            "total_chunks": len(chunks),
            "chunks": chunks,  # same order as the rows of the .npy: that order IS the mapping
        }))
        return "created"

    def count_over_token_limit(self) -> int:
        """How many embed texts are longer than the model can read (truncated silently)."""
        texts = [embed_text(c) for c in self.chunks]
        token_ids = self.model.tokenizer(texts)["input_ids"]  # one list of token ids per text
        over = 0
        for ids in token_ids:
            if len(ids) > MAX_TOKENS:   # longer than the model reads -> the end gets cut off
                over += 1
        return over

    def _scores(self, query: str, version: str | None = None) -> np.ndarray:
        query_vec = self.model.encode(query, normalize_embeddings=True)
        scores = self.embeddings @ query_vec        # one cosine score per chunk
        if version is not None:                     # D21: filter BEFORE ranking
            wrong = np.array([c["version"] != version for c in self.chunks])
            scores[wrong] = -np.inf                 # other versions sort to the very end
        return scores

    def search_docs(self, query: str, k: int = 5, version: str | None = None) -> list[dict]:
        """Top-k DOCUMENTS, not chunks (D12): walk the chunks best-first and keep only the
        first (best) chunk of each doc, until there are k different docs.
        `version` = only that version's chunks (D21); None = all versions."""
        scores = self._scores(query, version)
        results = []
        seen_sources = set()
        for i in np.argsort(-scores):               # every row, best first
            if scores[i] == -np.inf:                # only filtered-out rows are left
                break
            source = self.chunks[i]["source"]
            if source in seen_sources:              # this doc already has a better chunk
                continue
            seen_sources.add(source)
            result = dict(self.chunks[i])
            result["score"] = float(scores[i])
            results.append(result)
            if len(results) == k:
                break
        return results

    def search(self, query: str, k: int = 5, version: str | None = None) -> list[dict]:
        scores = self._scores(query, version)
        top = np.argsort(-scores)[:k]               # row numbers of the k best

        results = []
        for i in top:                               # i is a row number, e.g. 9137
            result = dict(self.chunks[i])           # row i of the matrix belongs to chunks[i]
            result["score"] = float(scores[i])      # copy, so the cached chunk isn't changed
            results.append(result)
        return results
