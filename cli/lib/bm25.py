"""BM25 keyword search over the chunks (lesson 3.1, Boot.dev CH3).

Same chunks as dense search and same one-doc-per-result rule, so the two can be compared
on the golden set today and fused with RRF in lesson 3.2.
"""
import math
import re
from collections import Counter, defaultdict

BM25_K1 = 1.5    # term-frequency saturation (Boot.dev CH3 L2)
BM25_B = 0.75    # length normalization strength (Boot.dev CH3 L3)

# A token is a word, optionally with leading dashes, and with dots or dashes only BETWEEN
# word characters. "--pod-network-cidr" stays whole, "spec.template.spec" stays whole,
# and the period at the end of a sentence ("...a Deployment.") is dropped.
TOKEN = re.compile(r"-*\w+(?:[.-]\w+)*")

# Filler words for the stop-word experiment (D18). Deliberately NOT in this list, because
# they change the meaning in K8s questions: not, no, nor, never, without, cannot,
# off ("keep pods off"), up/down ("scale down"), out ("roll out"), only, all.
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "than",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "as", "into", "about",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "doing", "have", "has", "had",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "its",
    "they", "them", "their", "this", "that", "these", "those", "there", "here",
    "what", "which", "who", "whom", "how", "why", "when", "where",
    "can", "could", "should", "would", "will", "shall", "may", "might", "must",
    "just", "also", "very", "too", "some", "any", "each", "other", "such",
}
STOP_MODES = ("keep", "query", "both")   # remove stop words: nowhere / from the query / everywhere


def tokenize(text: str, drop_stop_words: bool = False) -> list[str]:
    """Your design: lowercase, keep dots and dashes inside identifiers and leading dashes
    on flags, NO stemming. Stop words are kept unless `drop_stop_words`. BM25 only (D13)."""
    tokens = TOKEN.findall(text.lower())
    if drop_stop_words:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return tokens


class BM25Search:
    """Port of Boot.dev's InvertedIndex, for chunks instead of movies."""

    def __init__(self, chunks: list[dict], text_of, stop_words: str = "keep"):
        """`text_of(chunk)` gives the text to index: here embed_text, i.e. the
        `title / section` header + the chunk text, the same text dense search reads.
        `stop_words`: "keep" (default), "query" (drop them from the question only),
        or "both" (drop them from the question and the chunks)."""
        self.chunks = chunks
        self.drop_in_query = stop_words in ("query", "both")
        drop_in_index = stop_words == "both"
        # postings: term -> {chunk row: how often the term occurs in that chunk}
        # (Boot.dev kept `index` and `term_frequencies` apart; one dict holds both.)
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.doc_lengths: list[int] = []

        for row, chunk in enumerate(chunks):
            tokens = tokenize(text_of(chunk), drop_in_index)
            self.doc_lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.postings[term][row] = tf

        self.n_docs = len(chunks)
        self.avg_length = sum(self.doc_lengths) / self.n_docs

    def idf(self, term: str) -> float:
        """log((N - df + 0.5) / (df + 0.5) + 1): rare terms count more (Boot.dev CH3 L1)."""
        df = len(self.postings.get(term, {}))
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)

    def _scores(self, query: str, version: str | None = None) -> dict[int, float]:
        """Score only the chunks that contain at least one query term. A chunk with none of
        the terms would score 0 anyway, so the ranking is the same, but we skip ~10k rows."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query, self.drop_in_query)):
            idf = self.idf(term)
            for row, tf in self.postings.get(term, {}).items():
                if version is not None and self.chunks[row]["version"] != version:
                    continue                        # D21: filter BEFORE ranking
                length_norm = 1 - BM25_B + BM25_B * (self.doc_lengths[row] / self.avg_length)
                tf_part = (tf * (BM25_K1 + 1)) / (tf + BM25_K1 * length_norm)
                scores[row] += tf_part * idf
        return scores

    def _ranked(self, query: str, version: str | None = None) -> list[tuple[int, float]]:
        """(row, score) for every matching chunk, best first."""
        return sorted(self._scores(query, version).items(), key=lambda item: item[1], reverse=True)

    def search(self, query: str, k: int = 5, version: str | None = None) -> list[dict]:
        results = []
        for row, score in self._ranked(query, version)[:k]:
            result = dict(self.chunks[row])
            result["score"] = score
            results.append(result)
        return results

    def search_docs(self, query: str, k: int = 5, version: str | None = None) -> list[dict]:
        """Top-k DOCUMENTS: each doc's best chunk, same rule as ChunkSearch.search_docs (D12)."""
        results = []
        seen_sources = set()
        for row, score in self._ranked(query, version):
            source = self.chunks[row]["source"]
            if source in seen_sources:
                continue
            seen_sources.add(source)
            result = dict(self.chunks[row])
            result["score"] = score
            results.append(result)
            if len(results) == k:
                break
        return results
