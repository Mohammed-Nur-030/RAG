"""Answer generation with citations (lesson 4.1).

Step 4.1a: only build the prompt. Retrieval gives numbered sources, the rules tell the model
to answer from them alone and cite [n]. The LLM call comes in step 4.1b.
"""
import re

from lib.evaluate import doc_path

# The rules the model gets. Each one exists for a reason we can test later:
#  - "only the sources"  -> faithfulness (4.2) checks exactly this
#  - "cite [n]"          -> 4.1c checks every [n] points to a real source
#  - "I don't know"      -> 4.1d checks an off-topic question gets this, not an invented answer
SYSTEM_PROMPT = """You answer questions about Kubernetes using ONLY the numbered sources provided.

Rules:
1. Use only facts stated in the sources. Do not add anything from your own knowledge.
2. After every sentence that states a fact, cite its source number in square brackets, like [2]. Cite several if needed, like [1][3].
3. If the sources do not contain the answer, reply exactly: I don't know based on the provided documentation.
4. The sources are for Kubernetes version {version}. If they describe a feature's state (alpha, beta, stable, default on/off), say it as stated for that version.
5. Be concise. Prefer the commands, fields and YAML shown in the sources over long explanations."""


def format_source(n: int, chunk: dict) -> str:
    """One numbered source: a header line the model can cite, then the raw chunk text.
    Raw text, not the BM25 tokens or the embed header (D13: the LLM reads real sentences)."""
    section = chunk.get("section") or ""
    title = chunk["title"] + (f" / {section}" if section else "")
    header = f"[{n}] {title} | {doc_path(chunk['source'])} (v{chunk['version']})"
    return f"{header}\n{chunk['text'].strip()}"


def build_prompt(question: str, chunks: list[dict], version: str) -> tuple[str, str]:
    """Return (system, user) for the LLM. Sources are numbered 1..k in retrieval order,
    so [1] is the best-ranked doc."""
    system = SYSTEM_PROMPT.format(version=version)
    sources = "\n\n".join(format_source(n, c) for n, c in enumerate(chunks, start=1))
    user = f"Sources:\n\n{sources}\n\nQuestion: {question}"
    return system, user


# ---------- step 4.1c: citation check (no LLM, just parsing) ----------

REFUSAL = "I don't know based on the provided documentation"
CITATION = re.compile(r"\[(\d+)\]")


def check_citations(answer: str, n_sources: int) -> dict:
    """What the answer cites, and whether that's valid.
    - cited:   source numbers that appear as [n] and exist
    - invalid: [n] with no such source (the model made up a source number)
    - refusal: the answer is ONLY the "I don't know" sentence (a refusal shouldn't cite)
    - mixed_refusal: a real answer that ALSO tacks the sentence on (small models do this)
    - uncited: a real answer with no valid citation at all (rule 2 broken)"""
    numbers = {int(n) for n in CITATION.findall(answer)}
    cited = sorted(n for n in numbers if 1 <= n <= n_sources)
    invalid = sorted(n for n in numbers if not 1 <= n <= n_sources)
    text = answer.replace("\u2019", "'")                     # curly don\u2019t too
    has_refusal = REFUSAL.lower() in text.lower()
    rest = re.sub(re.escape(REFUSAL), "", text, flags=re.IGNORECASE)
    refusal = has_refusal and len(re.findall(r"\w+", rest)) <= 3   # nothing else of substance
    return {"cited": cited, "invalid": invalid, "refusal": refusal,
            "mixed_refusal": has_refusal and not refusal,
            "uncited": not refusal and not cited}
