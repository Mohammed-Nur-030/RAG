"""Faithfulness with an LLM judge (lesson 4.2).

Faithfulness = is every claim in the answer supported by the sources we gave the model?
It is NOT correctness: an answer can faithfully repeat a wrong or irrelevant source.

The judge splits the answer into claims and marks each one supported or not, with the
source number it found it in. Score = supported claims / all claims.
A judge can be wrong too, so check some verdicts by hand before trusting the number.
"""
import json

from lib.llm import LLMError, complete

JUDGE_SYSTEM = """You check whether an answer is supported by numbered sources.

Split the ANSWER into its individual factual claims (commands, flags, field names, defaults,
behaviours, versions count as claims; greetings and filler do not).
Every claim must come from the ANSWER itself: quote or closely paraphrase it. Never add claims
the answer does not make. List each claim once, at most 12 claims, most important first.
For each claim, decide if the SOURCES state it, or state something that directly implies it.
- supported: true only if a source backs it. Give that source's number.
- supported: false if no source says it (even if it is true in general). Use source 0.
Judge only against the sources, never against your own knowledge."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "maxItems": 12,   # enforced while generating: stops the judge from looping (D23)
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "boolean"},
                    "source": {"type": "integer"},
                },
                "required": ["claim", "supported", "source"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


def judge(answer: str, sources_prompt: str) -> dict:
    """`sources_prompt` = the same numbered sources the answer model saw (the user message).
    Returns {"score": float | None, "claims": [...], "judge": "provider:model", "ms": ...}.
    score is None when there is nothing to score (no claims) or the judge's JSON is unusable."""
    user = f"{sources_prompt}\n\nANSWER TO CHECK:\n{answer}"
    result = complete(JUDGE_SYSTEM, user, schema=JUDGE_SCHEMA, role="JUDGE")
    try:
        claims = json.loads(result.text)["claims"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise LLMError(f"judge returned unusable JSON: {result.text[:200]!r}") from e
    score = sum(bool(c["supported"]) for c in claims) / len(claims) if claims else None
    return {"score": score, "claims": claims, "judge": f"{result.provider}:{result.model}",
            "ms": result.ms, "tokens": result.input_tokens + result.output_tokens}


def run_faith(searcher, questions: list[dict], k: int) -> list[dict]:
    """Answer each question (same pipeline as `answer`), check citations, judge faithfulness."""
    from lib.generate import build_prompt, check_citations

    rows = []
    for q in questions:
        chunks = searcher.search_docs(q["question"], k, q["version"])
        system, user = build_prompt(q["question"], chunks, q["version"])
        answer = complete(system, user)
        check = check_citations(answer.text, len(chunks))
        row = {"id": q["id"], "type": q["type"], "version": q["version"], "question": q["question"],
               "answer": answer.text, "answer_model": f"{answer.provider}:{answer.model}",
               "answer_ms": answer.ms, "tokens": answer.input_tokens + answer.output_tokens, **check,
               "sources": [c["id"] for c in chunks]}
        if check["refusal"]:
            row.update(score=None, claims=[], judge=None)   # nothing to check in "I don't know"
        else:
            try:
                row.update(judge(answer.text, user))
            except LLMError as e:
                row.update(score=None, claims=[], judge=f"error: {e}")
        rows.append(row)
        mark = "refused" if check["refusal"] else (f"{row['score']:.2f}" if row["score"] is not None else "n/a")
        print(f"  {q['id']} faithfulness {mark:>7} | cites {check['cited'] or '-'} | {answer.ms / 1000:.1f}s")
    return rows


def summarize(rows: list[dict]) -> dict:
    answered = [r for r in rows if not r["refusal"]]
    scored = [r["score"] for r in answered if r["score"] is not None]
    times = sorted(r["answer_ms"] for r in rows)
    return {
        "n": len(rows),
        "faithfulness": round(sum(scored) / len(scored), 3) if scored else None,
        "citation_rate": round(sum(not r["uncited"] for r in answered) / len(answered), 3) if answered else None,
        "invalid_citation_answers": sum(bool(r["invalid"]) for r in rows),
        "mixed_refusal_answers": sum(r["mixed_refusal"] for r in rows),
        "refusal_rate": round(sum(r["refusal"] for r in rows) / len(rows), 3) if rows else None,
        "answer_p50_ms": times[len(times) // 2] if times else None,
        "avg_tokens": round(sum(r["tokens"] for r in rows) / len(rows)) if rows else None,
    }
