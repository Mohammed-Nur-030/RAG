"""Retrieval eval over the golden set (Boot.dev CH9, metrics per D12).

Everything is scored per DOCUMENT: the searcher returns the top-k docs (each doc's best
chunk), and a doc counts as a hit if its path is in the question's `relevant` list.
"""
import hashlib
import json
import statistics
import time
from datetime import datetime, timezone

from lib.config import ROOT

GOLDEN_PATH = ROOT / "eval" / "golden.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
METRICS = ("hit", "precision", "recall", "mrr", "wrong_version")


def load_golden(split: str) -> tuple[list[dict], str]:
    """Return the questions of one split ("dev", "holdout" or "all") and the file's version.
    The version is a short hash of the whole file: if the golden set changes, it changes,
    so scores from two different golden sets can never be mixed up."""
    raw = GOLDEN_PATH.read_bytes()
    version = hashlib.sha256(raw).hexdigest()[:12]

    questions = []
    for line in raw.decode().splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        if split == "all" or q["split"] == split:
            questions.append(q)
    return questions, version


def doc_path(source: str) -> str:
    """'k8s-docs-1.32/content/en/docs/concepts/x.md' -> 'concepts/x.md' (how golden labels look)."""
    return "/".join(source.split("/")[4:])


def label(result: dict, version: str) -> str:
    """How a retrieved doc is compared with the golden labels. Labels have no version folder,
    so a doc from the WRONG version gets a "1.28:" prefix and can never count as a hit (D21)."""
    path = doc_path(result["source"])
    return path if result["version"] == version else f"{result['version']}:{path}"


def score_question(retrieved: list[str], relevant: list[str], k: int) -> dict:
    """The four D12 metrics for one question. `retrieved` = top-k doc paths, best first."""
    relevant_set = set(relevant)
    hits = [doc in relevant_set for doc in retrieved]   # e.g. [False, True, False, False, True]

    first_rank = None                                    # rank of the first relevant doc
    for rank, is_hit in enumerate(hits, start=1):        # rank =1,2,3,4 .....      # is_hit= T,F,T,F,F....
        if is_hit:
            first_rank = rank
            break

    return {
        "hit": 1.0 if first_rank else 0.0,               # any relevant doc in the top k?
        "precision": sum(hits) / k,                      # share of the k results that are relevant
        "recall": sum(hits) / len(relevant_set),         # share of the relevant docs we found
        "mrr": 1 / first_rank if first_rank else 0.0,    # 1, 1/2, 1/3 ... or 0 if none found
    }


def run_eval(searcher, questions: list[dict], k: int, version_filter: bool = True) -> list[dict]:
    """Search every question and score it. Returns one row per question.
    With version_filter, each question only searches its own `version` (D21)."""
    rows = []
    for q in questions:
        start = time.perf_counter()
        results = searcher.search_docs(q["question"], k, q["version"] if version_filter else None)
        ms = (time.perf_counter() - start) * 1000
        retrieved = [label(r, q["version"]) for r in results]
        row = {
            "id": q["id"], "type": q["type"], "difficulty": q["difficulty"], "split": q["split"],
            "question": q["question"], "primary": q["primary"], "retrieved": retrieved,
            "ms": round(ms, 1),
        }
        row.update(score_question(retrieved, q["relevant"], k))
        # share of the results that come from another version (should be 0 with the filter)
        row["wrong_version"] = sum(r["version"] != q["version"] for r in results) / len(results) if results else 0.0
        rows.append(row)
    return rows


def average(rows: list[dict]) -> dict:
    averages = {}
    for metric in METRICS:
        averages[metric] = sum(row[metric] for row in rows) / len(rows) if rows else 0.0
    return averages


def latency(rows: list[dict]) -> dict:
    """p50 and p95 of the per-query search time in ms (lesson 3.3: is the reranker worth it?).
    The first query also pays one-time warm-up, which is why p95 matters more than the max."""
    times = [row["ms"] for row in rows]
    if len(times) < 2:
        return {"p50_ms": times[0] if times else 0.0, "p95_ms": times[0] if times else 0.0}
    return {"p50_ms": round(statistics.median(times), 1),
            "p95_ms": round(statistics.quantiles(times, n=20)[18], 1)}


def _line(label: str, rows: list[dict]) -> str:
    a = average(rows)
    return (f"  {label:16} n={len(rows):3} | hit {a['hit']:.2f}  precision {a['precision']:.2f}  "
            f"recall {a['recall']:.2f}  mrr {a['mrr']:.2f}  wrong-version {a['wrong_version']:.2f}")


def print_report(rows: list[dict], name: str, k: int, split: str, version: str) -> None:
    print(f"\neval | {name} k={k} split={split} | golden {version}")
    print(_line("ALL", rows))
    lat = latency(rows)
    print(f"  latency per query: p50 {lat['p50_ms']} ms | p95 {lat['p95_ms']} ms")

    # Never trust only the average: slice by question type and difficulty.
    for field in ("type", "difficulty"):
        print(f" by {field}:")
        for value in sorted({row[field] for row in rows}):
            print(_line(value, [row for row in rows if row[field] == value]))

    misses = [row for row in rows if row["hit"] == 0]
    print(f"\n misses ({len(misses)}): no relevant doc in the top {k}")
    for row in misses:
        print(f"  {row['id']} [{row['type']}] {row['question']}")
        print(f"      wanted: {row['primary']}")
        print(f"      got:    {', '.join(row['retrieved'][:3])}")


def save_results(rows: list[dict], name: str, k: int, split: str, version: str,
                 settings: dict) -> str:
    """One JSON file per run, so runs can be compared later (README table, CI gate).
    `name` carries the chunk settings (e.g. structured_120_o30), so runs never overwrite."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}_k{k}_{split}.json"
    path.write_text(json.dumps({
        **settings, "k": k, "split": split, "golden_version": version,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": {**average(rows), **latency(rows)}, "questions": rows,
    }, indent=2))
    return str(path.relative_to(ROOT))
