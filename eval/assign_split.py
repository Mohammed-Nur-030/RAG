"""Give every golden question a `split`: about 20% `holdout`, the rest `dev`.

The split depends only on the question's id (a hash), never on its position in the file,
so adding new questions later never moves an existing question between dev and holdout.

    uv run python eval/assign_split.py
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

GOLDEN = Path(__file__).parent / "golden.jsonl"
HOLDOUT_EVERY = 5  # 1 in 5 -> about 20%


# Questions that were discussed in the open, so they can't be a fair final exam any more.
FORCE_DEV = {"q01"}   # q01 was used as the worked example while explaining holdout (Day 2)


def split_for(qid: str) -> str:
    if qid in FORCE_DEV:
        return "dev"
    number = int(hashlib.sha256(qid.encode()).hexdigest(), 16)
    return "holdout" if number % HOLDOUT_EVERY == 0 else "dev"


def main() -> None:
    rows = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    for row in rows:
        row["split"] = split_for(row["id"])
    GOLDEN.write_text("".join(json.dumps(row) + "\n" for row in rows))

    counts = Counter((row["type"], row["split"]) for row in rows)
    for t in sorted({row["type"] for row in rows}):
        print(f"{t:16} dev={counts[(t, 'dev')]:2}  holdout={counts[(t, 'holdout')]}")
    print(f"total: {len(rows)} | holdout: {sum(r['split'] == 'holdout' for r in rows)}")


if __name__ == "__main__":
    main()
