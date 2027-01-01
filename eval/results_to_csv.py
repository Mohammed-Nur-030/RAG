"""Ad hoc: collect every eval/results/*.json into one CSV, one row per run.

    uv run python eval/results_to_csv.py              # writes eval/results.csv
    uv run python eval/results_to_csv.py out.csv      # or any path you like
"""
import csv
import json
import re
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results.csv"

# Files from before the --chunk-size/--overlap flags don't store those settings inside,
# but the renamed copies carry them in the filename: structured_180_o0_k5_dev.json
NAME = re.compile(r"^(?P<strategy>[a-z]+)_(?P<chunk_size>\d+)_o(?P<overlap>\d+)_k\d+_\w+\.json$")

COLUMNS = ["file", "strategy", "chunk_size", "overlap", "k", "split", "golden_version",
           "n", "hit", "precision", "recall", "mrr", "misses", "run_at"]

rows = []
for path in sorted(RESULTS_DIR.glob("*.json")):
    data = json.loads(path.read_text())
    from_name = NAME.match(path.name)
    from_name = from_name.groupdict() if from_name else {}

    questions = data["questions"]
    row = {
        "file": path.name,
        "strategy": data.get("strategy") or from_name.get("strategy", ""),
        "chunk_size": data.get("chunk_size") or from_name.get("chunk_size", ""),
        "overlap": data.get("overlap", from_name.get("overlap", "")),
        "k": data["k"],
        "split": data["split"],
        "golden_version": data["golden_version"],
        "n": len(questions),
        "misses": " ".join(q["id"] for q in questions if q["hit"] == 0),
        "run_at": data.get("run_at", ""),
    }
    for metric in ("hit", "precision", "recall", "mrr"):
        row[metric] = round(data["summary"][metric], 3)
    rows.append(row)

with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)

print(f"wrote {len(rows)} runs to {OUT}")
