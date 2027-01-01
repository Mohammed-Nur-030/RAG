import os
from pathlib import Path

# cli/lib/config.py -> parents[0]=cli/lib, parents[1]=cli, parents[2]=project root
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"

SKIP_DIR = {"images", "contribute", "doc-contributor-tools"}  # D9
# Paths below content/en/docs. test.md is the Markdown smoke-test page: no K8s content,
# and nested fences on purpose (F12).
SKIP_FILES = {"test.md"}
MIN_BODY_CHARS = 50
MAX_TOKENS = 256
LATEST_VERSION = "1.32"  # D21: a question with no version is about today's Kubernetes  # all-MiniLM-L6-v2 reads at most this many tokens and silently drops the rest


def load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY=VALUE lines from .env into the environment (Day 4: LLM settings and the API key).
    Variables already set in the shell win. .env is gitignored: keys never go into git."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
