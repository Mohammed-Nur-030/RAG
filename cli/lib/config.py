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
