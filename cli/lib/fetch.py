import subprocess
from pathlib import Path

from lib.config import DATA_DIR

REPO = "https://github.com/kubernetes/website.git"


def fetch_corpus(version: str) -> Path:
    """Shallow, sparse clone of one Kubernetes docs release into data/k8s-docs-<version>."""
    target = DATA_DIR / f"k8s-docs-{version}"
    if target.exists():
        print(f"{target} already exists, skipping")
        return target

    branch = f"release-{version}"
    # --depth 1: no history. --filter=blob:none: download file contents only for
    # what we check out (docs), not the whole site (images, translations).
    subprocess.run(["git", "clone", "--no-checkout", "--depth", "1", "--filter=blob:none",
                    "--branch", branch, REPO, str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "sparse-checkout", "set",
                    "--cone", "content/en/docs"], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", branch], check=True)
    print(f"Fetched release-{version} into {target}")
    return target
