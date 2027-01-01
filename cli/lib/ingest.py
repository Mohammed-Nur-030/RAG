from pathlib import Path
import frontmatter
from lib.config import DATA_DIR, MIN_BODY_CHARS, SKIP_DIR, SKIP_FILES



def fallback_title(file_path: Path) -> str:
    # _index.md is a section page: the folder name is its real name (kubeadm_certs/_index.md -> "kubeadm certs")
    name = file_path.parent.name if file_path.stem == "_index" else file_path.stem
    return name.replace("_", " ").replace("-", " ")


def load_docs():
    docs = []
    skipped_empty = 0
    missing_title = 0

    for file_path in sorted(DATA_DIR.glob("k8s-docs-*/content/en/docs/**/*.md")):
        rel = file_path.relative_to(DATA_DIR)  # data/k8s-docs-1.32/... -> k8s-docs-1.32/...
        if SKIP_DIR.intersection(rel.parts):
            continue
        if "/".join(rel.parts[4:]) in SKIP_FILES:  # parts[:4] = k8s-docs-X/content/en/docs
            continue

        doc = frontmatter.load(file_path)
        if len(doc.content.strip()) < MIN_BODY_CHARS:
            skipped_empty += 1
            continue

        meta = doc.metadata
        if "title" not in meta:
            missing_title += 1

        docs.append({
            "source": str(rel),
            "version": rel.parts[0].removeprefix("k8s-docs-"),  # "k8s-docs-1.32" -> "1.32"
            "title": meta.get("title") or fallback_title(file_path),
            "content_type": meta.get("content_type")
                or ("tool-reference" if "generated" in rel.parts else "unknown"),
            "content": doc.content,
        })

    return docs, skipped_empty, missing_title


if __name__ == "__main__":
    docs, skipped_empty, missing_title = load_docs()
    print(f"Loaded {len(docs)} documents | skipped_empty={skipped_empty} | missing_title={missing_title}")

    # samples = [docs[0]] + [d for d in docs if "generated" in d["source"]][:1]
    # for d in samples:
    #     print({**d, "content": d["content"][:200]})
