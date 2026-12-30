from pathlib import Path
import frontmatter

DATA_DIR=Path('data')
SKIP_DIR={"images"}


k8s_docs={}
k8s_docs=[]
for file_path in DATA_DIR.rglob("*.md"):
    if SKIP_DIR.intersection(file_path.parts):
        continue
    doc=frontmatter.load(file_path)
    
    k8s_docs.append({
        "source":str(file_path),
        "metadata":doc.metadata.get("title"),
        "content":doc.content,
        "version":"1.32"
    })

print(f"Loaded {len(k8s_docs)} documents")
print(k8s_docs[0])