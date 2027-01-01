import re, frontmatter
body = frontmatter.load("data/k8s-docs-1.32/content/en/docs/concepts/workloads/controllers/deployment.md").content
parts = re.split(r"(?<=[.!?])\s+", body)
print(parts[1])
for p in parts[:40]: print(repr(p))