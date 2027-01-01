# K8s docs RAG API. Skeleton: fill in every   (Day 4.4b).
#
# Build:  docker build -t k8s-rag:0.1 .
# Run:    docker run --rm -p 8000:8000 --env-file .env k8s-rag:0.1
#
# What goes in the image (the bake decision): code + docs (data/) + the one embedding cache the
# app loads + the MiniLM model. What never goes in: .env / the API key (it arrives at run time).


# ---- 1. Base image --------------------------------------------------------------------------
# Debian "slim" flavour of the same Python version you use locally (3.15), so no surprises.
# Slim = no compilers or docs -> smaller and fewer things to patch.
FROM python:3.15-slim


# ---- 2. Environment (NOT secrets: these end up inside the image) ----------------------------
# PYTHONUNBUFFERED=1        print() shows up in `docker logs` immediately, not in chunks
# PYTHONDONTWRITEBYTECODE=1 no .pyc files written into the image
# PIP_NO_CACHE_DIR=1        pip doesn't keep its download cache -> smaller layer
# HF_HOME=/app/.hf          where the MiniLM model gets downloaded (and later read from)
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf

WORKDIR /app


# ---- 3. Dependencies FIRST (layer caching) ------------------------------------------------
# Copy ONLY requirements.txt, then install. Code changes later won't invalidate this slow layer.
# torch: install the CPU-only build. The default Linux wheel drags in GBs of GPU libraries.
#   hint: pip's --extra-index-url https://download.pytorch.org/whl/cpu
#   (the pinned torch==2.16.0 then resolves to the "+cpu" build)
 
COPY requirements.txt .

# One install. --extra-index-url ADDS the CPU index next to PyPI (--index-url would REPLACE
# PyPI, and fastapi etc. couldn't be found). The pinned torch==2.16.0 matches 2.16.0+cpu there.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
 


# ---- 4. Bake the embedding model into the image ------------------------------------------
# Download all-MiniLM-L6-v2 NOW, at build time, into $HF_HOME, so the pod never downloads
# anything at startup (faster start, works without internet).
#   hint: a one-line `python -c "..."` that constructs a SentenceTransformer with the
#   model name used in cli/lib/embed.py
 
# Same name as MODEL_NAME in cli/lib/embed.py: at runtime HF_HUB_OFFLINE=1 can't look up another.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
# After the download: tell Hugging Face never to go online at runtime.
ENV HF_HUB_OFFLINE=1


# ---- 5. The app: data and cache, then code (most-often-changed LAST) -----------------------
# config.py finds everything relative to the project root, which is /app here:
#   /app/data/...   the docs (needed: startup re-chunks them to check the cache fingerprint)
#   /app/cache/...  the embeddings for structured 175/o20
#   /app/cli/...    the code
# Your .dockerignore decides what is actually in data/ and cache/ when these run.
 
COPY data/ ./data/
COPY cache/ ./cache/
COPY cli/ ./cli/
 
 


# ---- 6. Don't run as root -----------------------------------------------------------------
# Create an unprivileged user (a fixed numeric UID, e.g. 10001, helps Kubernetes
# `runAsNonRoot` checks) and switch to it. Everything copied above stays readable.
 
RUN useradd --uid 10001 --create-home appuser

USER appuser
 


# ---- 7. Port and start command --------------------------------------------------------------
# EXPOSE documents the port (it doesn't publish it; `docker run -p` does).
# CMD is the container's main process: the API server, listening on ALL interfaces (0.0.0.0),
# otherwise nothing outside the container can reach it. Use the JSON ["...", "..."] form.
#   hint: the `serve` command of cli/rag_cli.py, with --host and --port
 
EXPOSE 8000
CMD ["python", "cli/rag_cli.py", "serve", "--host", "0.0.0.0", "--port", "8000"]
 

