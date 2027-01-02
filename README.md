# Kubernetes Docs RAG

Ask a question about Kubernetes and get an answer from the official docs, with the sources it used. If the docs it finds don't cover the question, it's told to say "I don't know" instead of guessing.

The docs change between releases, so the right answer for 1.28 can be wrong for 1.32. This project indexes both versions and only searches the one you ask about.

I built the retrieval without LangChain or a vector database because I wanted to see how each part works, and measure it. It runs on a local Kubernetes cluster, deployed from this repo by ArgoCD.

## How it works

```mermaid
flowchart LR
    Q[Question + version] --> D[Dense search<br/>MiniLM]
    Q --> B[Keyword search<br/>BM25]
    D --> F[Merge rankings<br/>RRF]
    B --> F
    F -->|top 7 docs| P[Prompt with<br/>numbered sources]
    P --> L[Claude Haiku<br/>or local Ollama]
    L --> C[Citation check]
    C --> A[Answer + sources]
```

- **Chunking:** 2,157 pages are split along their headings into 18,212 chunks of about 175 words or less. Code blocks can go over that.
- **Search:** embeddings find text with a similar meaning, and BM25 finds exact terms such as `CrashLoopBackOff`. Reciprocal rank fusion merges the two lists.
- **Answering:** the model gets seven numbered sources and has to cite them like `[2]`. The code then checks that the cited numbers exist.

## Results

I wrote each run to `eval/results/` and tuned on 54 questions. Another 10 were held back and scored once, at the end.

| Top 7 docs | Hit rate | Recall | MRR |
|---|---|---|---|
| **Tuning set (54)** | | | |
| BM25 | 0.91 | 0.74 | 0.68 |
| Dense | 0.96 | 0.77 | 0.72 |
| Hybrid | 0.96 | **0.83** | **0.81** |
| **Held-back set (10)** | | | |
| Dense | 0.80 | 0.75 | 0.41 |
| Hybrid | **1.00** | **0.85** | **0.56** |

MRR measures how close to the top the first correct page is. Ten questions is a small test, so I trust the direction more than the exact numbers.

Two other things I learned:

- **The version filter matters a lot.** Without it, 47% of hybrid results came from the wrong Kubernetes version, and MRR dropped from 0.81 to 0.58.
- **Reranking made things worse.** On an earlier version of the question set, a MiniLM cross-encoder cut MRR from 0.81 to 0.72 and took 113 ms per query. The code is still there, but it's off by default.

I also checked whether answers stick to their sources. On 10 questions answered by a small local model (`llama3.2:3b`) and judged by Claude Haiku, 80% of the claims were supported on average. I haven't scored the Haiku answers yet.

## Run it locally

You need Python 3.15, git, and either [Ollama](https://ollama.com) or an Anthropic API key.

```bash
git clone https://github.com/Mohammed-Nur-030/RAG.git
cd RAG
python3.15 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

The default is Ollama with `llama3.2:3b` (`ollama pull llama3.2:3b`). To use Claude, set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`.

Download the docs and build the embeddings. This only has to be done once:

```bash
python cli/rag_cli.py fetch 1.28
python cli/rag_cli.py fetch 1.32
python cli/rag_cli.py embed
```

Then ask something:

```bash
python cli/rag_cli.py answer "How do I limit the memory a container can use?"
```

To see the prompt without calling a model, add `--dry-run`. To rerun the evaluation:

```bash
python cli/rag_cli.py eval --method hybrid --limit 7
```

### API

```bash
python cli/rag_cli.py serve
```

```bash
curl -X POST localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "How do I limit the memory a container can use?", "version": "1.32"}'
```

There's also `/healthz` for probes, `/metrics` for Prometheus and `/docs` for the interactive API page.

## Running on Kubernetes

The setup uses a local [kind](https://kind.sigs.k8s.io) cluster with its own image registry:

- **Helm** (`helm/k8s-rag`) runs two replicas of the API.
- **ArgoCD** (`deploy/argocd`) watches `main` and applies changes. If someone edits the cluster by hand, it puts things back.
- **Sealed Secrets** keeps the API key encrypted in git.
- **OpenTelemetry and Jaeger** show where the time goes in each request.

Tracing paid off quickly. It showed about a second of client setup on every Claude call, because the code was creating a new client each time. Now it keeps one and reuses it.

To start the cluster and push an image (build the embeddings first, since they're baked into it):

```bash
./deploy/kind-up.sh
docker build -t localhost:5001/k8s-rag:0.2 .
docker push localhost:5001/k8s-rag:0.2
```

ArgoCD and the Sealed Secrets controller have to be installed separately. To deploy your own copy, fork the repo, change `repoURL` in `deploy/argocd`, and replace `sealed-secret.yaml` with one sealed for your cluster. Mine can only be decrypted by my cluster.

## What doesn't work well yet

- **It can find the right page and still miss the answer.** Each page contributes only its best chunk. I asked how to go back to an earlier image version, and it ranked the Deployments page first. But the chunk it picked didn't include `kubectl rollout undo`, so the answer said the command wasn't in the sources. This is the next thing I want to fix.
- **The citation check can be fooled by code.** It reads the `[0]` in `containers[0].image` as a citation.
- **The test questions were written by an LLM.** Real questions from people who run clusters would be a better test.
- **Metrics are only half done.** The endpoint is in the code, but it isn't in the deployed image yet, and there's no Prometheus or Grafana.
- **The evaluation is run by hand.** I'd like CI to block changes that make search worse.
- **It only runs on my machine.** There's no public demo, login or rate limiting.

## Where things are

```
cli/rag_cli.py    command line entry point
cli/lib/          chunking, search, prompts, LLM calls, API, tracing, metrics
eval/             questions, saved results, scripts for looking into misses
helm/             Helm chart for the API
deploy/           kind, ArgoCD and Jaeger setup
```

The docs come from [kubernetes/website](https://github.com/kubernetes/website) and are downloaded by the `fetch` command, not stored here.
