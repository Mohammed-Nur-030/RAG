"""One function to call an LLM, with two backends (lesson 4.1b).

    LLM_PROVIDER=ollama     -> a local model through Ollama's HTTP API (free, no key)
    LLM_PROVIDER=anthropic  -> the Claude API through the official `anthropic` SDK (needs ANTHROPIC_API_KEY)

The rest of the code only calls complete(system, user), so switching provider is a config
change, not a code change. Settings come from the environment (or .env, see config.load_env).
"""
import functools
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_MODELS = {
    "ollama": "llama3.2:3b",         # small local model: fine for building and testing
    "anthropic": "claude-haiku-5-5",  # your choice: cheap, good enough for cited answers
}


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    ms: float            # wall-clock time of the call (Day 5 metrics will use this)


class LLMError(RuntimeError):
    """A clear, actionable message instead of a stack trace (no server, no key, refusal...)."""


def settings(role: str = "LLM") -> tuple[str, str]:
    """role "LLM" = the answer model (LLM_PROVIDER / LLM_MODEL).
    role "JUDGE" = the faithfulness judge (JUDGE_PROVIDER / JUDGE_MODEL); unset = same as LLM.
    A judge from a different, stronger model is better: a model grading itself is lenient."""
    provider = (os.environ.get(f"{role}_PROVIDER", "").strip().lower()
                or os.environ.get("LLM_PROVIDER", "ollama").strip().lower())
    if provider not in DEFAULT_MODELS:
        raise LLMError(f"{role}_PROVIDER={provider!r}: use 'ollama' or 'anthropic'")
    model = os.environ.get(f"{role}_MODEL", "").strip()
    if not model and role != "LLM" and not os.environ.get(f"{role}_PROVIDER"):
        model = os.environ.get("LLM_MODEL", "").strip()
    return provider, model or DEFAULT_MODELS[provider]


def complete(system: str, user: str, schema: dict | None = None, role: str = "LLM") -> LLMResult:
    """`schema` = a JSON schema the reply must follow (used by the judge). Both backends
    enforce it: Ollama's `format` field, the Claude API's output_config.format."""
    provider, model = settings(role)
    start = time.perf_counter()
    if provider == "ollama":
        text, tokens_in, tokens_out = _ollama(system, user, model, schema)
    else:
        text, tokens_in, tokens_out = _anthropic(system, user, model, schema)
    ms = (time.perf_counter() - start) * 1000
    return LLMResult(text.strip(), provider, model, tokens_in, tokens_out, round(ms))


def _ollama(system: str, user: str, model: str, schema: dict | None = None) -> tuple[str, int, int]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "options": {
            "temperature": 0,   # same question -> same answer: easier to evaluate
            # Ollama's default window here is 4096 tokens (from its log: default_num_ctx=4096).
            # Our prompt is ~2,600 tokens + the answer; past the window Ollama silently drops
            # the START of the prompt, i.e. the rules. 8192 leaves room.
            "num_ctx": 8192,
            # Hard cap on the reply. With a JSON schema a small model can loop, listing claims
            # forever (it hung q12's judge call for 300 s). No real answer needs more than this.
            "num_predict": 2048,
        },
        **({"format": schema} if schema else {}),
    }).encode()
    # Inside a container, localhost is the container itself: set OLLAMA_URL to
    # http://host.docker.internal:11434 to reach the Ollama running on your Mac.
    base = os.environ.get("OLLAMA_URL", "").strip() or "http://localhost:11434"
    request = urllib.request.Request(f"{base.rstrip('/')}/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            data = json.loads(response.read())
    except TimeoutError as e:
        raise LLMError(f"Ollama took over 180 s ({model}); the reply was probably stuck in a loop.") from e
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        if e.code == 404:
            raise LLMError(f"Ollama has no model {model!r}. Run: ollama pull {model}") from e
        raise LLMError(f"Ollama error {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise LLMError("Ollama isn't running. Start it with `ollama serve` (or open the Ollama app).") from e
    return data["message"]["content"], data.get("prompt_eval_count", 0), data.get("eval_count", 0)


def _claude_schema(schema):
    """Copy of the schema without keywords Claude's structured outputs don't support
    ("complex array constraints" such as maxItems). The cap exists only to stop small local
    models from looping (D23); the prompt still asks for at most 12 claims."""
    if isinstance(schema, dict):
        return {k: _claude_schema(v) for k, v in schema.items() if k not in ("maxItems", "minItems")}
    if isinstance(schema, list):
        return [_claude_schema(v) for v in schema]
    return schema


@functools.cache
def _claude_client():
    """ONE client per process, reused by every call (Day 5 T1 trace: a new client per call cost
    ~1 s inside `generate`: the SDK import + a fresh HTTPS/TLS connection every time).
    The client keeps its connection pool open, so later calls skip the handshake."""
    import anthropic   # imported here so the Ollama path doesn't need the SDK
    return anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from the environment


def warm_up() -> str:
    """Create the LLM client before the first request (called from the API's startup)."""
    provider, model = settings("LLM")
    if provider == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        _claude_client()
        return f"{provider}:{model} client ready"
    return f"{provider}:{model} (no warm-up needed)"


def _anthropic(system: str, user: str, model: str, schema: dict | None = None) -> tuple[str, int, int]:
    import anthropic   # cheap after the first time: Python caches imported modules

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise LLMError("LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY in .env (from the Claude Console).")
    client = _claude_client()
    try:
        response = client.messages.create(
            model=model,
            max_tokens=16000,
            system=system,
            output_config={
                "effort": "low",   # short factual answers from given sources
                **({"format": {"type": "json_schema", "schema": _claude_schema(schema)}} if schema else {}),
            },
            messages=[{"role": "user", "content": user}],
        )
    except anthropic.AuthenticationError as e:
        raise LLMError("ANTHROPIC_API_KEY was rejected. Check the key in .env.") from e
    except anthropic.RateLimitError as e:
        raise LLMError("Claude API rate limit hit. Wait a bit and retry.") from e
    except anthropic.APIConnectionError as e:
        raise LLMError("Can't reach the Claude API. Check your network.") from e

    if response.stop_reason == "refusal":
        raise LLMError(f"The model declined this request ({getattr(response.stop_details, 'category', None)}).")
    text = "".join(block.text for block in response.content if block.type == "text")
    return text, response.usage.input_tokens, response.usage.output_tokens
