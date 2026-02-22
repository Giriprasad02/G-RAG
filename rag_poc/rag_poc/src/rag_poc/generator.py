"""
LLM generator module.

Supported providers (set via config.yaml → llm.provider):
    openrouter  — 200+ models via https://openrouter.ai (default)
    openai      — Direct OpenAI API
    ollama      — Local LLM via Ollama REST API
    stub        — No LLM; returns retrieved context (useful for testing retrieval)

Environment variables:
    OPENROUTER_API_KEY  — required for provider "openrouter"
    OPENAI_API_KEY      — required for provider "openai"
"""
from __future__ import annotations

import os

from .config import LLMCfg
from .retrievers import DocHit


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------


def format_context(hits: list[DocHit]) -> str:
    """Format retrieved chunks as a numbered context block."""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] source={h.source}  id={h.doc_id}\n{h.text}")
    return "\n\n".join(blocks)


def _build_messages(query: str, context: str) -> list[dict]:
    """Build OpenAI-compatible messages list."""
    system = (
        "You are a helpful, precise assistant. "
        "Answer the user's question using ONLY the provided context. "
        "Cite sources inline using their [N] index number (e.g. [1], [2]). "
        "If the context does not contain enough information to answer, say so clearly."
    )
    user = f"Context:\n{context}\n\nQuestion: {query}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# Stub (no LLM)
# ---------------------------------------------------------------------------


def generate_stub(query: str, hits: list[DocHit]) -> str:
    ctx = format_context(hits)
    return (
        "STUB ANSWER — set llm.provider in config.yaml to 'openrouter'.\n\n"
        f"Question: {query}\n\n"
        f"Top retrieved evidence:\n{ctx}"
    )


# ---------------------------------------------------------------------------
# OpenRouter (primary)
# ---------------------------------------------------------------------------


def generate_openrouter(query: str, hits: list[DocHit], cfg: LLMCfg) -> str:
    """
    Call OpenRouter's OpenAI-compatible /chat/completions endpoint.

    OpenRouter is a unified gateway to 200+ models (GPT-4o, Claude, Gemini,
    Llama, Mistral, and more) via a single API key and one consistent interface.

    Docs: https://openrouter.ai/docs/quickstart
    Get a free key: https://openrouter.ai/keys
    """
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Install openai: pip install openai") from exc

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY environment variable is not set.\n"
            "Get a free key at https://openrouter.ai/keys and add it to your .env file."
        )

    # Build optional attribution headers
    # Setting these shows your app on the openrouter.ai leaderboard rankings
    extra_headers: dict[str, str] = {}
    if cfg.openrouter_site_url:
        extra_headers["HTTP-Referer"] = cfg.openrouter_site_url
    if cfg.openrouter_site_name:
        extra_headers["X-Title"] = cfg.openrouter_site_name

    client = OpenAI(
        base_url=cfg.openrouter_base_url,   # https://openrouter.ai/api/v1
        api_key=api_key,
        default_headers=extra_headers if extra_headers else None,
    )

    ctx = format_context(hits)
    messages = _build_messages(query, ctx)

    resp = client.chat.completions.create(
        model=cfg.openrouter_model,
        messages=messages,   # type: ignore[arg-type]
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
    )

    return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# OpenAI (direct, no OpenRouter)
# ---------------------------------------------------------------------------


def generate_openai(query: str, hits: list[DocHit], cfg: LLMCfg) -> str:
    """Direct OpenAI API call (bypasses OpenRouter)."""
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ImportError("Install openai: pip install openai") from exc

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable is not set.")

    client = OpenAI(api_key=api_key)
    ctx = format_context(hits)
    messages = _build_messages(query, ctx)

    resp = client.chat.completions.create(
        model=cfg.openai_model,
        messages=messages,   # type: ignore[arg-type]
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
    )
    return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Ollama (local LLM)
# ---------------------------------------------------------------------------


def generate_ollama(query: str, hits: list[DocHit], cfg: LLMCfg) -> str:
    """Call a locally running Ollama server (https://ollama.com)."""
    try:
        import httpx
    except ImportError as exc:
        raise ImportError("Install httpx: pip install httpx") from exc

    ctx = format_context(hits)
    messages = _build_messages(query, ctx)

    payload = {
        "model": cfg.ollama_model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": cfg.temperature,
            "num_predict": cfg.max_tokens,
        },
    }

    resp = httpx.post(
        f"{cfg.ollama_base_url}/api/chat",
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


_VALID_PROVIDERS = {"openrouter", "openai", "ollama", "stub"}


def generate(query: str, hits: list[DocHit], cfg: LLMCfg) -> str:
    """Route to the correct LLM provider based on cfg.provider."""
    if cfg.provider == "openrouter":
        return generate_openrouter(query, hits, cfg)
    elif cfg.provider == "openai":
        return generate_openai(query, hits, cfg)
    elif cfg.provider == "ollama":
        return generate_ollama(query, hits, cfg)
    elif cfg.provider == "stub":
        return generate_stub(query, hits)
    else:
        raise ValueError(
            f"Unknown LLM provider: {cfg.provider!r}. "
            f"Valid providers: {', '.join(sorted(_VALID_PROVIDERS))}"
        )
