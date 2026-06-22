"""Optional LLM factory.

Sentinel is LLM-optional by design: with no API key it falls back to a
deterministic, template-grounded narrative engine, so the public demo
never breaks and never hallucinates. With a key set, narratives are
LLM-generated (any OpenAI-compatible endpoint) and still pass through the
same deterministic critic gate before a human ever sees them.
"""

from __future__ import annotations

from sentinel.config import settings


def get_llm():
    """Return a LangChain chat model, or ``None`` when not configured."""
    if not settings.llm_enabled:
        return None
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        return None
    kwargs: dict = {
        "model": settings.llm_model,
        "api_key": settings.llm_api_key,
        "temperature": 0.1,
        "timeout": 60,
        "max_retries": 2,
    }
    if settings.llm_base_url:
        kwargs["base_url"] = settings.llm_base_url
    return ChatOpenAI(**kwargs)
