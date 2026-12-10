"""LLM factory supporting OpenAI, Google Gemini, and Groq via OpenAI-compatible APIs."""

import os
from typing import Dict, List, Optional
from langchain_openai import ChatOpenAI


PROVIDER_MODELS: Dict[str, List[str]] = {
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"],
    "gemini": ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
    "groq": ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"],
}

PROVIDER_ENV_KEYS: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
}

PROVIDER_BASE_URLS: Dict[str, Optional[str]] = {
    "openai": None,
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
}


def available_providers() -> List[str]:
    """Return list of configured LLM providers based on environment variables."""
    return [
        provider
        for provider, env_var in PROVIDER_ENV_KEYS.items()
        if os.getenv(env_var)
    ]


def create_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Create a ChatOpenAI-compatible LLM for OpenAI, Gemini, or Groq."""
    if provider is None:
        configured = available_providers()
        provider = configured[0] if configured else "openai"

    provider = provider.lower()
    if provider not in PROVIDER_MODELS:
        raise ValueError(f"Unsupported provider '{provider}'. Choose from: {list(PROVIDER_MODELS.keys())}")

    selected_model = model or PROVIDER_MODELS[provider][0]
    api_key = os.getenv(PROVIDER_ENV_KEYS[provider])
    base_url = PROVIDER_BASE_URLS[provider]

    kwargs = {
        "model": selected_model,
        "temperature": temperature,
    }
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)
