"""LLM factory & secret loader supporting OpenAI, Google Gemini, Groq, and Streamlit secrets."""

import os
import sys
from typing import Dict, List, Optional
from langchain_openai import ChatOpenAI


PROVIDER_MODELS: Dict[str, List[str]] = {
    "gemini": ["gemini-3.5-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite"],
    "groq": ["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"],
}

PROVIDER_ENV_KEYS: Dict[str, str] = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openai": "OPENAI_API_KEY",
}

PROVIDER_BASE_URLS: Dict[str, Optional[str]] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
    "openai": None,
}


def get_secret(key: str, default: str = "") -> str:
    """Read a secret from environment variables first, falling back to Streamlit st.secrets."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            if key in st.secrets:
                secret_val = str(st.secrets[key]).strip()
                if secret_val:
                    return secret_val
        except Exception:
            pass
    return default


def available_providers() -> List[str]:
    """Return list of configured LLM providers based on env vars / Streamlit secrets."""
    return [
        provider
        for provider, env_var in PROVIDER_ENV_KEYS.items()
        if get_secret(env_var)
    ]


def create_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> ChatOpenAI:
    """Create a ChatOpenAI-compatible LLM for Gemini, Groq, or OpenAI."""
    if provider is None:
        configured = available_providers()
        provider = configured[0] if configured else "openai"

    provider = provider.lower()
    if provider not in PROVIDER_MODELS:
        raise ValueError(f"Unsupported provider '{provider}'. Choose from: {list(PROVIDER_MODELS.keys())}")

    selected_model = model or PROVIDER_MODELS[provider][0]
    api_key = get_secret(PROVIDER_ENV_KEYS[provider])
    base_url = PROVIDER_BASE_URLS[provider]

    kwargs = {
        "model": selected_model,
        "temperature": temperature,
        "timeout": 30,
        "max_retries": 1,
    }
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)
