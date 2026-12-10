"""LLM factory & secret loader supporting Groq, Google Gemini, OpenAI, Streamlit secrets, and auto-fallback."""

import os
import sys
from typing import Any, Dict, List, Optional
from langchain_openai import ChatOpenAI


PROVIDER_MODELS: Dict[str, List[str]] = {
    "groq": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
    "gemini": ["gemini-3.5-flash", "gemini-4-hydrogen", "gemini-3.5-flash-lite"],
    "openai": ["gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini"],
}

PROVIDER_ENV_KEYS: Dict[str, str] = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai": "OPENAI_API_KEY",
}

PROVIDER_BASE_URLS: Dict[str, Optional[str]] = {
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "openai": None,
}


def _is_retryable_provider_error(exc: Exception) -> bool:
    """Return True if the error indicates rate limits, quota exhaustion, tool_use_failed, timeout, or transient 5xx."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return any(
        token in name or token in msg
        for token in (
            "ratelimit",
            "429",
            "resource_exhausted",
            "quota",
            "tool_use_failed",
            "tool choice is none",
            "timeout",
            "503",
            "502",
            "500",
            "overloaded",
            "service unavailable",
        )
    )


class _StructuredFallbackRunner:
    """Runs with_structured_output() across ordered fallback LLMs on rate-limit/transient errors."""

    def __init__(self, runners: List[Any]):
        self._runners = runners

    def invoke(self, *args, **kwargs):
        last_exc: Optional[Exception] = None
        for idx, runner in enumerate(self._runners):
            try:
                return runner.invoke(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if idx < len(self._runners) - 1 and _is_retryable_provider_error(exc):
                    continue
                raise
        raise last_exc  # pragma: no cover


class FallbackLLM:
    """Thin wrapper around ordered ChatOpenAI instances that fails over automatically on 429/5xx."""

    def __init__(self, llms: List[ChatOpenAI]):
        if not llms:
            raise ValueError("FallbackLLM requires at least one LLM instance.")
        self._llms = llms
        self.model = getattr(llms[0], "model_name", getattr(llms[0], "model", ""))
        self.temperature = getattr(llms[0], "temperature", 0.0)

    def invoke(self, *args, **kwargs):
        last_exc: Optional[Exception] = None
        for idx, llm in enumerate(self._llms):
            try:
                return llm.invoke(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                if idx < len(self._llms) - 1 and _is_retryable_provider_error(exc):
                    continue
                raise
        raise last_exc  # pragma: no cover

    def with_structured_output(self, schema: Any, **kwargs):
        runners = [llm.with_structured_output(schema, **kwargs) for llm in self._llms]
        return _StructuredFallbackRunner(runners)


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


def _build_single_llm(provider: str, model: Optional[str], temperature: float) -> ChatOpenAI:
    selected_model = model or PROVIDER_MODELS[provider][0]
    api_key = get_secret(PROVIDER_ENV_KEYS[provider])
    base_url = PROVIDER_BASE_URLS[provider]

    kwargs: Dict[str, Any] = {
        "model": selected_model,
        "temperature": temperature,
        "timeout": 30,
        "max_retries": 1,
    }
    if provider == "groq":
        # Stay within Groq free-tier output-tokens-per-minute limits
        kwargs["max_tokens"] = 700 if "qwen" in selected_model else 1200
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url

    return ChatOpenAI(**kwargs)


def create_llm(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
    enable_fallback: bool = True,
) -> Any:
    """Create a ChatOpenAI-compatible LLM (with automatic cross-provider fallback on 429/5xx/tool_use_failed)."""
    configured = available_providers()
    if provider is None:
        provider = configured[0] if configured else "openai"

    provider = provider.lower()
    if provider not in PROVIDER_MODELS:
        raise ValueError(f"Unsupported provider '{provider}'. Choose from: {list(PROVIDER_MODELS.keys())}")

    chosen_model = model or PROVIDER_MODELS[provider][0]
    primary = _build_single_llm(provider, chosen_model, temperature)
    if not enable_fallback:
        return primary

    fallbacks: List[ChatOpenAI] = [primary]
    # Add secondary model on the same provider (e.g. qwen3.8-27b for Groq, gemini-4-hydrogen for Gemini)
    for alt_model in PROVIDER_MODELS[provider]:
        if alt_model != chosen_model:
            fallbacks.append(_build_single_llm(provider, alt_model, temperature))
            break

    # Add other configured providers as automatic fallbacks
    for other_provider in configured:
        if other_provider != provider:
            fallbacks.append(_build_single_llm(other_provider, None, temperature))

    if len(fallbacks) == 1:
        return primary
    return FallbackLLM(fallbacks)
