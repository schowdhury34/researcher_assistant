"""Unit tests for multi-provider LLM factory and automatic 429 fallback."""

import pytest
from unittest.mock import patch, Mock
from research_assistant.llm import available_providers, create_llm, FallbackLLM


@pytest.mark.unit
class TestLLMFactory:
    """Test Groq / Gemini / OpenAI provider detection, creation, and 429 fallback."""

    def test_available_providers_detection(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        assert available_providers() == []

        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
        monkeypatch.setenv("GROQ_API_KEY", "test-groq")
        assert available_providers() == ["groq", "gemini"]

    def test_create_llm_gemini_uses_openai_compat_base_url(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")

        with patch("research_assistant.llm.ChatOpenAI") as mock_chat:
            mock_chat.return_value = Mock()
            llm = create_llm(provider="gemini", enable_fallback=False)
            assert llm is not None
            kwargs = mock_chat.call_args[1]
            assert kwargs["model"] == "gemini-3.5-flash"
            assert kwargs["api_key"] == "test-gemini"
            assert "generativelanguage.googleapis.com" in kwargs["base_url"]

    def test_fallback_llm_recovers_from_429_rate_limit(self):
        primary = Mock()
        primary.invoke.side_effect = RuntimeError("Error code: 429 RESOURCE_EXHAUSTED quota exceeded")
        secondary = Mock()
        ok_resp = Mock()
        ok_resp.content = "Recovered via Groq!"
        secondary.invoke.return_value = ok_resp

        fb = FallbackLLM([primary, secondary])
        out = fb.invoke("hello")
        assert out.content == "Recovered via Groq!"
        assert primary.invoke.call_count == 1
        assert secondary.invoke.call_count == 1

    def test_create_llm_unsupported_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported provider"):
            create_llm(provider="unknown_provider")
