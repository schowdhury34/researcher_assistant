"""Unit tests for multi-provider LLM factory."""

import pytest
from unittest.mock import patch, Mock
from research_assistant.llm import available_providers, create_llm


@pytest.mark.unit
class TestLLMFactory:
    """Test OpenAI / Gemini / Groq provider detection and LLM creation."""

    def test_available_providers_detection(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        assert available_providers() == []

        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")
        monkeypatch.setenv("GROQ_API_KEY", "test-groq")
        assert available_providers() == ["gemini", "groq"]

    def test_create_llm_gemini_uses_openai_compat_base_url(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")

        with patch("research_assistant.llm.ChatOpenAI") as mock_chat:
            mock_chat.return_value = Mock()
            llm = create_llm()
            assert llm is not None
            kwargs = mock_chat.call_args[1]
            assert kwargs["model"] == "gemini-2.5-flash"
            assert kwargs["api_key"] == "test-gemini"
            assert "generativelanguage.googleapis.com" in kwargs["base_url"]

    def test_create_llm_unsupported_provider_raises(self):
        with pytest.raises(ValueError, match="Unsupported provider"):
            create_llm(provider="unknown_provider")
