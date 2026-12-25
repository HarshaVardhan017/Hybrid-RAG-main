"""Tests for the Gemini backend on the google-genai SDK."""
from unittest.mock import MagicMock, patch

import pytest
from google import genai

from rag_hybrid import generation
from rag_hybrid.config import GEMINI_MODEL_NAME, MAX_OUTPUT_TOKENS
from rag_hybrid.generation import GenerationError, generate_answer
from rag_hybrid.ingestion import ingest_text


def _fake_client(text="Paris [Chunk ID 0]", candidates=None, error=None):
    client = MagicMock()
    if error:
        client.models.generate_content.side_effect = error
    else:
        response = MagicMock()
        response.text = text
        response.candidates = candidates or []
        client.models.generate_content.return_value = response
    return client


def test_uses_per_request_client_with_native_system_instruction():
    ingest_text("Paris is the capital of France.", doc_name="france")
    client = _fake_client()

    with patch.object(genai, "Client", return_value=client) as client_cls:
        answer = generate_answer("  test-key  ", "Capital of France?", [0], backend="gemini")

    assert answer == "Paris [Chunk ID 0]"
    client_cls.assert_called_once_with(api_key="test-key")  # Key trimmed, passed per request

    kwargs = client.models.generate_content.call_args.kwargs
    assert kwargs["model"] == GEMINI_MODEL_NAME
    config = kwargs["config"]
    assert "Use only the provided context" in config.system_instruction
    assert config.max_output_tokens == MAX_OUTPUT_TOKENS
    # The system prompt is no longer pasted into the user text
    assert "System:" not in kwargs["contents"]
    assert "[Chunk ID 0]" in kwargs["contents"]
    client.close.assert_called_once()


def test_each_request_gets_its_own_client():
    clients = [_fake_client("a"), _fake_client("b")]
    with patch.object(genai, "Client", side_effect=clients) as client_cls:
        generate_answer("key-one", "q1", None, backend="gemini")
        generate_answer("key-two", "q2", None, backend="gemini")

    assert [c.kwargs["api_key"] for c in client_cls.call_args_list] == ["key-one", "key-two"]


def test_client_closed_and_error_wrapped_when_api_call_fails():
    client = _fake_client(error=RuntimeError("429 quota exceeded"))
    with patch.object(genai, "Client", return_value=client):
        with pytest.raises(GenerationError, match="429 quota exceeded"):
            generate_answer("key", "q", None, backend="gemini")
    client.close.assert_called_once()


def test_empty_response_reports_finish_reason():
    candidate = MagicMock()
    candidate.finish_reason = "MAX_TOKENS"
    client = _fake_client(text=None, candidates=[candidate])
    with patch.object(genai, "Client", return_value=client):
        with pytest.raises(GenerationError, match="MAX_TOKENS"):
            generate_answer("key", "q", None, backend="gemini")


def test_module_has_no_global_gemini_state():
    # The old SDK was configured globally with genai.configure(api_key=...)
    assert not hasattr(generation, "genai")
