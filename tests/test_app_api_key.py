"""Tests for Gemini API key resolution in app.handle_query()."""
import sys
from unittest.mock import MagicMock, patch

from rag_hybrid.pipeline import PipelineResult

# Stub gradio when not installed so rag_hybrid.app can be imported cleanly
if "gradio" not in sys.modules:
    sys.modules["gradio"] = MagicMock()

from rag_hybrid import app  # noqa: E402


def test_handle_query_uses_google_api_key_env_when_textbox_blank(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "env-secret-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    fake_result = PipelineResult(mode="llm_only", answer="42")
    with patch.object(app, "run_pipeline", return_value=fake_result) as mock_run:
        answer, *_ = app.handle_query("", "What is 6*7?", "llm_only", "RRF Mode", 0.5, backend="gemini", verify=False)

    assert answer == "42"
    assert mock_run.call_args.kwargs["api_key"] == "env-secret-key"


def test_handle_query_prefers_explicit_textbox_key_over_env(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "env-secret-key")

    fake_result = PipelineResult(mode="llm_only", answer="42")
    with patch.object(app, "run_pipeline", return_value=fake_result) as mock_run:
        app.handle_query("  ui-key  ", "What is 6*7?", "llm_only", "RRF Mode", 0.5, backend="gemini", verify=False)

    assert mock_run.call_args.kwargs["api_key"] == "ui-key"


def test_handle_query_falls_back_to_gemini_api_key_env(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-key")

    fake_result = PipelineResult(mode="llm_only", answer="ok")
    with patch.object(app, "run_pipeline", return_value=fake_result) as mock_run:
        answer, *_ = app.handle_query("   ", "Hi?", "llm_only", "RRF Mode", 0.5, backend="gemini", verify=False)

    assert answer == "ok"
    assert mock_run.call_args.kwargs["api_key"] == "gemini-env-key"


def test_handle_query_errors_when_no_key_in_ui_or_env(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with patch.object(app, "run_pipeline") as mock_run:
        answer, *_ = app.handle_query("", "Hi?", "llm_only", "RRF Mode", 0.5, backend="gemini", verify=False)

    assert "GOOGLE_API_KEY" in answer
    mock_run.assert_not_called()
