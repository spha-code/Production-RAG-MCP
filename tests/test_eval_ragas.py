# tests/test_eval_ragas.py - the eval harness must never score error strings
from unittest.mock import patch

import pytest

from scripts import eval_ragas


class _Response:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def ask(payload):
    with patch("scripts.eval_ragas.requests.post", return_value=_Response(payload)):
        return eval_ragas.ask_chat("http://backend/api", "question", 3, 5.0)


def test_ask_chat_returns_a_real_answer():
    chat = ask({"answer": "Paris is the capital of France.", "mode": "general"})
    assert chat["answer"] == "Paris is the capital of France."


def test_ask_chat_raises_on_a_legacy_error_string():
    with pytest.raises(eval_ragas.BackendChatError):
        ask({"answer": "❌ API error 503: busy", "mode": "rag"})


def test_ask_chat_raises_on_mode_error():
    with pytest.raises(eval_ragas.BackendChatError):
        ask({"answer": "💬 I encountered an error.", "mode": "error"})


def test_backend_errors_are_retryable():
    assert eval_ragas.is_retryable(eval_ragas.BackendChatError("backend error answer"))


def test_transient_api_errors_are_retryable():
    assert eval_ragas.is_retryable(RuntimeError("503 Service Unavailable"))


def test_unexpected_errors_are_not_retryable():
    assert not eval_ragas.is_retryable(ValueError("unknown metric 'foo'"))
