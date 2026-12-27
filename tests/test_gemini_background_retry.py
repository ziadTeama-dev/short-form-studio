"""Regression tests for transient Gemini final-critique overloads."""
from pydantic import BaseModel
import pytest

from modules import gemini_analyzer as ga


class ResultSchema(BaseModel):
    segments: list[dict] = []


class FakeInteraction:
    def __init__(self, *, ident="job-1", status="completed", output_text='{"segments": []}'):
        self.id = ident
        self.status = status
        self.output_text = output_text
        self.error = None
        self.steps = []


class OverloadError(RuntimeError):
    status_code = 503

    def __str__(self):
        return "Error code: 503 - gemini-3.6-flash is currently experiencing high demand"


class BadRequestError(RuntimeError):
    status_code = 400

    def __str__(self):
        return "Error code: 400 - invalid request"


def setup_fast_retry(monkeypatch, *, create_retries=2, poll_retries=2):
    monkeypatch.setattr(ga, "GEMINI_BACKGROUND_START_RETRIES", create_retries)
    monkeypatch.setattr(ga, "GEMINI_BACKGROUND_POLL_RETRIES", poll_retries)
    monkeypatch.setattr(ga, "AI_RETRY_BASE_SECONDS", 0.01)
    monkeypatch.setattr(ga, "GEMINI_BACKGROUND_POLL_SECONDS", 0.5)
    monkeypatch.setattr(ga, "GEMINI_BACKGROUND_MAX_WAIT", 5)
    monkeypatch.setattr(ga.time, "sleep", lambda _seconds: None)


def test_background_critique_retries_503_on_creation(monkeypatch):
    setup_fast_retry(monkeypatch)

    class Interactions:
        def __init__(self):
            self.create_calls = 0
            self.get_calls = 0

        def create(self, **kwargs):
            self.create_calls += 1
            if self.create_calls < 3:
                raise OverloadError()
            assert kwargs["background"] is True
            return FakeInteraction(status="in_progress", output_text=None)

        def get(self, id):
            self.get_calls += 1
            return FakeInteraction(status="completed")

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    client = Client()
    result = ga._background_json(
        client, "gemini-3.6-flash", [{"type": "text", "text": "review"}],
        ResultSchema, operation="Gemini final critique",
    )

    assert result.segments == []
    assert client.interactions.create_calls == 3
    assert client.interactions.get_calls == 1


def test_background_critique_gives_actionable_error_after_repeated_503(monkeypatch):
    setup_fast_retry(monkeypatch, create_retries=2)

    class Interactions:
        calls = 0

        def create(self, **kwargs):
            self.calls += 1
            raise OverloadError()

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    client = Client()
    with pytest.raises(RuntimeError, match=r"could not start after 3 attempts.*HTTP 503.*try again later"):
        ga._background_json(
            client, "gemini-3.6-flash", [{"type": "text", "text": "review"}],
            ResultSchema, operation="Gemini final critique",
        )
    assert client.interactions.calls == 3


def test_background_critique_does_not_retry_deterministic_400(monkeypatch):
    setup_fast_retry(monkeypatch)

    class Interactions:
        calls = 0

        def create(self, **kwargs):
            self.calls += 1
            raise BadRequestError()

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    client = Client()
    with pytest.raises(RuntimeError, match="could not start"):
        ga._background_json(
            client, "gemini-3.6-flash", [{"type": "text", "text": "review"}],
            ResultSchema, operation="Gemini final critique",
        )
    assert client.interactions.calls == 1


def test_background_poll_retries_503_without_recreating_job(monkeypatch):
    setup_fast_retry(monkeypatch, poll_retries=2)

    class Interactions:
        def __init__(self):
            self.create_calls = 0
            self.get_calls = 0

        def create(self, **kwargs):
            self.create_calls += 1
            return FakeInteraction(status="in_progress", output_text=None)

        def get(self, id):
            self.get_calls += 1
            if self.get_calls == 1:
                raise OverloadError()
            return FakeInteraction(status="completed")

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    client = Client()
    result = ga._background_json(
        client, "gemini-3.6-flash", [{"type": "text", "text": "review"}],
        ResultSchema, operation="Gemini final critique",
    )

    assert result.segments == []
    assert client.interactions.create_calls == 1
    assert client.interactions.get_calls == 2
