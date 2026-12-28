from pathlib import Path

from modules import gemini_analyzer as ga


class FakeInteractions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        raise TimeoutError("request timed out")


class FakeClient:
    def __init__(self):
        self.interactions = FakeInteractions()


def test_call_json_does_not_retry_critic_timeout(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(ga, "_gemini_schema", lambda schema: {"type": "object"})
    try:
        ga._call_json(client, "test-model", [{"type": "text", "text": "x"}], ga.CandidateRanking, retries=0, operation="Gemini final critique")
    except RuntimeError as exc:
        assert "Gemini final critique failed" in str(exc)
    else:
        raise AssertionError("Expected timeout to fail fast")
    assert len(client.interactions.calls) == 1


def test_gemini_timeout_is_positive():
    assert ga.GEMINI_TIMEOUT > 0
    assert ga.GEMINI_API_VERSION in {"v1", "v1beta"}


def test_background_json_polls_to_completion(monkeypatch):
    import modules.gemini_analyzer as ga

    class FakeStep:
        def __init__(self, text):
            self.text = text

    class FakeInteraction:
        def __init__(self, status, ident="i-123", text=None):
            self.id = ident
            self.status = status
            self.output_text = text
            self.error = None
            self.steps = [] if text else [type("Step", (), {"content": [FakeStep('{\"segments\": []}')]})()]

    class Interactions:
        def __init__(self):
            self.states = [FakeInteraction("in_progress"), FakeInteraction("completed", text='{\"segments\": []}') ]
            self.created = None
        def create(self, **kwargs):
            self.created = kwargs
            return FakeInteraction("in_progress")
        def get(self, id):
            return self.states.pop(0)

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    class Schema(ga.BaseModel):
        segments: list = []

    client = Client()
    monkeypatch.setattr(ga, "GEMINI_BACKGROUND_POLL_SECONDS", 0.01)
    monkeypatch.setattr(ga, "GEMINI_BACKGROUND_MAX_WAIT", 2)
    out = ga._background_json(client, "model", [{"type": "text", "text": "x"}], Schema, operation="test")
    assert isinstance(out, Schema)
    assert client.interactions.created["background"] is True


def test_background_json_cancels_on_timeout(monkeypatch):
    import modules.gemini_analyzer as ga

    class I:
        def __init__(self):
            self.id = "slow-1"
            self.status = "in_progress"

    class Interactions:
        def __init__(self):
            self.cancelled = False
        def create(self, **kwargs):
            return I()
        def get(self, id):
            return I()
        def cancel(self, id):
            self.cancelled = True

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    class Schema(ga.BaseModel):
        segments: list = []

    client = Client()
    monkeypatch.setattr(ga, "GEMINI_BACKGROUND_POLL_SECONDS", 0.01)
    monkeypatch.setattr(ga, "GEMINI_BACKGROUND_MAX_WAIT", 0)
    try:
        ga._background_json(client, "model", [{"type": "text", "text": "x"}], Schema, operation="test")
    except TimeoutError:
        pass
    else:
        raise AssertionError("expected TimeoutError")
    assert client.interactions.cancelled is True


def test_gemini_http_options_include_transient_retries():
    from google.genai import types

    options = ga._gemini_http_options("v1", 900_000, retry_attempts=4)

    assert isinstance(options, types.HttpOptions)
    assert options.timeout == 900_000
    assert options.retry_options.attempts == 4
    assert options.retry_options.http_status_codes == [408, 429, 500, 502, 503, 504]


def test_call_json_switches_models_after_bounded_client_timeout(monkeypatch):
    from pydantic import BaseModel
    from modules.gemini_model_router import GeminiModelRouter
    from modules import gemini_model_router as router_module

    class ResponseSchema(BaseModel):
        result: str

    class Interactions:
        def __init__(self):
            self.models = []

        def create(self, **kwargs):
            self.models.append(kwargs["model"])
            if kwargs["model"] == "gemini-primary":
                raise TimeoutError(
                    "Request timed out. This is a client-side timeout. "
                    "You can increase the timeout by setting the timeout argument."
                )
            return type("Interaction", (), {"output_text": '{"result": "fallback-ok"}', "steps": []})()

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    monkeypatch.setattr(ga, "_gemini_schema", lambda _schema: {"type": "object"})
    monkeypatch.setattr(router_module, "_retry_delay", lambda _exc, _attempt: 0.0)
    monkeypatch.setattr(router_module.time, "sleep", lambda _seconds: None)

    client = Client()
    router = GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )

    result = ga._call_json(
        client,
        "gemini-primary",
        [{"type": "text", "text": "rank"}],
        ResponseSchema,
        retries=1,
        operation="Gemini candidate ranking",
        model_router=router,
    )

    assert result.result == "fallback-ok"
    assert client.interactions.models == [
        "gemini-primary", "gemini-primary", "gemini-fallback",
    ]
    assert router.active_model == "gemini-fallback"
