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


def test_background_create_overload_fails_over_to_next_model(monkeypatch, tmp_path):
    from modules.gemini_model_router import GeminiModelRouter

    setup_fast_retry(monkeypatch, create_retries=1)

    class Interactions:
        def __init__(self):
            self.created_models = []
            self.get_calls = 0

        def create(self, **kwargs):
            model = kwargs["model"]
            self.created_models.append(model)
            if model == "gemini-primary":
                raise OverloadError()
            return FakeInteraction(ident="fallback-job", status="in_progress", output_text=None)

        def get(self, id):
            self.get_calls += 1
            assert id == "fallback-job"
            return FakeInteraction(status="completed")

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    client = Client()
    router = GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )
    checkpoint = tmp_path / "rank.interaction.json"

    result = ga._background_json(
        client,
        "gemini-primary",
        [{"type": "text", "text": "rank"}],
        ResultSchema,
        operation="Gemini candidate ranking",
        model_router=router,
        checkpoint_path=checkpoint,
    )

    assert result.segments == []
    assert client.interactions.created_models == [
        "gemini-primary", "gemini-primary", "gemini-fallback",
    ]
    assert client.interactions.get_calls == 1
    assert not checkpoint.exists()
    assert router.active_model == "gemini-fallback"


def test_background_poll_failure_preserves_job_and_resume_does_not_recreate(monkeypatch, tmp_path):
    from modules.gemini_model_router import GeminiModelRouter

    setup_fast_retry(monkeypatch, create_retries=0, poll_retries=0)

    class Interactions:
        def __init__(self):
            self.create_calls = 0
            self.get_calls = 0
            self.recover_polling = False

        def create(self, **kwargs):
            self.create_calls += 1
            assert kwargs["model"] == "gemini-primary"
            return FakeInteraction(ident="same-job-id", status="in_progress", output_text=None)

        def get(self, id):
            self.get_calls += 1
            assert id == "same-job-id"
            if not self.recover_polling:
                raise OverloadError()
            return FakeInteraction(status="completed")

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    client = Client()
    router = GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )
    checkpoint = tmp_path / "critic.interaction.json"
    request = (
        client,
        "gemini-primary",
        [{"type": "text", "text": "critique"}],
        ResultSchema,
    )

    with pytest.raises(ga._GeminiBackgroundJobPending, match="same job"):
        ga._background_json(
            *request,
            operation="Gemini final critique",
            model_router=router,
            checkpoint_path=checkpoint,
        )

    saved = __import__("json").loads(checkpoint.read_text(encoding="utf-8"))
    assert saved["interaction_id"] == "same-job-id"
    assert saved["model_name"] == "gemini-primary"
    assert client.interactions.create_calls == 1

    client.interactions.recover_polling = True
    result = ga._background_json(
        *request,
        operation="Gemini final critique",
        model_router=router,
        checkpoint_path=checkpoint,
    )

    assert result.segments == []
    assert client.interactions.create_calls == 1
    assert client.interactions.get_calls == 2
    assert not checkpoint.exists()


def test_completed_background_job_clears_checkpoint_even_when_json_is_invalid(monkeypatch, tmp_path):
    from pydantic import ValidationError

    setup_fast_retry(monkeypatch, create_retries=0, poll_retries=0)

    class Interactions:
        def create(self, **kwargs):
            return FakeInteraction(ident="completed-invalid-job", status="in_progress", output_text=None)

        def get(self, id):
            assert id == "completed-invalid-job"
            return FakeInteraction(status="completed", output_text="not-json")

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    checkpoint = tmp_path / "invalid-result.interaction.json"
    with pytest.raises(ValidationError):
        ga._background_json(
            Client(),
            "gemini-primary",
            [{"type": "text", "text": "critique"}],
            ResultSchema,
            operation="Gemini final critique",
            checkpoint_path=checkpoint,
        )

    assert not checkpoint.exists()


def test_background_poll_timeout_retries_same_interaction_id(monkeypatch, tmp_path):
    setup_fast_retry(monkeypatch, create_retries=0, poll_retries=1)

    class Interactions:
        def __init__(self):
            self.create_calls = 0
            self.get_calls = 0

        def create(self, **kwargs):
            self.create_calls += 1
            return FakeInteraction(ident="poll-timeout-job", status="in_progress", output_text=None)

        def get(self, id):
            assert id == "poll-timeout-job"
            self.get_calls += 1
            if self.get_calls == 1:
                raise TimeoutError("Request timed out. This is a client-side timeout.")
            return FakeInteraction(status="completed")

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    class Router:
        def models_for_request(self, requested_model):
            return [requested_model]
        def is_failover_error(self, exc):
            return ga.is_model_failover_error(exc)
        def record_success(self, model, operation):
            self.success = model

    client = Client()
    checkpoint = tmp_path / "rank.interaction.json"
    result = ga._background_json(
        client,
        "gemini-primary",
        [{"type": "text", "text": "rank"}],
        ResultSchema,
        operation="Gemini candidate ranking",
        model_router=Router(),
        checkpoint_path=checkpoint,
    )

    assert result.segments == []
    assert client.interactions.create_calls == 1
    assert client.interactions.get_calls == 2
    assert not checkpoint.exists()


def test_background_create_timeout_does_not_duplicate_or_switch_models(monkeypatch, tmp_path):
    from modules.gemini_model_router import GeminiModelRouter

    setup_fast_retry(monkeypatch, create_retries=2)

    class Interactions:
        def __init__(self):
            self.created_models = []

        def create(self, **kwargs):
            self.created_models.append(kwargs["model"])
            raise TimeoutError(
                "Request timed out. This is a client-side timeout. "
                "The request may have been accepted by the server."
            )

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    client = Client()
    router = GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )

    with pytest.raises(RuntimeError, match="could not start on gemini-primary"):
        ga._background_json(
            client,
            "gemini-primary",
            [{"type": "text", "text": "rank"}],
            ResultSchema,
            operation="Gemini candidate ranking",
            model_router=router,
            checkpoint_path=tmp_path / "ranking.interaction.json",
        )

    # A client-side timeout provides no interaction ID to checkpoint. Do not
    # silently create an additional paid background job on another model.
    assert client.interactions.created_models == ["gemini-primary"]

def test_background_final_critique_truncates_overlong_decision_reason(monkeypatch):
    from modules.gemini_analyzer import FinalAnalysis

    long_reason = "Selected 4 distinct, narratively complete moments. " + ("Additional context. " * 30)
    output_text = (
        '{"segments": [], "source_decision": "KEEP", "decision_reason": "'
        + long_reason
        + '"}'
    )

    class Interactions:
        def create(self, **kwargs):
            return FakeInteraction(ident="long-reason-job", status="in_progress", output_text=None)

        def get(self, id):
            assert id == "long-reason-job"
            return FakeInteraction(status="completed", output_text=output_text)

    class Client:
        def __init__(self):
            self.interactions = Interactions()

    result = ga._background_json(
        Client(),
        "gemini-3.8-flash",
        [{"type": "text", "text": "final critique"}],
        FinalAnalysis,
        operation="Gemini final critique",
    )

    assert isinstance(result, FinalAnalysis)
    assert len(result.decision_reason) == 400
    assert result.decision_reason.endswith("...")

