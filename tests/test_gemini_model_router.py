"""Regression tests for safe Gemini model routing and failover."""
import json

import pytest

from modules import gemini_model_router as gmr


class HttpError(RuntimeError):
    def __init__(self, status_code, message):
        super().__init__(message)
        self.status_code = status_code


def fast_router(monkeypatch):
    monkeypatch.setattr(gmr, "_retry_delay", lambda _exc, _attempt: 0.0)
    monkeypatch.setattr(gmr.time, "sleep", lambda _seconds: None)


def test_parse_model_list_strips_and_deduplicates():
    assert gmr.parse_model_list(" gemini-a,gemini-b,gemini-a,, gemini-c ") == (
        "gemini-a", "gemini-b", "gemini-c",
    )


def test_503_retries_primary_then_fails_over_to_next_model(monkeypatch):
    fast_router(monkeypatch)
    router = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback-1", "gemini-fallback-2"],
    )
    calls = []

    def request(model):
        calls.append(model)
        if model == "gemini-primary":
            raise HttpError(503, "The model is currently experiencing high demand")
        return {"model": model}

    result = router.execute(operation="ranking", request=request, retries=1)

    assert result == {"model": "gemini-fallback-1"}
    assert calls == ["gemini-primary", "gemini-primary", "gemini-fallback-1"]
    assert router.active_model == "gemini-fallback-1"


def test_model_specific_rate_limit_429_can_fail_over(monkeypatch):
    fast_router(monkeypatch)
    router = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )
    calls = []

    def request(model):
        calls.append(model)
        if model == "gemini-primary":
            raise HttpError(429, "RESOURCE_EXHAUSTED: requests per minute per model")
        return model

    result = router.execute(operation="ranking", request=request, retries=0)
    assert result == "gemini-fallback"
    assert calls == ["gemini-primary", "gemini-fallback"]


def test_daily_quota_429_does_not_switch_models():
    router = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )
    calls = []

    def request(model):
        calls.append(model)
        raise HttpError(429, "Quota exceeded for requests per day")

    with pytest.raises(RuntimeError, match="failed on gemini-primary"):
        router.execute(operation="ranking", request=request, retries=2)

    assert calls == ["gemini-primary"]


def test_model_not_found_skips_model_without_retries(monkeypatch):
    fast_router(monkeypatch)
    router = gmr.GeminiModelRouter(
        primary_model="gemini-missing",
        fallback_models=["gemini-working"],
    )
    calls = []

    def request(model):
        calls.append(model)
        if model == "gemini-missing":
            raise HttpError(404, "Model 'gemini-missing' not found")
        return model

    result = router.execute(operation="ranking", request=request, retries=3)
    assert result == "gemini-working"
    assert calls == ["gemini-missing", "gemini-working"]


def test_authentication_error_does_not_fail_over():
    router = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )
    calls = []

    def request(model):
        calls.append(model)
        raise HttpError(403, "API key permission denied")

    with pytest.raises(RuntimeError, match="failed on gemini-primary"):
        router.execute(operation="ranking", request=request, retries=2)

    assert calls == ["gemini-primary"]


def test_ambiguous_timeout_retries_same_model_only(monkeypatch):
    fast_router(monkeypatch)
    router = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )
    calls = []

    def request(model):
        calls.append(model)
        raise TimeoutError("Request timed out")

    with pytest.raises(RuntimeError, match="failed on gemini-primary"):
        router.execute(operation="ranking", request=request, retries=1)

    assert calls == ["gemini-primary", "gemini-primary"]


def test_last_successful_model_is_persisted_without_credentials(tmp_path):
    state_path = tmp_path / "model-route.json"
    router = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
        state_path=state_path,
    )
    router.record_success("gemini-fallback", operation="ranking")

    saved = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved["last_successful_model"] == "gemini-fallback"
    assert "api_key" not in saved
    assert "token" not in saved

    resumed = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
        state_path=state_path,
    )
    assert resumed.active_model == "gemini-fallback"


def test_status_parser_reads_status_from_message():
    assert gmr._status_code(HttpError(503, "service unavailable")) == 503


def test_fail_soft_optional_stage_can_reset_failed_model_circuit_breakers(monkeypatch):
    fast_router(monkeypatch)
    router = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )
    router.record_failure(
        "gemini-primary",
        HttpError(503, "The model is currently experiencing high demand"),
        operation="optional Agentic Video review",
    )
    router.record_failure(
        "gemini-fallback",
        HttpError(503, "The model is currently experiencing high demand"),
        operation="optional Agentic Video review",
    )

    assert router.models_for_request() == []

    router.reset_failed_models()

    assert router.models_for_request() == ["gemini-primary", "gemini-fallback"]


def test_daily_quota_error_with_api_metric_name_does_not_fail_over():
    exc = HttpError(
        429,
        "Quota exceeded for quota metric 'GenerateContentRequestsPerDayPerProjectPerModel'",
    )
    assert not gmr.is_model_failover_error(exc)


def test_explicit_paid_tier_model_restriction_can_skip_that_model(monkeypatch):
    fast_router(monkeypatch)
    router = gmr.GeminiModelRouter(
        primary_model="gemini-premium",
        fallback_models=["gemini-free-fallback"],
    )
    calls = []

    def request(model):
        calls.append(model)
        if model == "gemini-premium":
            raise HttpError(403, "Model is not available in your tier; requires a paid tier")
        return model

    assert router.execute(operation="ranking", request=request, retries=2) == "gemini-free-fallback"
    assert calls == ["gemini-premium", "gemini-free-fallback"]


def test_sync_request_timeout_retries_same_model_then_fails_over(monkeypatch):
    fast_router(monkeypatch)
    router = gmr.GeminiModelRouter(
        primary_model="gemini-primary",
        fallback_models=["gemini-fallback"],
    )
    calls = []

    def request(model):
        calls.append(model)
        if model == "gemini-primary":
            raise TimeoutError(
                "Request timed out. This is a client-side timeout. "
                "You can increase the timeout by setting the timeout argument."
            )
        return model

    assert router.execute(
        operation="Gemini candidate ranking",
        request=request,
        retries=1,
        allow_timeout_failover=True,
    ) == "gemini-fallback"
    assert calls == ["gemini-primary", "gemini-primary", "gemini-fallback"]


def test_http_408_is_a_retryable_failover_error():
    assert gmr.is_model_failover_error(HttpError(408, "Request Timeout"))
