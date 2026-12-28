"""Safe, resumable Gemini model routing for transient provider overloads."""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from .observability import log_event


def _status_code(exc: Exception) -> int | None:
    for obj in (exc, getattr(exc, "response", None)):
        if obj is None:
            continue
        for name in ("status_code", "status", "code"):
            value = getattr(obj, name, None)
            try:
                code = int(value)
            except (TypeError, ValueError):
                continue
            if code in {400, 401, 403, 404, 408, 409, 429, 500, 502, 503, 504}:
                return code
    match = re.search(r"\b(400|401|403|404|408|409|429|500|502|503|504)\b", str(exc))
    return int(match.group(1)) if match else None


def is_model_failover_error(exc: Exception) -> bool:
    """Return True only when another model can reasonably solve this failure.

    5xx errors are service/model availability failures. A 429 is routed only
    when the provider explicitly describes a request/token rate limit; account
    billing, spend caps, daily quotas, and generic quota exhaustion are not
    fixed by selecting another model. Model-specific 400/404 responses can
    skip a model, but generic authentication/request errors cannot.
    """
    code = _status_code(exc)
    message = str(exc).casefold()

    if code in {408, 500, 502, 503, 504}:
        return True

    if code == 429:
        global_limit_markers = (
            "per day", "per_day", "perday", "daily", "daily limit", "daily quota",
            "spend cap", "billing", "prepay", "pre-paid", "payment",
            "insufficient funds", "project daily quota", "account quota",
        )
        if any(marker in message for marker in global_limit_markers):
            return False
        rate_limit_markers = (
            "high demand", "temporarily overloaded", "rate limit",
            "rate-limit", "too many requests", "requests per minute",
            "tokens per minute", "requests_per_minute", "tokens_per_minute",
            "quota exceeded for quota metric", "quota exceeded for metric",
            "per_minute", "perminute", "per minute", "per_second", "persecond",
            "per second", "rpm", "tpm",
        )
        return any(marker in message for marker in rate_limit_markers)

    if code in {400, 404}:
        if "background" in message and any(
            marker in message for marker in ("not supported", "unsupported", "invalid")
        ):
            return False
        model_markers = (
            "model not found", "unknown model", "no such model",
            "model does not exist", "model is not available",
            "model not available", "model is not supported",
        )
        # Google SDK messages commonly include the model ID between the words
        # "model" and "not found" (for example, "Model 'x' not found").
        return any(marker in message for marker in model_markers) or (
            "model" in message and "not found" in message
        )

    if code == 403:
        # Skip only explicit per-model tier/access restrictions. A generic
        # invalid key or project permission failure must remain visible.
        tier_markers = (
            "not available in your tier", "not available on your tier",
            "requires a paid tier", "paid api tier", "free tier does not support",
            "not accessible in this tier", "not authorized to use this model",
        )
        return "model" in message and any(marker in message for marker in tier_markers)

    return False


def _is_ambiguous_transient(exc: Exception) -> bool:
    """Transient transport failures are retried on the same model only.

    In particular, a synchronous request timeout may have been accepted by
    the server, so switching models after it can duplicate billable work.
    """
    message = str(exc).casefold()
    return any(
        token in message
        for token in (
            "timed out", "timeout", "deadline exceeded",
            "connection reset", "connection aborted", "connection error",
            "temporarily unavailable",
        )
    )


def _retry_delay(exc: Exception, attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is not None:
            try:
                return min(30.0, max(0.0, float(raw)))
            except (TypeError, ValueError):
                pass
    base = max(0.0, float(os.getenv("GEMINI_FAILOVER_BASE_SECONDS", "2.0")))
    return min(30.0, base * (2 ** max(0, attempt)) + random.uniform(0.0, 0.25))


def parse_model_list(value: str | tuple[str, ...] | list[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    values = value.split(",") if isinstance(value, str) else value
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        name = str(raw or "").strip()
        if name and name not in seen:
            result.append(name)
            seen.add(name)
    return tuple(result)


class GeminiModelRouter:
    """Routes a single analysis job through verified model IDs.

    The last successfully used model is checkpointed locally (model name only).
    Models that fail with a confirmed overload are skipped for the remainder of
    this router instance. A later resumed run starts with the last successful
    model and may retry previously overloaded models.
    """

    def __init__(
        self,
        *,
        primary_model: str,
        fallback_models: tuple[str, ...] | list[str] = (),
        state_path: str | Path | None = None,
        progress_callback: Callable[[str, float], None] | None = None,
    ) -> None:
        self.primary_model = str(primary_model or "").strip()
        self.fallback_models = parse_model_list(fallback_models)
        self.state_path = Path(state_path) if state_path else None
        self.progress_callback = progress_callback
        self.active_model = self.primary_model
        self.failed_models: set[str] = set()
        self._load_state()

    @staticmethod
    def is_failover_error(exc: Exception) -> bool:
        return is_model_failover_error(exc)

    def models_for_request(self, requested_model: str | None = None) -> list[str]:
        requested = str(requested_model or self.primary_model).strip()
        ordered = [self.active_model or requested, *self.fallback_models, requested]
        result: list[str] = []
        seen: set[str] = set()
        for model in ordered:
            model = str(model or "").strip()
            if model and model not in seen and model not in self.failed_models:
                result.append(model)
                seen.add(model)
        return result

    def _emit(self, message: str, fraction: float = 0.35) -> None:
        if self.progress_callback is None:
            return
        try:
            self.progress_callback(message, fraction)
        except Exception:
            pass

    def record_failure(self, model: str, exc: Exception, *, operation: str) -> None:
        self.failed_models.add(model)
        next_models = self.models_for_request()
        next_model = next_models[0] if next_models else None
        log_event(
            "gemini_model_failover",
            operation=operation,
            failed_model=model,
            next_model=next_model,
            status_code=_status_code(exc),
            error_type=type(exc).__name__,
            error=str(exc)[:400],
        )
        if next_model:
            self._emit(
                f"{operation}: {model} is unavailable ({_status_code(exc) or 'model error'}); "
                f"switching to fallback {next_model} without restarting the analysis…"
            )

    def reset_failed_models(self) -> None:
        """Allow another optional pipeline stage to retry after a fail-soft stage."""
        self.failed_models.clear()

    def record_success(self, model: str, *, operation: str) -> None:
        previous = self.active_model
        self.active_model = model
        self._save_state()
        log_event(
            "gemini_model_selected",
            operation=operation,
            model=model,
            changed=(previous != model),
        )
        if previous != model:
            self._emit(f"{operation}: continuing with {model}.", 0.36)

    def _load_state(self) -> None:
        if self.state_path is None or not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if data.get("primary_model") != self.primary_model:
                return
            model = str(data.get("last_successful_model") or "").strip()
            if model and model in {self.primary_model, *self.fallback_models}:
                self.active_model = model
        except (OSError, ValueError, TypeError):
            return

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_name(f"{self.state_path.stem}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(
                    {
                        "primary_model": self.primary_model,
                        "last_successful_model": self.active_model,
                        "updated_at": time.time(),
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            temporary.replace(self.state_path)
        finally:
            temporary.unlink(missing_ok=True)

    def execute(
        self,
        *,
        operation: str,
        request: Callable[[str], Any],
        retries: int = 2,
        progress_callback: Callable[[str, float], None] | None = None,
        requested_model: str | None = None,
        allow_timeout_failover: bool = False,
    ) -> Any:
        """Run one synchronous model request with bounded retry + failover."""
        models = self.models_for_request(requested_model)
        failures: list[str] = []
        callback = progress_callback or self.progress_callback

        def emit(message: str) -> None:
            if callback is not None:
                try:
                    callback(message, 0.36)
                except Exception:
                    pass

        for model in models:
            for attempt in range(max(0, int(retries)) + 1):
                try:
                    result = request(model)
                except Exception as exc:
                    code = _status_code(exc)
                    failover_error = is_model_failover_error(exc)
                    ambiguous_transient = _is_ambiguous_transient(exc)
                    if failover_error and code not in {400, 403, 404} and attempt < max(0, int(retries)):
                        delay = _retry_delay(exc, attempt)
                        emit(
                            f"{operation}: {model} returned HTTP {code or 'model unavailable'}; "
                            f"retrying in {delay:.1f}s ({attempt + 2}/{retries + 1})…"
                        )
                        time.sleep(delay)
                        continue
                    if ambiguous_transient and attempt < max(0, int(retries)):
                        delay = _retry_delay(exc, attempt)
                        emit(
                            f"{operation}: request to {model} timed out; retrying the same request "
                            f"in {delay:.1f}s before considering a model switch…"
                        )
                        time.sleep(delay)
                        continue
                    if ambiguous_transient and allow_timeout_failover:
                        self.record_failure(model, exc, operation=operation)
                        failures.append(
                            f"{model}: client-side timeout after {attempt + 1} attempt(s) — {str(exc)[:220]}"
                        )
                        log_event(
                            "gemini_timeout_failover",
                            operation=operation,
                            failed_model=model,
                            next_model=self.models_for_request()[0] if self.models_for_request() else None,
                            attempts=attempt + 1,
                            warning="The timed-out synchronous generation may still finish server-side.",
                        )
                        break
                    if failover_error:
                        self.record_failure(model, exc, operation=operation)
                        failures.append(f"{model}: HTTP {code or 'unavailable'} — {str(exc)[:220]}")
                        break
                    raise RuntimeError(f"{operation} failed on {model}: {exc}") from exc
                else:
                    self.record_success(model, operation=operation)
                    return result

        details = "; ".join(failures) or "no eligible fallback models remain"
        raise RuntimeError(
            f"{operation} failed on every configured Gemini model. "
            f"Completed stages and checkpoints were preserved. Model failures: {details}"
        )
