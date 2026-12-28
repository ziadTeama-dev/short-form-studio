# Gemini overload handling and multi-model failover

Gemini HTTP 503 indicates temporary service/model unavailability, often described as
"the model is currently experiencing high demand". This project handles that
without restarting the video-analysis pipeline.

## Default model order

The default primary model remains the value of `GEMINI_MODEL` (currently
`gemini-3.8-flash`). When a request receives a confirmed model/service
availability failure, the router:

1. Retries the same model with bounded exponential backoff and jitter.
2. Tries the configured fallback models in order.
3. Remembers the last successful model for this source-analysis job and uses it
   for later Gemini stages in the same job.

Default fallbacks:

- `gemini-helium`
- `gemini-3.5-flash-lite`

Optional additional fallbacks can be configured using
`GEMINI_EXTRA_FALLBACK_MODELS`. Gemini 4 Neon and Carbon are not enabled by
default because they require a Paid API tier. Model IDs and API access may vary
by account; a model-specific 400/404 "model not found"/"unsupported" response
skips that model and tries the next configured one.

## What triggers failover

- HTTP 408, 500, 502, 503, and 504: retry the current model, then move to the next.
- Synchronous client-side timeouts: retry the same model first, then switch to a fallback when configured. The timed-out generation may still finish server-side, so duplicate token usage is possible.
- Background interaction creation does not automatically retry an ambiguous client-side timeout because the server may have accepted the job without returning its interaction ID. The accepted-job checkpoint protects retries after an ID is received; polling a known ID safely retries transient network errors.
- HTTP 429: fail over only when the error clearly identifies request/token
  rate limiting or temporary high demand. Daily quota, billing, spending-limit,
  and ambiguous quota errors do not trigger model switching because choosing a
  different model may not fix a project/account-level limit.
- Model-specific 400/404 errors such as "model not found", and explicit
  403 model-tier restrictions: skip that model immediately.
- Generic authentication/project-permission 403s, malformed requests, schema
  errors, and other deterministic failures are surfaced rather than hidden.
- Ambiguous synchronous connection timeouts retry the same model only; they
  do not automatically create an equivalent request on another model.

## Background job safety and resuming

Ranking and final critique use background Interactions when enabled. SDK-level
automatic retries are restricted to one attempt for this client while background
POSTs are active, preventing transparent duplicate job creation. The app stores
the accepted interaction ID, model ID, and operation in a small local checkpoint file. If polling temporarily fails, the next run resumes polling
that same interaction instead of creating another paid job or switching
models while the original job may still be running. After a confirmed terminal
failure, the checkpoint is removed and a fallback model may be attempted.

Successful ranking and final-critique stages are already cached independently.
If all models are unavailable, completed stage caches and the active interaction
checkpoint remain available. YouTube source MP4s are also cached locally under
`temp/cache/youtube_sources/` so a later retry can reuse the same validated file
instead of downloading it again. This cache keeps entries for up to 14 days and
is capped at 8 GB; old/invalid entries are removed automatically. This source
cache applies to YouTube URLs, not user-uploaded files.

## Configuration

In the local `.env` file:

```dotenv
GEMINI_MODEL=gemini-3.8-flash
GEMINI_FALLBACK_MODELS=gemini-helium,gemini-3.5-flash-lite
GEMINI_EXTRA_FALLBACK_MODELS=
GEMINI_FAILOVER_BASE_SECONDS=2.0
GEMINI_TIMEOUT=120
GEMINI_RANK_TIMEOUT=900
GEMINI_HTTP_RETRY_ATTEMPTS=5
GEMINI_BACKGROUND_START_RETRIES=2
GEMINI_BACKGROUND_POLL_RETRIES=2
AI_RANK_RETRIES=2
AI_CRITIC_RETRIES=2
```

The ordered lists are comma-separated. `GEMINI_RANK_TIMEOUT` is the client-side
deadline in seconds for ranking requests (default 900). `GEMINI_HTTP_RETRY_ATTEMPTS`
controls bounded SDK retries for synchronous requests. While background
interactions are enabled, SDK retries for job-creation POSTs are kept to one
attempt to avoid silently creating duplicate jobs; the app handles confirmed
HTTP retries and resumes polling using the saved interaction ID. Restart
Streamlit after editing `.env`.

## Important limits

Failover improves resilience; it cannot guarantee Gemini availability or
bypass account quotas, billing limits, permission restrictions, or model
access policies. The default IDs are selected from Google's current stable
model documentation, but this code does not validate your private API project's
model access until a real request is made. A successful fallback is logged by
operation and model ID; API keys and request contents are never stored in the
model-router state file.
