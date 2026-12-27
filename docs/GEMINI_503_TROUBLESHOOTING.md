# Troubleshooting Gemini final-critique HTTP 503

`503 service_unavailable` with a message such as “the model is currently experiencing high demand” is a temporary server-side availability/overload response. It does not by itself mean the API key is invalid or the source video is bad.

## What this project does

- Retriable explicit HTTP `429`, `500`, `502`, `503`, and `504` errors during background critique job creation are retried up to `GEMINI_BACKGROUND_START_RETRIES` additional times (default `2`) with exponential backoff.
- The same response codes during polling are retried up to `GEMINI_BACKGROUND_POLL_RETRIES` additional times (default `2`) without creating another job.
- HTTP `400` / schema or request validation errors are not retried because repeating the same request will not fix them.
- Background job-creation connection timeouts are not retried automatically because the server might have accepted the request even though the client did not receive its response.
- If the overload persists after the retry budget, the app reports that the critique could not start and recommends retrying later. It does not silently approve clips without final critique.

## Configuration

In `.env`, the optional settings are:

```dotenv
GEMINI_BACKGROUND_START_RETRIES=2
GEMINI_BACKGROUND_POLL_RETRIES=2
AI_CRITIC_RETRIES=2
```

The first two settings apply to the default background critique path. `AI_CRITIC_RETRIES` applies when the app uses synchronous final critique (for example, if background execution is unsupported). A value of `0` disables that retry class. Restart Streamlit after changing `.env`.

## If 503 continues

Retry the job after a short interval. If overload persists, use a model already enabled for your Gemini API project by changing `GEMINI_MODEL` in `.env`, then restart the app. Do not paste your API key into logs, screenshots, or support requests. A model fallback is not automatically selected by this patch, because model access, availability, and quality can differ by account.
