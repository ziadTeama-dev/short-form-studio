# Gemini final critique HTTP 503 — implementation report

## Root cause

The default final-critique workflow starts a Gemini Interactions API background job. The synchronous helper `_call_json()` already had transient-error retry logic, but the background helper `_background_json()` called `client.interactions.create()` and `client.interactions.get()` without retrying temporary HTTP 503 responses. As a result, an overload response during job creation could immediately abort final critique.

## Implemented fix

- Bounded exponential-backoff retries for explicit HTTP 429, 500, 502, 503, and 504 while starting a background job.
- Bounded retries for temporary errors while polling the existing interaction ID; retries do not start duplicate jobs.
- No retry for deterministic HTTP 400 requests/schema failures.
- No automatic retry for ambiguous connection timeouts during job creation, because the server may have accepted the job and lost only the response.
- Progress feedback reports the temporary status and retry delay.
- If the retry budget is exhausted, the exception says the critique could not start, includes the HTTP status, and advises retrying later. Clips are not auto-approved without the final critique.
- Environment settings `GEMINI_BACKGROUND_START_RETRIES` and `GEMINI_BACKGROUND_POLL_RETRIES`, default `2` each.

## Tests executed

- `pytest -q tests/test_gemini_background_retry.py tests/test_gemini_timeout.py tests/test_gemini_prompt_format.py`: **9 passed**.
- `pytest -q tests/test_pipeline.py tests/test_creator_brief_and_discovery.py tests/test_analysis_cache.py`: **43 passed**.
- `python -m compileall -q config.py modules/gemini_analyzer.py tests/test_gemini_background_retry.py`: passed.

These are targeted regression/integration groups, not a claim that the entire repository test suite was run in one invocation.
