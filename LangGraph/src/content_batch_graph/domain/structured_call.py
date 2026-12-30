"""
A shared retry wrapper around invoking a structured-output LangChain chain,
used by every domain module that calls .with_structured_output() (flag.py,
critic.py, drift.py) — one call site owning this logic, not three copies that
could drift apart.

Structured-output enforcement across providers has been observed intermittently
failing on an otherwise well-formed request, in ways get_model()'s max_retries
(which only covers the underlying SDK's retryable errors, e.g. a 429) never
catches:

- Groq's gpt-oss models: a 400 openai.BadRequestError with code
  json_validate_failed (the model's JSON violates its own declared schema) or
  output_parse_failed (the model's raw text isn't valid JSON at all) —
  confirmed against real content on 2026-08-27.
- Local Ollama models (confirmed with gemma4:26b on 2026-08-27, live validation
  run against the 2027 ES devotional file): langchain_core.exceptions.
  OutputParserException, when the model's raw output can't be coerced into the
  declared schema at all. Unlike the Groq case this killed the whole worker
  process outright (run_live_validation.py's top-level catch-all stopped the
  run), since nothing upstream of chain.invoke() was retrying it.

Retrying the identical call is a real-world-confirmed fix for the Groq case
(15/15 clean calls after retries were added, was ~5-7/10 before); the same
treatment is extended here to OutputParserException on the same reasoning --
a single call retried once or twice is cheap, and a structured-output failure
on well-formed input is characteristic of provider-side flakiness, not a
scenario where retrying is expected to make things worse.
"""

from __future__ import annotations

from collections.abc import Callable

import openai
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable

from content_batch_graph.domain.cache_debug import log_ollama_cache_stats

_RETRYABLE_GROQ_ERROR_CODES = {"json_validate_failed", "output_parse_failed"}
_MAX_STRUCTURED_OUTPUT_RETRIES = 2


class UnusableResponseError(RuntimeError):
    """The model never returned a usable answer; this is not "no findings"."""


def invoke_structured[T](
    chain: Runnable,
    inputs: dict,
    find_problem: Callable[[T], str | None] | None = None,
) -> T:
    """
    Calls chain.invoke(inputs), retrying up to _MAX_STRUCTURED_OUTPUT_RETRIES
    times on a known-flaky structured-output failure (see module docstring).
    Any other exception propagates immediately, unretried.

    Expects the chain's model to have been bound with
    .with_structured_output(schema, include_raw=True) — chain.invoke() then
    returns {"raw": AIMessage, "parsed": schema, "parsing_error": ...}. Logs
    Ollama cache-hit visibility from "raw" (see cache_debug.py) as a side
    effect, then returns only "parsed" so every caller's contract is unchanged
    from before include_raw was added.

    An unparsable answer, or one find_problem() describes a defect in, is retried
    the same way and ends in UnusableResponseError.
    """
    attempt = 0
    while True:
        try:
            result = chain.invoke(inputs)
            raw_message = result["raw"]
            if raw_message.response_metadata:
                log_ollama_cache_stats(raw_message.response_metadata)
            parsed = result["parsed"]
            if parsed is None:
                problem = f"unparsable response: {result.get('parsing_error')}"
            else:
                problem = find_problem(parsed) if find_problem else None
            if problem is None:
                return parsed
            if attempt >= _MAX_STRUCTURED_OUTPUT_RETRIES:
                raise UnusableResponseError(problem)
            attempt += 1
        except openai.BadRequestError as e:
            # e.body is the error object's own contents directly (e.g.
            # {"message": ..., "code": "json_validate_failed", ...}) — confirmed
            # against real Groq 400 responses on 2026-08-27. It is NOT nested
            # under an "error" key the way the raw HTTP JSON body is.
            error_code = e.body.get("code") if isinstance(e.body, dict) else None
            if (
                error_code not in _RETRYABLE_GROQ_ERROR_CODES
                or attempt >= _MAX_STRUCTURED_OUTPUT_RETRIES
            ):
                raise
            attempt += 1
        except OutputParserException:
            if attempt >= _MAX_STRUCTURED_OUTPUT_RETRIES:
                raise
            attempt += 1
