"""
Request building, result parsing and cost estimate for reviewing a corpus with
Claude through the Message Batches API. No network calls here.
"""

from __future__ import annotations

import hashlib
import json

from anthropic import transform_schema
from pydantic import ValidationError

from content_batch_graph.domain.roles import Role, build_finding_schema
from content_batch_graph.domain.verify import verify_findings

# (entry_id, field, field_path, text), as run_live_validation.iter_entry_fields yields.
Item = tuple[str, str, str, str]

# Thinking counts toward max_tokens and cannot be turned off on Sonnet 5.6.
_MAX_TOKENS = 4000
# Sonnet 5.6 list price in USD per million tokens; batches cost half.
_INPUT_USD = 2.00
_OUTPUT_USD = 10.00
_BATCH_DISCOUNT = 0.5
# Assumptions for the pre-submit estimate only; collected rows record real usage.
_CHARS_PER_TOKEN = 3.5
_ASSUMED_OUTPUT_TOKENS = 600


def select_items(items: list[Item], keys: list[tuple[str, str]] | None) -> list[Item]:
    """The items named by (entry_id, field) keys, or all of them when keys is None."""
    if keys is None:
        return items
    wanted = set(keys)
    unknown = wanted - {(i[0], i[1]) for i in items}
    if unknown:
        raise ValueError(f"not in the corpus: {sorted(unknown)}")
    return [i for i in items if (i[0], i[1]) in wanted]


def _custom_id(n: int, item: Item) -> str:
    """Position plus a hash of what was sent, so results cannot be read against text
    that changed since. Only characters the API allows in a custom_id."""
    entry_id, field, _, text = item
    sent = "\0".join((entry_id, field, text))
    return f"r{n}-{hashlib.sha256(sent.encode()).hexdigest()[:16]}"


def build_requests(
    items: list[Item], role: Role, language: str, model: str
) -> list[dict]:
    """One batch request per item."""
    schema = transform_schema(build_finding_schema(role))
    persona = role["persona"].format(language=language)
    return [
        {
            "custom_id": _custom_id(n, item),
            "params": {
                "model": model,
                "max_tokens": _MAX_TOKENS,
                # Explicit breakpoint: the text to review differs per request.
                "system": [
                    {
                        "type": "text",
                        "text": persona,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "messages": [
                    {"role": "user", "content": f"Text to review:\n{item[3]}"}
                ],
                "output_config": {
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": schema},
                },
            },
        }
        for n, item in enumerate(items)
    ]


def parse_result(result, item: Item, role: Role) -> dict:
    """A row for one batch result. A failed or cut-off request carries an error, so it
    is never read as a clean pass."""
    entry_id, field, _, text = item
    row = {
        "entry_id": entry_id,
        "field": field,
        "findings": [],
        "rejected": [],
        "error": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_write_tokens": 0,
        "cache_read_tokens": 0,
    }
    if result.result.type != "succeeded":
        row["error"] = result.result.type
        return row
    message = result.result.message
    row["input_tokens"] = message.usage.input_tokens
    row["output_tokens"] = message.usage.output_tokens
    # input_tokens excludes cached tokens; the API may send these as null.
    usage = message.usage
    row["cache_write_tokens"] = getattr(usage, "cache_creation_input_tokens", None) or 0
    row["cache_read_tokens"] = getattr(usage, "cache_read_input_tokens", None) or 0
    if message.stop_reason != "end_turn":
        row["error"] = f"stop_reason={message.stop_reason}"
        return row
    body = next((b.text for b in message.content if b.type == "text"), "")
    try:
        parsed = build_finding_schema(role).model_validate(json.loads(body))
    except (json.JSONDecodeError, ValidationError) as e:
        row["error"] = f"unreadable response: {type(e).__name__}"
        return row
    findings = parsed.model_dump()["findings"]
    row["findings"], row["rejected"] = verify_findings(findings, text)
    return row


def parse_results(results, items: list[Item], role: Role) -> list[dict]:
    """A row per batch result. The results must cover the items exactly, one each."""
    results = list(results)
    by_id = {_custom_id(n, item): item for n, item in enumerate(items)}
    if sorted(r.custom_id for r in results) != sorted(by_id):
        raise ValueError(
            f"{len(results)} results do not match the {len(items)} items; "
            "the corpus, fields and --only file must be as they were at submit"
        )
    return [parse_result(r, by_id[r.custom_id], role) for r in results]


def ledger_rows(rows: list[dict], run: str, reviewed_at: str) -> list[dict]:
    """Findings-review ledger rows, one per finding, all awaiting a disposition."""
    failed = [f"{r['entry_id']}:{r['field']}" for r in rows if r["error"]]
    if failed:
        raise ValueError(f"requests that were not reviewed: {failed}")
    return [
        {
            "entry_id": r["entry_id"],
            "field": r["field"],
            "quoted_text": f["quoted_text"],
            "category": f["category"],
            "replacement_text": f["proposed_text"],
            "reason": f["issue"],
            "run": run,
            "reviewed_at": reviewed_at,
            "disposition": "pending",
        }
        for r in rows
        for f in r["findings"]
    ]


def estimate_cost(requests: list[dict]) -> float:
    """Estimated USD for a batch, from text length and an assumed output size."""
    input_chars = sum(
        len(r["params"]["system"][0]["text"])
        + len(r["params"]["messages"][0]["content"])
        + len(json.dumps(r["params"]["output_config"]))
        for r in requests
    )
    usd = (
        input_chars / _CHARS_PER_TOKEN * _INPUT_USD
        + len(requests) * _ASSUMED_OUTPUT_TOKENS * _OUTPUT_USD
    ) / 1_000_000
    return usd * _BATCH_DISCOUNT
