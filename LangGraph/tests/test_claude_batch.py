from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from content_batch_graph.domain.claude_batch import (
    build_requests,
    estimate_cost,
    ledger_rows,
    parse_result,
    parse_results,
    select_items,
)

ROLE = {"persona": "Native {language} reader.", "categories": ["typo", "grammar"]}
ITEMS = [
    ("Éfeso1ASND", "reflexion", "data.fil.d.0.reflexion", "Ang pag-ibig."),
    ("Éfeso1ASND", "oracion", "data.fil.d.0.oracion", "Amen."),
]


def _result(text: str, stop_reason: str = "end_turn", kind: str = "succeeded"):
    message = SimpleNamespace(
        stop_reason=stop_reason,
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    return SimpleNamespace(
        custom_id="r0", result=SimpleNamespace(type=kind, message=message)
    )


def test_build_requests_sets_low_effort_schema_and_safe_ids():
    requests = build_requests(ITEMS, ROLE, "Filipino", "claude-sonnet-5-6")

    ids = [r["custom_id"] for r in requests]
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    assert len(set(ids)) == 2
    params = requests[0]["params"]
    assert params["system"] == [
        {
            "type": "text",
            "text": "Native Filipino reader.",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert params["output_config"]["effort"] == "low"
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert "Ang pag-ibig." in params["messages"][0]["content"]
    assert "tool_choice" not in params and "thinking" not in params


def test_parse_result_keeps_only_quotes_present_in_the_text():
    body = (
        '{"findings": ['
        '{"quoted_text": "pag-ibig", "issue": "x", "proposed_text": "", '
        '"category": "typo"},'
        '{"quoted_text": "not there", "issue": "x", "proposed_text": "y", '
        '"category": "grammar"}]}'
    )

    row = parse_result(_result(body), ITEMS[0], ROLE)

    assert [f["quoted_text"] for f in row["findings"]] == ["pag-ibig"]
    assert [f["quoted_text"] for f in row["rejected"]] == ["not there"]
    assert row["error"] is None


@pytest.mark.parametrize(
    "result",
    [
        _result("{}", kind="errored"),
        _result('{"findings": []}', stop_reason="max_tokens"),
        _result("not json"),
    ],
)
def test_parse_result_reports_failures_instead_of_a_clean_pass(result):
    row = parse_result(result, ITEMS[0], ROLE)

    assert row["error"]
    assert row["findings"] == []


def test_select_items_filters_and_rejects_unknown_keys():
    assert select_items(ITEMS, [("Éfeso1ASND", "oracion")]) == [ITEMS[1]]
    assert select_items(ITEMS, None) == ITEMS
    with pytest.raises(ValueError):
        select_items(ITEMS, [("missing", "oracion")])


def test_estimate_cost_grows_with_requests_and_is_zero_for_none():
    requests = build_requests(ITEMS, ROLE, "Filipino", "claude-sonnet-5-6")

    assert estimate_cost([]) == 0
    assert 0 < estimate_cost(requests[:1]) < estimate_cost(requests)


def test_estimate_cost_counts_the_system_prompt_text():
    long_role = {**ROLE, "persona": "x" * 100_000}
    short = build_requests(ITEMS, ROLE, "Filipino", "claude-sonnet-5-6")
    long = build_requests(ITEMS, long_role, "Filipino", "claude-sonnet-5-6")

    assert estimate_cost(long) > estimate_cost(short) + 0.01


@pytest.mark.parametrize("written, read", [(900, 0), (0, 900), (None, None)])
def test_parse_result_records_cache_usage(written, read):
    result = _result('{"findings": []}')
    result.result.message.usage.cache_creation_input_tokens = written
    result.result.message.usage.cache_read_input_tokens = read

    row = parse_result(result, ITEMS[0], ROLE)

    assert row["cache_write_tokens"] == (written or 0)
    assert row["cache_read_tokens"] == (read or 0)


def _row(findings, error=None, entry_id="Éfeso1ASND"):
    return {
        "entry_id": entry_id,
        "field": "oracion",
        "findings": findings,
        "rejected": [],
        "error": error,
    }


FINDING = {
    "quoted_text": "a",
    "issue": "why",
    "proposed_text": "b",
    "category": "typo",
}


def test_ledger_rows_keeps_one_pending_row_per_finding_including_duplicates():
    rows = ledger_rows([_row([FINDING, FINDING]), _row([])], "run1", "2026-01-02")

    assert len(rows) == 2
    assert rows[0] == {
        "entry_id": "Éfeso1ASND",
        "field": "oracion",
        "quoted_text": "a",
        "category": "typo",
        "replacement_text": "b",
        "reason": "why",
        "run": "run1",
        "reviewed_at": "2026-01-02",
        "disposition": "pending",
    }


def test_ledger_rows_refuses_results_with_failed_requests():
    with pytest.raises(ValueError, match="Éfeso1ASND"):
        ledger_rows([_row([], error="errored")], "run1", "2026-01-02")


def _results(items):
    """A clean result for each item, under the id it was submitted with."""
    results = []
    for request in build_requests(items, ROLE, "Filipino", "claude-sonnet-5-6"):
        result = _result('{"findings": []}')
        result.custom_id = request["custom_id"]
        results.append(result)
    return results


def test_parse_results_matches_by_custom_id_not_by_order():
    rows = parse_results(_results(ITEMS)[::-1], ITEMS, ROLE)

    assert [r["field"] for r in rows] == ["oracion", "reflexion"]


@pytest.mark.parametrize(
    "items",
    [
        ITEMS[:1],
        [ITEMS[0], ITEMS[0]],
        [ITEMS[1], ITEMS[0]],
        [ITEMS[0], (*ITEMS[1][:3], "Amen, edited.")],
        [ITEMS[0], ("Otro1ASND", *ITEMS[1][1:])],
    ],
    ids=["missing", "duplicated", "reordered", "text_edited", "other_entry"],
)
def test_parse_results_rejects_items_that_differ_from_the_submitted_ones(items):
    with pytest.raises(ValueError):
        parse_results(_results(ITEMS), items, ROLE)
