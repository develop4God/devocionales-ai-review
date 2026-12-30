"""
Tests for scripts/run_live_validation.py's pure logic: shard partitioning and
rate-limit error classification. Not covering main() itself -- that's an
integration entrypoint driving real graph.invoke() calls, exercised by the
manual live runs against real content, not by this unit suite.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import openai
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_live_validation
from run_live_validation import (
    apply_shard,
    auto_decide,
    classify_rate_limit_error,
    parse_retry_after_seconds,
)

from content_batch_graph import graph as graph_module
from content_batch_graph.domain import providers


def _fake_bad_request_error(code: str, message: str = "") -> openai.BadRequestError:
    import httpx

    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    response = httpx.Response(
        429, request=request, json={"code": code, "message": message}
    )
    return openai.BadRequestError(
        message=message, response=response, body={"code": code, "message": message}
    )


def _finding(category: str, is_valid: bool) -> dict:
    return {
        "quoted_text": "x",
        "issue": "y",
        "category": category,
        "is_valid": is_valid,
        "replacement_text": "z",
        "critic_reasoning": "because",
    }


def test_auto_decide_applies_valid_typo_findings():
    findings = [_finding("typo", True)]
    assert auto_decide(findings) == [0]


def test_auto_decide_excludes_grammar_even_when_valid():
    # 2026-08-27 audit: critic_pass's own proposed replacement can itself be wrong
    # or drop content unrelated to the claimed issue, undetected by any other
    # stage. grammar/awkward_phrasing are never auto-applied regardless of the
    # critic's is_valid verdict -- they must reach a human review pass instead.
    findings = [_finding("grammar", True)]
    assert auto_decide(findings) == []


def test_auto_decide_excludes_awkward_phrasing_even_when_valid():
    findings = [_finding("awkward_phrasing", True)]
    assert auto_decide(findings) == []


def test_auto_decide_excludes_invalid_typo():
    findings = [_finding("typo", False)]
    assert auto_decide(findings) == []


def test_auto_decide_mixed_categories_only_returns_valid_typo_indices():
    findings = [
        _finding("typo", True),  # 0: included
        _finding("grammar", True),  # 1: excluded (category)
        _finding("typo", False),  # 2: excluded (not valid)
        _finding("awkward_phrasing", True),  # 3: excluded (category)
        _finding("typo", True),  # 4: included
    ]
    assert auto_decide(findings) == [0, 4]


def test_apply_shard_none_returns_everything():
    items = [("a", "x"), ("b", "y"), ("c", "z")]
    assert apply_shard(items, None) == items


def test_apply_shard_partitions_deterministically():
    items = [(str(i), "f") for i in range(10)]
    shard1 = apply_shard(items, "1/3")
    shard2 = apply_shard(items, "2/3")
    shard3 = apply_shard(items, "3/3")

    # every item lands in exactly one shard
    combined = shard1 + shard2 + shard3
    assert sorted(combined) == sorted(items)
    assert len(combined) == len(items)
    assert not (set(shard1) & set(shard2))
    assert not (set(shard2) & set(shard3))


def test_apply_shard_rejects_out_of_range_index():
    items = [("a", "x")]
    with pytest.raises(ValueError, match="1 <= i <= N"):
        apply_shard(items, "3/2")
    with pytest.raises(ValueError, match="1 <= i <= N"):
        apply_shard(items, "0/2")


def test_apply_shard_membership_is_stable_as_items_are_completed():
    # Regression test: apply_shard must be called on the full, stable item list
    # (main()'s all_items) and only THEN filtered by what a shared ledger says is
    # done -- not the other way around. Sharding an already-filtered "pending"
    # list means a shard's membership shifts as items get done (by this worker or
    # any other worker sharing the same ledger), which is exactly how two workers
    # ended up both about to claim the same item in a real two-worker run on
    # 2026-08-27 (caught before either made an API call).
    all_items = [(str(i), "f") for i in range(20)]

    # Correct order: shard the full list, independent of what's been completed
    # elsewhere. Confirms it stays identical across two calls -- nothing about
    # ledger state can enter this computation.
    assert set(apply_shard(all_items, "1/2")) == set(apply_shard(all_items, "1/2"))

    # The bug this guards against: sharding an already-filtered ("pending") list
    # instead produces a DIFFERENT set once other items have been marked done --
    # demonstrating why apply_shard's docstring requires the full list as input,
    # not a ledger-filtered one.
    correct_shard = set(apply_shard(all_items, "1/2"))
    done_by_other_worker = {all_items[3], all_items[7], all_items[12]}
    remaining_after_other_worker = [
        item for item in all_items if item not in done_by_other_worker
    ]
    buggy_shard = set(apply_shard(remaining_after_other_worker, "1/2"))
    assert buggy_shard != correct_shard


def test_classify_rate_limit_error_per_minute():
    e = _fake_bad_request_error(
        "rate_limit_exceeded",
        "Rate limit reached ... on tokens per minute (TPM): ... try again in 2.5s.",
    )
    assert classify_rate_limit_error(e) == "per_minute"


def test_classify_rate_limit_error_daily_quota():
    e = _fake_bad_request_error(
        "rate_limit_exceeded",
        "Rate limit reached ... on tokens per day (TPD): Limit 200000, Used 199369.",
    )
    assert classify_rate_limit_error(e) == "daily_quota"


_REQUEST_TOO_LARGE_MSG = (
    "Request too large for model `qwen/qwen3.8-27b` in organization `org_x` service tier "
    "`on_demand` on output tokens per minute (OTPM): Limit 1000, Requested 1034. The "
    "request's expected output tokens exceed the enforced limit; reduce max_tokens"
)


def test_classify_rate_limit_error_request_too_large_is_its_own_kind():
    # Real Groq 429 body (2026-12-10): the request exceeds the per-minute cap, so it is
    # counted toward the skip streak instead of being treated as a "per_minute" burst.
    e = _fake_bad_request_error("rate_limit_exceeded", _REQUEST_TOO_LARGE_MSG)
    assert classify_rate_limit_error(e) == "request_too_large"


def test_classify_rate_limit_error_request_too_large_via_rate_limit_error():
    response = httpx.Response(429, request=httpx.Request("POST", "https://x"))
    e = openai.RateLimitError(_REQUEST_TOO_LARGE_MSG, response=response, body=None)
    assert classify_rate_limit_error(e) == "request_too_large"


def test_classify_rate_limit_error_ordinary_otpm_burst_stays_per_minute():
    e = _fake_bad_request_error(
        "rate_limit_exceeded",
        "Rate limit reached ... on output tokens per minute (OTPM): Limit 1000, "
        "Used 900, Requested 300. Please try again in 5s.",
    )
    assert classify_rate_limit_error(e) == "per_minute"


def test_classify_rate_limit_error_none_for_unrelated_bad_request():
    e = _fake_bad_request_error("some_other_error", "unrelated failure")
    assert classify_rate_limit_error(e) is None


def test_classify_rate_limit_error_none_for_non_rate_limit_exception():
    assert classify_rate_limit_error(ValueError("not a rate limit")) is None


def test_parse_retry_after_seconds_extracts_and_adds_margin():
    e = _fake_bad_request_error(
        "rate_limit_exceeded", "Please try again in 4.2075s. Need more tokens?"
    )
    assert parse_retry_after_seconds(e) == pytest.approx(6.2075, abs=0.001)


def test_parse_retry_after_seconds_falls_back_to_default_when_unparseable():
    e = _fake_bad_request_error("rate_limit_exceeded", "no duration mentioned here")
    assert parse_retry_after_seconds(e) == 10.0


def _run_main(monkeypatch, tmp_path, fake_run_one, exit_code: int = 0) -> list[dict]:
    """Runs main() over a two-item corpus with the graph, model calls and sleeps
    faked; returns the ledger rows it wrote."""
    corpus = tmp_path / "corpus.json"
    entries = [{"id": "a", "reflexion": "x"}, {"id": "b", "reflexion": "y"}]
    corpus.write_text(json.dumps({"data": {"es": {"2027-01-01": entries}}}))
    ledger = tmp_path / "ledger.jsonl"

    class _Conn:
        def __exit__(self, *args):
            return None

    monkeypatch.setattr(graph_module, "compile_graph", lambda path: (None, _Conn()))
    monkeypatch.setattr(run_live_validation, "run_one", fake_run_one)
    monkeypatch.setattr(providers, "resolve_default_provider_id", lambda: "p")
    monkeypatch.setattr(run_live_validation.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_live_validation.py",
            "--corpus-file",
            str(corpus),
            "--language",
            "Filipino",
            "--fields",
            "reflexion",
            "--checkpoint",
            str(tmp_path / "c.sqlite"),
            "--ledger",
            str(ledger),
            "--role",
            "native_reader_batch_fil",
        ],
    )
    assert run_live_validation.main() == exit_code
    if not ledger.exists():
        return []
    return [json.loads(line) for line in ledger.read_text().splitlines()]


def _ledger_row(entry_id: str) -> dict:
    return {
        "entry_id": entry_id,
        "field": "reflexion",
        "applied_indices": [],
        "critic_findings": [],
        "validation_passed": None,
    }


def _too_large_error() -> openai.BadRequestError:
    return _fake_bad_request_error("rate_limit_exceeded", _REQUEST_TOO_LARGE_MSG)


def test_main_saves_item_that_succeeds_after_a_too_large_429(monkeypatch, tmp_path):
    calls = []

    def fake_run_one(graph, entry_id, *args):
        calls.append(entry_id)
        if calls == ["a"]:
            raise _too_large_error()
        return _ledger_row(entry_id)

    rows = _run_main(monkeypatch, tmp_path, fake_run_one)

    assert [row["entry_id"] for row in rows] == ["a", "b"]


def test_main_skips_item_that_stays_too_large(monkeypatch, tmp_path):
    def fake_run_one(graph, entry_id, *args):
        if entry_id == "a":
            raise _too_large_error()
        return _ledger_row(entry_id)

    monkeypatch.setattr(run_live_validation, "_MAX_TOO_LARGE_STREAK", 3)
    rows = _run_main(monkeypatch, tmp_path, fake_run_one, exit_code=1)

    assert [row["entry_id"] for row in rows] == ["b"]
