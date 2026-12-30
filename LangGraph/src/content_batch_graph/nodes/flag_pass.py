"""The flag_pass node: reads file_text from state, calls the flag domain logic."""

from __future__ import annotations

from content_batch_graph.domain.flag import run_flag_pass
from content_batch_graph.state import BatchState


def flag_pass(state: BatchState) -> dict:
    notes: list[str] = []
    findings = run_flag_pass(
        state["file_text"],
        state["language"],
        role_id=state.get("role_id"),
        provider_id=state.get("provider_id"),
        on_note=notes.append,
    )
    return {"raw_findings": findings, "review_note": notes[0] if notes else None}
