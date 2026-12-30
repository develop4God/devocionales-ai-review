"""
The shared graph state schema. One TypedDict, defined once, read/written by every node.

This is the first slice only: flag -> verify -> human-confirm. Fields for later phases
(translate fan-out, fix, validate-with-real-tools, round tracking, rule proposals) are
added when the node that needs them is actually being built, not speculatively now.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict


class Finding(TypedDict):
    """One claim from a flag pass, before it has been checked against the real file."""

    quoted_text: str  # the exact phrase the flag pass claims is problematic
    issue: str  # human-readable description of what's wrong
    category: str  # e.g. "typo", "grammar", "awkward_phrasing"
    proposed_text: str | None  # the flag pass's own suggested replacement, if it gave
    # one (some roles ask for this directly; others leave it None and rely entirely
    # on critic_pass to propose replacement_text instead)


class VerifiedFinding(Finding):
    """A Finding that has been checked against the source file and confirmed present."""

    verified: Literal[True]
    snapped_from: NotRequired[str]  # set only when quoted_text was repaired from an
    # accent-damaged quote (verify's fallback); holds the model's original quote.


class CriticFinding(VerifiedFinding):
    """A VerifiedFinding judged by a second, independent AI pass for correctness."""

    is_valid: bool  # the critic's judgment: is this actually a real issue?
    replacement_text: str | None  # exact surgical replacement, if is_valid
    critic_reasoning: str  # why, for human review
    needs_human_review: NotRequired[bool]  # True when is_valid is False only because
    # the claimed fix/description was wrong while the quoted span still has a real
    # error -- never auto-applied, but must not be lost as a plain dismissal.


class BatchState(TypedDict):
    # ── Identity of this run ──────────────────────────────────────────────
    file_path: str  # the file being reviewed, on disk
    file_text: str  # its content, read once by the flag node
    language: str  # the language file_text is written in, e.g. "Spanish". Use the
    # regional variant where dialect affects correctness (e.g. "Brazilian
    # Portuguese", not just "Portuguese" — see domain/critic.py's proclise/enclise
    # dismiss rule, which only fires for the exact string "Brazilian Portuguese")
    entry_id: str | None  # the reviewed entry's own stable id, for identification
    field_path: str | None  # dot-path locating file_text within file_path's JSON, e.g.
    # "data.fr.2025-08-01.0.reflexion" — used by validate_pass to splice
    # fixed_text back in and confirm the real file's structure isn't broken
    provider_id: str | None  # overrides providers.yml's default_provider for every
    # model call in this run, if set — None means "use the configured default." Lets
    # a caller (e.g. run_live_validation.py's --provider flag) pick a provider per
    # item without editing providers.yml or pointing at an alternate config file.
    role_id: str | None  # overrides roles.yml's default_role for flag_pass, if set.
    # run_live_validation.py requires --role explicitly (no silent fallback) after
    # a run was found using default_role ("native_reader", which flags
    # awkward_phrasing) when "native_reader_batch" (typo/grammar only) was the
    # intended scope — an unnoticed default silently broadened what was flagged.

    # ── Flag pass output ────────────────────────────────────────────────────
    raw_findings: list[Finding]  # everything the flag pass claimed, unverified

    review_note: NotRequired[str | None]  # the model's stated verdict for this text

    # ── Verify (triage) pass output ─────────────────────────────────────────
    verified_findings: list[VerifiedFinding]  # findings confirmed present in file_text
    rejected_findings: list[
        Finding
    ]  # findings NOT found verbatim — dropped, not trusted

    # ── Prune pass output ─────────────────────────────────────────────────────
    # Cheap, deterministic, no-model-call filter that runs after verify_pass and
    # before critic_pass: cuts findings that are structurally useless (no proposed
    # fix, or a proposed fix identical to the original) before paying for a critic
    # call on them. discarded_findings is a calibration report, not a silent drop —
    # each entry carries why it was cut, the same way rejected_findings does.
    discarded_findings: list[dict]  # [{quoted_text, issue, reason}, ...]

    # ── Critic pass output ──────────────────────────────────────────────────
    critic_findings: list[
        CriticFinding
    ]  # verified findings judged for correctness + given a surgical replacement

    # ── Human gate ───────────────────────────────────────────────────────────
    # {"apply": [i, j, ...]} — indices into critic_findings to actually apply;
    # an empty or missing "apply" list means dismiss everything and stop. Per-finding
    # rather than all-or-nothing so a human can approve one finding out of several
    # without accepting the rest.
    human_decision: dict | None

    # ── Fix pass output ─────────────────────────────────────────────────────
    fixed_text: str | None  # file_text with approved findings corrected
    fix_summary: str | None  # concise human-readable summary of what changed
    fix_attempts: int  # how many times fix_pass has run this batch, for loop-cap

    # ── Drift check pass output ─────────────────────────────────────────────
    drift_detected: (
        bool | None
    )  # did the surgical fix fail to resolve or introduce a new issue?
    drift_notes: str | None  # the second AI's explanation, for human review

    # ── Validate pass output ────────────────────────────────────────────────
    validation_passed: bool | None
    validation_error: str | None
