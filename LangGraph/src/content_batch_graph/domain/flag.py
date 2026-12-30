"""
The flag pass: read source text, produce raw (unverified) findings.

Calls a real LLM, resolved via domain/providers.get_model(), with the persona/
instructions for a role resolved via domain/roles.get_role(), and parses its
response into structured Finding objects via .with_structured_output() — no
prompted "please return JSON" and no text-unwrapping/regex parsing of the response.
"""

from __future__ import annotations

import logging
import unicodedata
from collections.abc import Callable

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, create_model

from content_batch_graph.domain.providers import get_model
from content_batch_graph.domain.roles import build_finding_schema, get_role
from content_batch_graph.domain.structured_call import invoke_structured
from content_batch_graph.state import Finding

logger = logging.getLogger(__name__)


def _has_control_chars(text: str) -> bool:
    return any(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in text)


def _is_usable(finding: BaseModel) -> bool:
    texts = (finding.quoted_text, finding.issue, finding.proposed_text)
    return bool(finding.quoted_text.strip()) and not any(map(_has_control_chars, texts))


def _find_problem(response: BaseModel) -> str | None:
    """Why a parsed flag response cannot be trusted, or None if it can."""
    if not response.review_note.strip():
        return "empty review_note"
    if _has_control_chars(response.review_note):
        return "control characters in review_note"
    if response.findings and not any(map(_is_usable, response.findings)):
        return "every finding is defective (empty quoted_text or control characters)"
    return None


def run_flag_pass(
    source_text: str,
    language: str,
    role_id: str | None = None,
    provider_id: str | None = None,
    on_note: Callable[[str], None] | None = None,
) -> list[Finding]:
    """The findings only; see run_flag_pass_with_reasoning for the full response."""
    return run_flag_pass_with_reasoning(
        source_text, language, role_id, provider_id, on_note
    )[0]


def run_flag_pass_with_reasoning(
    source_text: str,
    language: str,
    role_id: str | None = None,
    provider_id: str | None = None,
    on_note: Callable[[str], None] | None = None,
) -> tuple[list[Finding], str | None]:
    """
    Calls a real model, acting as the given role (default: native_reader), to review
    source_text written in `language` and return its findings as a verifiable
    list[Finding] — nothing in this list is trusted yet; verify_pass checks each
    quoted_text is actually present in the source before treating it as real.

    provider_id overrides providers.yml's default_provider for this call — used to
    compare candidate providers/models against the same role and content.

    The model must always answer with a review_note, so a clean text is a stated
    verdict rather than an empty reply; on_note receives it.
    """
    if not source_text:
        return [], None

    role = get_role(role_id)
    persona = role["persona"].format(language=language)
    flag_response_schema = create_model(
        "_LiveFlagResponse",
        __base__=build_finding_schema(role),
        review_note=(
            str,
            Field(
                description="Always filled in, in English: one sentence stating the "
                "result of the review, including when there are no errors."
            ),
        ),
    )
    model = get_model(provider_id).with_structured_output(
        flag_response_schema, include_raw=True
    )

    prompt = ChatPromptTemplate.from_messages(
        [("system", "{persona}"), ("human", "Text to review:\n{source_text}")]
    )
    chain = prompt | model
    inputs = {"persona": persona, "source_text": source_text}
    response = invoke_structured(chain, inputs, _find_problem)
    if on_note:
        on_note(response.review_note)

    usable = [f for f in response.findings if _is_usable(f)]
    dropped = len(response.findings) - len(usable)
    if dropped:
        logger.warning("Dropped %d defective finding(s) from the flag pass", dropped)

    findings = [
        Finding(
            quoted_text=f.quoted_text,
            issue=f.issue,
            category=f.category,
            proposed_text=f.proposed_text or None,
        )
        for f in usable
    ]
    # Only roles opted in via roles.yml `reasoning: true` carry this field.
    return findings, getattr(response, "reasoning", None)
