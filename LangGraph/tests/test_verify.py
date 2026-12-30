import pytest

from content_batch_graph.domain.verify import verify_finding, verify_findings
from content_batch_graph.state import Finding


def _finding(quoted_text: str) -> Finding:
    return Finding(quoted_text=quoted_text, issue="test issue", category="typo")


def test_verify_finding_present_in_source_returns_verified():
    result = verify_finding(_finding("teh"), "This has teh typo.")
    assert result is not None
    assert result["verified"] is True
    assert result["quoted_text"] == "teh"


def test_verify_finding_absent_from_source_returns_none():
    result = verify_finding(_finding("nonexistent"), "This text has no such phrase.")
    assert result is None


def test_verify_finding_empty_quote_is_rejected():
    result = verify_finding(_finding(""), "any text")
    assert result is None


def test_verify_findings_splits_verified_and_rejected():
    findings = [_finding("teh"), _finding("hallucinated phrase")]
    verified, rejected = verify_findings(findings, "This has teh typo, nothing else.")
    assert len(verified) == 1
    assert verified[0]["quoted_text"] == "teh"
    assert len(rejected) == 1
    assert rejected[0]["quoted_text"] == "hallucinated phrase"


def test_verify_findings_empty_list_returns_empty_lists():
    verified, rejected = verify_findings([], "any text")
    assert verified == []
    assert rejected == []


def test_verify_finding_rejects_substring_inside_longer_word():
    # Real bug: quoted_text "refleje" is a plain substring of the already-correct
    # word "reflejen" in the source. A naive `in` check passes this, and a
    # downstream str.replace("refleje", "reflejen") then corrupts the correct
    # word into "reflejenn". This must be rejected, not verified.
    result = verify_finding(
        _finding("refleje"), "donde mis acciones reflejen mi confianza en ti."
    )
    assert result is None


def test_verify_finding_accepts_whole_word_even_when_also_a_substring_elsewhere():
    # "refleje" is a real, correctly-bounded word here (followed by a space),
    # even though the same source text also contains "reflejen" elsewhere.
    result = verify_finding(
        _finding("refleje"),
        "que mis acciones refleje mi fe, y que reflejen tu gloria.",
    )
    assert result is not None
    assert result["quoted_text"] == "refleje"


def test_verify_finding_accepts_multi_word_phrase_with_internal_spaces():
    # Word-boundary checking only applies at the two edges of quoted_text; a
    # multi-word phrase's internal spaces must never be treated as required
    # boundaries in a way that breaks matching.
    result = verify_finding(
        _finding("el camino, y la verdad"),
        'Jesús dijo: "Yo soy el camino, y la verdad, y la vida".',
    )
    assert result is not None


def test_verify_finding_rejects_when_preceded_by_word_character():
    # Boundary check applies to the start of quoted_text too, not just the end.
    result = verify_finding(_finding("ejen"), "mis acciones reflejen mi fe.")
    assert result is None


_FR = "Je sais que rien peut me séparer de Ton amour et aux allégresse des autres."


def test_verify_finding_snaps_quote_with_dropped_accented_letters():
    result = verify_finding(_finding("rien peut me sparer"), _FR)
    assert result is not None
    assert result["quoted_text"] == "rien peut me séparer"
    assert result["snapped_from"] == "rien peut me sparer"


def test_verify_finding_snaps_quote_with_accents_stripped():
    result = verify_finding(_finding("allegresse"), _FR)
    assert result is not None
    assert result["quoted_text"] == "allégresse"


def test_verify_finding_snap_discards_untrusted_proposed_text():
    finding = Finding(
        quoted_text="allgresse",
        issue="plural",
        category="grammar",
        proposed_text="allgresses",
    )
    result = verify_finding(finding, _FR)
    assert result is not None
    assert result["proposed_text"] is None


def test_verify_finding_does_not_snap_unrelated_misspelling():
    assert verify_finding(_finding("eterne"), "Ta gloire éternelle demeure.") is None


def test_verify_finding_does_not_snap_when_two_distinct_spans_match():
    assert verify_finding(_finding("ete"), "un été et un étè") is None
    assert verify_finding(_finding("etes"), "vous êtes, des étés") is None


def _finding(quoted_text):
    return {
        "quoted_text": quoted_text,
        "issue": "x",
        "category": "typo",
        "proposed_text": None,
    }


@pytest.mark.parametrize(
    "quoted,source",
    [("己经", "权势己经了结，我们得着生命。"), ("知足足", "劝他们知足足度日，")],
)
def test_han_quote_inside_unspaced_sentence_is_verified(quoted, source):
    assert verify_finding(_finding(quoted), source)["quoted_text"] == quoted


@pytest.mark.parametrize("quoted", ["他们已经离开", "主，帮助我们"])
def test_hallucinated_han_quote_never_snaps_to_whole_text(quoted):
    source = "清晨醒来有些事情早已在心头排队等候一场难开口的谈话"
    assert verify_finding(_finding(quoted), source) is None
