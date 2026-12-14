"""Behavior of the answer-value label rule (inputs and expectations written by hand)."""

from __future__ import annotations

import pytest

from sec_rag.bulk.answer_value_labels import (
    answer_values,
    broadened_positives,
    matching_chunk_ids,
    states_value,
    value_core,
)

OWN = "0000000001-26-000002"
OTHER = "0000000001-26-000001"


def chunk(chunk_id: str, text: str, accession: str = OWN) -> dict:
    return {"chunk_id": chunk_id, "accession": accession, "text": text}


def valid_case() -> dict:
    """Question with two answer values; one accepted label, one extra matching chunk."""
    return {
        "chunks": [
            chunk("accepted", "Net income\t$\t1,055\t$\t1,605\n"),
            chunk("extra", "Net income as reported $ 1,055 $ 1,605 (34.3) %"),
            chunk("one-value-only", "Net income 1,055 only"),
            chunk("other-filing", "Net income 1,055 1,605", accession=OTHER),
            chunk("unrelated", "Risk factors and legal proceedings"),
        ],
        "accession": OWN,
        "excerpt": "Net income\t$\t1,055\t$\t1,605",
        "accepted_ids": ["accepted"],
        "superseded_ids": [],
        "original_accessions": [OTHER],
    }


def run(case: dict) -> dict:
    return broadened_positives(**case)


def test_valid_case_adds_only_same_accession_chunks_with_every_value():
    result = run(valid_case())
    assert result["answer_values"] == ["1,055", "1,605"]
    assert result["accepted"] == ["accepted"]
    assert result["added"] == ["extra"]
    assert result["positives"] == ["accepted", "extra"]
    assert result["original_matches"] == {OTHER: ["other-filing"]}
    assert result["flags"] == []


def test_answer_values_keep_digit_tokens_verbatim():
    excerpt = "Services\t$\t(253)\t$1,055\t9.5%\n1, 2026 Sell 4,000 shares 4,000"
    assert answer_values(excerpt) == ["(253)", "$1,055", "9.5%", "1,", "2026", "4,000"]


@pytest.mark.parametrize(
    ("value", "core"),
    [
        ("(253)", "253"),
        ("$1,055", "1,055"),
        ("9.5%", "9.5"),
        ("1,", "1"),
        ("2/27/2025", "2/27/2025"),
    ],
)
def test_value_core_strips_edge_non_digits_only(value, core):
    assert value_core(value) == core


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Net income $ 1,055 $ 1,605", True),
        ("Net income $\t1,055\n$ 1,605", True),
        ("Net income $ (1,055) loss", True),
        ("Net income $ 11,055", False),
        ("Net income $ 1,0551", False),
        ("Net income $ 1,055,123", False),
        ("Net income $ 1,055.25", False),
        ("Net income 2,1,055", False),
        ("Net income 1.055", False),
    ],
)
def test_value_is_a_whole_token(text, expected):
    assert states_value(text, "$1,055") is expected


def test_sign_and_currency_are_ignored_in_matching():
    assert states_value("loss of 253 million", "(253)")


def test_matching_requires_every_value():
    case = valid_case()
    case["excerpt"] = "Net income\t$\t1,055\t$\t1,605\t7,777"
    assert run(case)["added"] == []


def test_chunk_of_another_accession_is_not_added():
    case = valid_case()
    case["chunks"][1] = chunk("extra", "Net income 1,055 1,605", accession=OTHER)
    result = run(case)
    assert result["added"] == []
    assert result["original_matches"] == {OTHER: ["extra", "other-filing"]}
    assert result["flags"] == ["no_additions"]


def test_superseded_chunk_is_never_a_positive():
    case = valid_case()
    case["superseded_ids"] = ["extra"]
    assert run(case)["positives"] == ["accepted"]


def test_accepted_label_that_is_superseded_is_rejected():
    case = valid_case()
    case["superseded_ids"] = ["accepted"]
    with pytest.raises(ValueError, match="superseded"):
        run(case)


def test_excerpt_without_digit_keeps_only_accepted_labels():
    case = valid_case()
    case["excerpt"] = "Net income as reported"
    result = run(case)
    assert result["answer_values"] == []
    assert result["positives"] == ["accepted"]
    assert result["original_matches"] == {}
    assert result["flags"] == ["no_answer_values", "no_additions"]


def test_unknown_or_duplicate_accepted_label_is_rejected():
    unknown = valid_case()
    unknown["accepted_ids"] = ["missing"]
    with pytest.raises(ValueError, match="not a corpus chunk"):
        run(unknown)
    duplicate = valid_case()
    duplicate["accepted_ids"] = ["accepted", "accepted"]
    with pytest.raises(ValueError, match="duplicate"):
        run(duplicate)


def test_missing_accepted_label_is_rejected():
    case = valid_case()
    case["accepted_ids"] = []
    with pytest.raises(ValueError, match="at least one"):
        run(case)


def test_matching_without_values_is_refused_instead_of_matching_everything():
    with pytest.raises(ValueError, match="at least one"):
        matching_chunk_ids(valid_case()["chunks"], OWN, [])
