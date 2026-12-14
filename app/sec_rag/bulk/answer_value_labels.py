"""Answer-value label broadening for non-exhaustive chunk relevance judgments.

A fixed, model-independent rule that adds to a question's accepted relevant chunks every
other chunk of the question's own filing that states the same answer figures. It reads no
ranking, calls no model and uses no network, so it can be fixed before any ranking is read.

The rule, exactly as implemented:

1. Answer values.  Split the question's verbatim source excerpt on whitespace (spaces,
   tabs, newlines).  Every token containing at least one ASCII digit is an answer value,
   kept verbatim (``"416,161"``, ``"(253)"``, ``"$1,055"``, ``"9.5%"``, ``"1,"``).
   Duplicate tokens count once, in first-seen order.  Tokens without a digit are ignored.
2. Value core.  Matching uses the core of a value: the token with every leading and
   trailing non-digit character removed (``"(253)"`` -> ``"253"``, ``"$1,055"`` ->
   ``"1,055"``, ``"9.5%"`` -> ``"9.5"``, ``"1,"`` -> ``"1"``).  Signs, currency marks,
   percent signs and surrounding punctuation are therefore ignored; interior characters
   such as ``,``, ``.`` and ``/`` are kept.
3. Whole-token match.  A chunk states a value when, in its whitespace-normalized text
   (every whitespace run collapsed to one space), the core occurs and is neither preceded
   by a digit or by ``digit,`` / ``digit.`` nor followed by a digit or by ``,digit`` /
   ``.digit``.  ``1,055`` does not match inside ``11,055`` or ``1,0551``.
4. Matching chunk.  A chunk matches when it states EVERY answer value.
5. Positives.  The positives of a question are its accepted labeled chunks, plus every
   matching chunk whose accession is the question's own accession (the preferred
   accession for an amendment question), minus any chunk listed as superseded.  Chunks of
   other accessions, including the superseded original filing, are never added; their
   matching counts are reported separately.
6. A question whose excerpt has no digit token keeps only its accepted labels and is
   flagged ``no_answer_values``.

Known limits: figures split across chunks (table title in one chunk, numbers in the
next) or paraphrased or rounded answers are not found, and short numeric values such as
years or day numbers can match many chunks.  The result is a recall aid for exploratory
rescoring, not a human relevance judgment.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_EDGE_NON_DIGITS = re.compile(r"^\D+|\D+$")
_SPACE_RUNS = re.compile(r"\s+")


def answer_values(excerpt: str) -> list[str]:
    """Verbatim whitespace-separated tokens of ``excerpt`` that contain a digit, deduplicated."""
    values: list[str] = []
    for token in excerpt.split():
        if any(character in "0123456789" for character in token) and token not in values:
            values.append(token)
    return values


def value_core(value: str) -> str:
    """The value without leading and trailing non-digit characters (empty if it has no digit)."""
    return _EDGE_NON_DIGITS.sub("", value)


def normalize_text(text: str) -> str:
    """Whitespace-normalized text: every whitespace run becomes one space, ends trimmed."""
    return _SPACE_RUNS.sub(" ", text).strip()


def states_value(text: str, value: str) -> bool:
    """Whether ``text`` contains the core of ``value`` as a whole numeric token."""
    core = value_core(value)
    if not core:
        raise ValueError(f"answer value without a digit: {value!r}")
    pattern = rf"(?<!\d)(?<!\d[,.]){re.escape(core)}(?!\d)(?![,.]\d)"
    return re.search(pattern, normalize_text(text)) is not None


def matching_chunk_ids(
    chunks: Iterable[Mapping[str, Any]], accession: str, values: Sequence[str]
) -> list[str]:
    """IDs, in input order, of the chunks of ``accession`` whose text states every value."""
    if not values:
        raise ValueError("matching needs at least one answer value")
    return [
        chunk["chunk_id"]
        for chunk in chunks
        if chunk["accession"] == accession
        and all(states_value(chunk["text"], value) for value in values)
    ]


def broadened_positives(
    chunks: Sequence[Mapping[str, Any]],
    *,
    accession: str,
    excerpt: str,
    accepted_ids: Sequence[str],
    superseded_ids: Sequence[str] = (),
    original_accessions: Sequence[str] = (),
) -> dict[str, Any]:
    """Apply the rule to one question.

    ``chunks`` are corpus chunks (``chunk_id``, ``accession``, ``text``).  Returns:
    ``answer_values``; ``accepted`` (the labels, as given); ``added`` (matching chunks of
    ``accession`` not already accepted, in corpus order); ``positives`` (accepted then
    added); ``original_matches`` (accession -> matching chunk IDs, for each accession in
    ``original_accessions``, reported only); ``flags``: ``no_answer_values`` when the
    excerpt has no digit token, ``no_additions`` when nothing was added.
    """
    accepted = list(accepted_ids)
    superseded = set(superseded_ids)
    if not accepted:
        raise ValueError("a question needs at least one accepted label")
    if len(set(accepted)) != len(accepted):
        raise ValueError("duplicate accepted chunk IDs")
    if superseded.intersection(accepted):
        raise ValueError("accepted labels must not include superseded chunks")
    known = {chunk["chunk_id"] for chunk in chunks}
    if not set(accepted) <= known:
        raise ValueError("accepted label is not a corpus chunk")
    values = answer_values(excerpt)
    flags: list[str] = []
    added: list[str] = []
    original_matches: dict[str, list[str]] = {}
    if values:
        accepted_set = set(accepted)
        added = [
            chunk_id
            for chunk_id in matching_chunk_ids(chunks, accession, values)
            if chunk_id not in accepted_set and chunk_id not in superseded
        ]
        for original in original_accessions:
            original_matches[original] = matching_chunk_ids(chunks, original, values)
    else:
        flags.append("no_answer_values")
    if not added:
        flags.append("no_additions")
    return {
        "answer_values": values,
        "accepted": accepted,
        "added": added,
        "positives": accepted + added,
        "original_matches": original_matches,
        "flags": flags,
    }
