"""Retrieval metrics over character spans of parsed filings.

A passage and an evidence span are both a half-open character range ``[start, end)`` of the
parsed text of one filing. Labels are spans, so any chunker can be scored against them. Every
function is pure; the budget, ``k`` and the coverage threshold are arguments.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean


@dataclass(frozen=True)
class Span:
    """The characters ``[start, end)`` of the parsed text of the filing ``accession``."""

    accession: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not self.accession or not 0 <= self.start <= self.end:
            raise ValueError(f"invalid span {self.accession!r} [{self.start}, {self.end})")

    @property
    def length(self) -> int:
        return self.end - self.start


# An evidence item is the tuple of its alternative spans (the same fact stated in several places).
EvidenceItem = Sequence[Span]


@dataclass(frozen=True)
class CaseMetrics:
    """The metrics of one case, as reported together."""

    evidence_recall_at_budget: float
    recall_at_k: float
    reciprocal_rank: float
    returned_characters: float  # an int for one case, a mean over cases


def _union(spans: Sequence[Span]) -> dict[str, list[tuple[int, int]]]:
    """Merge the ranges of ``spans`` per filing into sorted, disjoint ranges."""
    by_filing: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for span in spans:
        if span.length:
            by_filing[span.accession].append((span.start, span.end))
    merged: dict[str, list[tuple[int, int]]] = {}
    for accession, ranges in by_filing.items():
        ranges.sort()
        out = [ranges[0]]
        for start, end in ranges[1:]:
            last_start, last_end = out[-1]
            if start <= last_end:
                out[-1] = (last_start, max(last_end, end))
            else:
                out.append((start, end))
        merged[accession] = out
    return merged


def returned_characters(passages: Sequence[Span]) -> int:
    """Distinct characters of ``passages``; overlapping passages count their shared text once."""
    return sum(end - start for ranges in _union(passages).values() for start, end in ranges)


def span_coverage(passages: Sequence[Span], alternative: Span) -> float:
    """Share of the characters of ``alternative`` inside the union of ``passages`` (same filing)."""
    if alternative.length == 0:
        raise ValueError("an alternative span must not be empty")
    covered = 0
    for start, end in _union(passages).get(alternative.accession, []):
        covered += max(0, min(end, alternative.end) - max(start, alternative.start))
    return covered / alternative.length


def item_found(passages: Sequence[Span], item: EvidenceItem, coverage_threshold: float) -> bool:
    """Whether the passages cover at least the threshold of any one alternative of ``item``."""
    if not item:
        raise ValueError("an evidence item needs at least one alternative span")
    return any(span_coverage(passages, alternative) >= coverage_threshold for alternative in item)


def _share_found(
    passages: Sequence[Span], items: Sequence[EvidenceItem], coverage_threshold: float
) -> float:
    if not items:
        raise ValueError("a case needs at least one evidence item")
    return sum(item_found(passages, item, coverage_threshold) for item in items) / len(items)


def passages_within_budget(passages: Sequence[Span], budget_characters: int) -> list[Span]:
    """The longest rank-order prefix whose distinct characters stay within the budget.

    Passages are taken whole, never cut. The first passage is always taken, also when it alone
    exceeds the budget (the agent always gets at least one); a later passage that would push the
    distinct character count over the budget ends the prefix. A passage already covered by
    earlier ones adds no characters.
    """
    if budget_characters < 0:
        raise ValueError("budget_characters must not be negative")
    taken: list[Span] = []
    for passage in passages:
        if taken and returned_characters([*taken, passage]) > budget_characters:
            break
        taken.append(passage)
    return taken


def evidence_recall_at_budget(
    passages: Sequence[Span],
    items: Sequence[EvidenceItem],
    *,
    budget_characters: int,
    coverage_threshold: float,
) -> float:
    """Share of the case's evidence items found by the passages within the character budget."""
    return _share_found(
        passages_within_budget(passages, budget_characters), items, coverage_threshold
    )


def recall_at_k(
    passages: Sequence[Span], items: Sequence[EvidenceItem], *, k: int, coverage_threshold: float
) -> float:
    """Share of the evidence items found by the first ``k`` passages."""
    if k < 0:
        raise ValueError("k must not be negative")
    return _share_found(passages[:k], items, coverage_threshold)


def reciprocal_rank(
    passages: Sequence[Span], items: Sequence[EvidenceItem], *, coverage_threshold: float
) -> float:
    """1 / rank (from 1) of the first passage that alone covers an evidence item, else 0."""
    if not items:
        raise ValueError("a case needs at least one evidence item")
    for rank, passage in enumerate(passages, start=1):
        if any(item_found([passage], item, coverage_threshold) for item in items):
            return 1 / rank
    return 0.0


def score_case(
    passages: Sequence[Span],
    items: Sequence[EvidenceItem],
    *,
    budget_characters: int,
    k: int,
    coverage_threshold: float,
) -> CaseMetrics:
    """All metrics of one case from its ranked passages (best first)."""
    return CaseMetrics(
        evidence_recall_at_budget=evidence_recall_at_budget(
            passages,
            items,
            budget_characters=budget_characters,
            coverage_threshold=coverage_threshold,
        ),
        recall_at_k=recall_at_k(passages, items, k=k, coverage_threshold=coverage_threshold),
        reciprocal_rank=reciprocal_rank(passages, items, coverage_threshold=coverage_threshold),
        returned_characters=returned_characters(passages),
    )


def mean_metrics(cases: Sequence[CaseMetrics]) -> CaseMetrics:
    """The metrics averaged over cases (returned characters per query is a mean too)."""
    if not cases:
        raise ValueError("no cases to average")
    return CaseMetrics(
        evidence_recall_at_budget=fmean(c.evidence_recall_at_budget for c in cases),
        recall_at_k=fmean(c.recall_at_k for c in cases),
        reciprocal_rank=fmean(c.reciprocal_rank for c in cases),
        returned_characters=fmean(c.returned_characters for c in cases),
    )
