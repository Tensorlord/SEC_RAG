"""Behavioral contract for the reranker port and its in-memory fake."""

from __future__ import annotations

import pytest

from sec_rag.pipeline.reranker import (
    FakeReranker,
    RerankCandidate,
    RerankerUnavailable,
)

QUERY = "Which filing discusses supply chain risk?"
SCORES = {"first": 0.5, "second": 0.9, "third": 0.9}


def _candidates() -> list[RerankCandidate]:
    return [
        RerankCandidate("first", "Supply chain risk is discussed here."),
        RerankCandidate("second", "A different passage."),
        RerankCandidate("third", "Another passage with the same relevance."),
    ]


async def test_fake_reranker_orders_by_score_and_keeps_ties_stable() -> None:
    candidates = _candidates()
    result = await FakeReranker(SCORES).rerank(QUERY, candidates)

    # "second" and "third" tie at 0.9 and keep their input order; "first" scores lower.
    assert [candidate.candidate_id for candidate in result] == ["second", "third", "first"]
    assert [candidate.candidate_id for candidate in candidates] == ["first", "second", "third"]


async def test_unavailable_error_propagates_as_typed() -> None:
    reranker = FakeReranker(SCORES, unavailable=True)

    with pytest.raises(RerankerUnavailable):
        await reranker.rerank(QUERY, _candidates())


async def test_fake_rejects_candidates_without_a_score() -> None:
    reranker = FakeReranker(SCORES)
    candidates = _candidates() + [RerankCandidate("unscored", "passage")]

    with pytest.raises(ValueError, match="no score"):
        await reranker.rerank(QUERY, candidates)
