"""Retrieval metrics, with expected values worked out by hand from the definitions of span coverage and of the character budget."""

import pytest

from sec_rag.pipeline_eval.retrieval_metrics import (
    CaseMetrics,
    Span,
    evidence_recall_at_budget,
    item_found,
    mean_metrics,
    passages_within_budget,
    recall_at_k,
    reciprocal_rank,
    returned_characters,
    score_case,
    span_coverage,
)

THRESHOLD = 0.8


def span(start, end, accession="A"):
    return Span(accession, start, end)


# --- span coverage ---


def test_coverage_is_the_share_of_the_alternative_inside_the_union_of_passages():
    # [100, 150) and [140, 190) cover [100, 190) of [100, 200): 90 of 100 characters.
    assert span_coverage([span(100, 150), span(140, 190)], span(100, 200)) == 0.9


def test_overlap_between_passages_is_counted_once_in_coverage():
    # The two passages overlap on [50, 100); the union is [0, 150), 150 of 200 characters.
    assert span_coverage([span(0, 100), span(50, 150)], span(0, 200)) == 0.75


def test_passage_larger_than_the_alternative_covers_only_the_alternative():
    assert span_coverage([span(0, 1000)], span(100, 200)) == 1.0


def test_passage_in_another_filing_or_outside_the_range_covers_nothing():
    alternative = span(100, 200)
    assert span_coverage([span(100, 200, accession="B")], alternative) == 0.0
    assert span_coverage([span(200, 300), span(0, 100)], alternative) == 0.0


def test_empty_alternative_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        span_coverage([span(0, 10)], span(5, 5))


@pytest.mark.parametrize(
    "end, found",
    [(180, True), (181, True), (179, False)],  # 80, 81 and 79 of 100 characters
)
def test_item_is_found_at_exactly_the_threshold(end, found):
    assert item_found([span(100, end)], [span(100, 200)], THRESHOLD) is found


def test_item_is_found_through_any_one_alternative():
    item = [span(100, 200), span(500, 600)]  # the same fact in two places
    assert item_found([span(500, 600)], item, THRESHOLD)
    # Half of each alternative is not enough: coverage is not pooled across alternatives.
    assert not item_found([span(100, 150), span(500, 550)], item, THRESHOLD)


def test_item_without_alternatives_is_rejected():
    with pytest.raises(ValueError, match="alternative"):
        item_found([span(0, 10)], [], THRESHOLD)


# --- returned characters and the budget ---


def test_returned_characters_count_overlapping_text_once():
    # [0, 100) and [50, 150) share 50 characters: 150 distinct; the other filing adds 10.
    passages = [span(0, 100), span(50, 150), span(0, 10, accession="B")]
    assert returned_characters(passages) == 160
    assert returned_characters([]) == 0


def test_budget_takes_passages_in_rank_order_while_distinct_characters_fit():
    ranked = [span(0, 100), span(100, 150), span(150, 250)]
    assert passages_within_budget(ranked, 150) == ranked[:2]
    assert passages_within_budget(ranked, 250) == ranked
    assert passages_within_budget(ranked, 149) == ranked[:1]


def test_a_first_passage_larger_than_the_budget_is_still_counted():
    # The agent always gets at least one passage (the budget never empties a result); nothing follows it.
    ranked = [span(0, 100), span(200, 210)]
    assert passages_within_budget(ranked, 99) == ranked[:1]
    assert passages_within_budget([], 99) == []


def test_budget_stops_at_the_first_passage_that_does_not_fit():
    # The third passage would fit, but a better ranked one did not: the prefix ends.
    ranked = [span(0, 100), span(200, 300), span(400, 410)]
    assert passages_within_budget(ranked, 150) == ranked[:1]


def test_passage_already_covered_adds_no_characters_to_the_budget():
    ranked = [span(0, 100), span(20, 80), span(100, 150)]
    assert passages_within_budget(ranked, 150) == ranked


# --- recall at budget, recall at k, reciprocal rank ---

ITEMS = [[span(0, 100)], [span(200, 300)], [span(1000, 1100)]]
RANKED = [span(0, 100), span(50, 150), span(200, 300)]


@pytest.mark.parametrize(
    "budget, expected",
    [
        (99, 1 / 3),  # p1 exceeds the budget and still counts: item 1
        (150, 1 / 3),  # p1 (100) and p2 (adds 50) fit, p3 would make 250: item 1 only
        (250, 2 / 3),  # p3 fits: items 1 and 2
    ],
)
def test_evidence_recall_at_budget_is_the_share_of_items_found(budget, expected):
    assert evidence_recall_at_budget(
        RANKED, ITEMS, budget_characters=budget, coverage_threshold=THRESHOLD
    ) == pytest.approx(expected)


@pytest.mark.parametrize("k, expected", [(0, 0.0), (1, 1 / 3), (2, 1 / 3), (3, 2 / 3), (10, 2 / 3)])
def test_recall_at_k_uses_the_first_k_passages(k, expected):
    assert recall_at_k(RANKED, ITEMS, k=k, coverage_threshold=THRESHOLD) == pytest.approx(expected)


def test_reciprocal_rank_is_that_of_the_first_passage_covering_an_item():
    ranked = [span(900, 950), span(0, 100), span(200, 300)]
    assert reciprocal_rank(ranked, ITEMS, coverage_threshold=THRESHOLD) == 0.5
    assert reciprocal_rank(RANKED, ITEMS, coverage_threshold=THRESHOLD) == 1.0


def test_reciprocal_rank_is_zero_when_no_passage_alone_covers_an_item():
    assert reciprocal_rank([span(900, 950)], ITEMS, coverage_threshold=THRESHOLD) == 0.0
    # An item split over two passages is found by the union but no single passage covers it.
    halves = [span(0, 50), span(50, 100)]
    assert reciprocal_rank(halves, [[span(0, 100)]], coverage_threshold=THRESHOLD) == 0.0
    assert recall_at_k(halves, [[span(0, 100)]], k=2, coverage_threshold=THRESHOLD) == 1.0


def test_case_without_items_is_rejected():
    with pytest.raises(ValueError, match="evidence item"):
        evidence_recall_at_budget(RANKED, [], budget_characters=100, coverage_threshold=THRESHOLD)
    with pytest.raises(ValueError, match="evidence item"):
        recall_at_k(RANKED, [], k=1, coverage_threshold=THRESHOLD)
    with pytest.raises(ValueError, match="evidence item"):
        reciprocal_rank(RANKED, [], coverage_threshold=THRESHOLD)


# --- a case and the mean over cases ---


def test_score_case_reports_every_metric_and_counts_all_returned_characters():
    metrics = score_case(RANKED, ITEMS, budget_characters=150, k=3, coverage_threshold=THRESHOLD)
    assert metrics.evidence_recall_at_budget == pytest.approx(1 / 3)
    assert metrics.recall_at_k == pytest.approx(2 / 3)
    assert metrics.reciprocal_rank == 1.0
    assert metrics.returned_characters == 250  # [0, 150) and [200, 300), overlap once


def test_metrics_are_averaged_over_cases():
    mean = mean_metrics([CaseMetrics(1.0, 1.0, 1.0, 100), CaseMetrics(0.0, 0.5, 0.5, 300)])
    assert mean == CaseMetrics(0.5, 0.75, 0.75, 200)
    with pytest.raises(ValueError):
        mean_metrics([])


def test_invalid_spans_are_rejected():
    with pytest.raises(ValueError):
        Span("A", 10, 5)
    with pytest.raises(ValueError):
        Span("", 0, 5)
