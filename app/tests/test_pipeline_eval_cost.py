"""Costs are usage times dated prices, and unknown without usage."""

from __future__ import annotations

import datetime

import pytest

from sec_rag.pipeline_eval.cost import (
    PricedModels,
    service_priced_models,
    summarize_costs,
    usage_cost,
)
from sec_rag.pipeline_eval.settings import ModelPrice, Prices
from tests.pipeline_eval_service_support import event

PRICES = Prices(
    read_on=datetime.date(2026, 12, 9),
    embedding={"openai/small": ModelPrice(input=0.02, source="https://example.com/a")},
    rerank={"voyage/rerank": ModelPrice(input=0.05, source="https://example.com/b")},
)
MODELS = PricedModels("openai/small", "voyage/rerank")


def job(tokens, chunks=100, outcome="ready"):
    return event("index_job_finished", job_id="j", chunk_count=chunks, embedding_tokens=tokens,
                 outcome=outcome)


def search(embedding_tokens, rerank_tokens):
    return event("evidence_search_finished", status="ok", duration_seconds=0.1,
                 embedding_tokens=embedding_tokens, rerank_tokens=rerank_tokens)


def test_a_cost_is_tokens_times_the_price_per_million():
    assert usage_cost(61_846, PRICES.embedding["openai/small"]) == pytest.approx(0.00123692)


def test_costs_per_filing_per_thousand_chunks_and_per_query_are_worked_out_from_the_usage():
    # Two jobs of 50,000 and 70,000 tokens at 0.02 USD per million: 0.001 and 0.0014 USD.
    # 200 chunks in all. A query: 20 tokens embedded (0.02) and 1,000 reranked (0.05).
    jobs = [job(50_000, chunks=80), job(70_000, chunks=120)]
    queries = [search(20, 1000), search(40, 3000)]

    summary = summarize_costs(jobs, queries, PRICES, MODELS)

    assert summary.price_date == datetime.date(2026, 12, 9)
    assert summary.per_indexed_filing == pytest.approx(0.0012)
    assert summary.per_1000_chunks == pytest.approx(0.0024 / 200 * 1000)
    assert summary.per_query == pytest.approx(
        ((20 * 0.02 + 1000 * 0.05) + (40 * 0.02 + 3000 * 0.05)) / 2 / 1_000_000)
    assert (summary.indexed_filings, summary.queries, summary.unknown) == (2, 2, ())


def test_the_cost_is_unknown_when_the_provider_reported_no_usage():
    jobs = [job(50_000), job(None)]

    summary = summarize_costs(jobs, [search(20, None)], PRICES, MODELS)

    assert summary.per_indexed_filing is None
    assert summary.per_1000_chunks is None
    assert summary.per_query is None
    assert len(summary.unknown) == 2


def test_the_cost_is_unknown_for_a_model_without_a_price():
    summary = summarize_costs([job(50_000)], [], PRICES, PricedModels("openai/other", None))

    assert summary.per_indexed_filing is None
    assert summary.per_query is None  # no query: nothing to average, nothing estimated


def test_a_service_without_a_reranker_is_costed_on_its_embeddings_alone():
    summary = summarize_costs([], [search(20, None)], PRICES, PricedModels("openai/small", None))

    assert summary.per_query == pytest.approx(20 * 0.02 / 1_000_000)


def test_only_jobs_that_finished_ready_count_as_indexed_filings():
    summary = summarize_costs([job(50_000), job(70_000, outcome="failed")], [], PRICES, MODELS)

    assert summary.indexed_filings == 1
    assert summary.per_indexed_filing == pytest.approx(0.001)


def test_the_priced_models_of_a_service_come_from_its_configuration():
    configuration = {
        "hosted_reranker_model": "rerank-3",
        "retrieval": {"embedding": {"provider": "openai", "model": "text-embedding-3-small"},
                      "rerank": True},
    }

    assert service_priced_models(configuration) == PricedModels(
        "openai/text-embedding-3-small", "voyage/rerank-3")
    assert service_priced_models(
        {**configuration, "retrieval": {**configuration["retrieval"], "rerank": False}}
    ).rerank is None


def test_events_of_other_kinds_in_the_same_window_are_not_costed():
    window = [job(50_000), search(20, 1000), event("facts_search_finished", status="ok",
                                                  duration_seconds=0.1)]

    summary = summarize_costs(window, window, PRICES, MODELS)

    assert (summary.indexed_filings, summary.queries) == (1, 1)
