"""Cost of the pipeline's provider usage: usage times the dated prices.

The usage is what the providers reported (``usage.total_tokens``), carried by the stage events.
A cost is ``None`` (reported as ``unknown``) as soon as any usage it needs is missing or its model
has no price: it is never estimated from characters or from other runs.
"""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from sec_rag.pipeline.stage_events import EVIDENCE_SEARCH_FINISHED, INDEX_JOB_FINISHED
from sec_rag.pipeline_eval.settings import ModelPrice, Prices
from sec_rag.pipeline_eval.stage_event_records import StageEvent

_TOKENS_PER_PRICE_UNIT = 1_000_000
_CHUNKS_PER_REPORT_UNIT = 1000


@dataclass(frozen=True)
class PricedModels:
    """The models whose usage the service reports, by ``provider/model`` of the prices.

    ``rerank`` is None for a service without a reranker: then no rerank usage is expected.
    """

    embedding: str
    rerank: str | None


# The hosted reranker of the service is Voyage's.
_RERANK_PROVIDER = "voyage"


def service_priced_models(configuration: Mapping[str, Any]) -> PricedModels:
    """The models a service configuration (``on_demand.v1.json``) uses, as priced.

    The embedding model is the one of its ``retrieval.embedding``; the reranker, when
    ``retrieval.rerank`` is on, its ``hosted_reranker_model``.
    """
    retrieval = configuration["retrieval"]
    embedding = retrieval["embedding"]
    rerank = (f"{_RERANK_PROVIDER}/{configuration['hosted_reranker_model']}"
              if retrieval["rerank"] else None)
    return PricedModels(f"{embedding['provider']}/{embedding['model']}", rerank)


@dataclass(frozen=True)
class CostSummary:
    """The costs of one run in US dollars; None is unknown, never an estimate.

    ``per_indexed_filing`` and ``per_query`` are means over the jobs and searches counted in
    ``indexed_filings`` and ``queries``; ``per_1000_chunks`` divides by the chunks of those jobs.
    ``unknown`` names why a figure is unknown.
    """

    price_date: datetime.date
    indexed_filings: int
    queries: int
    per_indexed_filing: float | None
    per_1000_chunks: float | None
    per_query: float | None
    unknown: tuple[str, ...]


def usage_cost(tokens: int | float | None, price: ModelPrice | None) -> float | None:
    """The cost of ``tokens``, or None when the provider reported none or the model has no price."""
    if tokens is None or price is None:
        return None
    return tokens * price.input / _TOKENS_PER_PRICE_UNIT


def _sum(parts: Sequence[float | None]) -> float | None:
    return None if any(part is None for part in parts) else sum(parts)  # type: ignore[arg-type]


def index_job_cost(event: StageEvent, prices: Prices, models: PricedModels) -> float | None:
    return usage_cost(event.fields["embedding_tokens"], prices.embedding.get(models.embedding))


def evidence_search_cost(event: StageEvent, prices: Prices, models: PricedModels) -> float | None:
    parts = [usage_cost(event.fields["embedding_tokens"], prices.embedding.get(models.embedding))]
    if models.rerank is not None:
        parts.append(usage_cost(event.fields["rerank_tokens"], prices.rerank.get(models.rerank)))
    return _sum(parts)


def summarize_costs(
    index_events: Sequence[StageEvent],
    evidence_events: Sequence[StageEvent],
    prices: Prices,
    models: PricedModels,
) -> CostSummary:
    """Costs per indexed filing, per 1,000 chunks and per evidence query.

    Only jobs that finished ``ready`` count as indexed filings.
    """
    # Whatever events a window held, only these two kinds carry usage.
    jobs = [event for event in index_events
            if event.name == INDEX_JOB_FINISHED and event.fields["outcome"] == "ready"]
    evidence_events = [event for event in evidence_events
                       if event.name == EVIDENCE_SEARCH_FINISHED]
    job_costs = [index_job_cost(event, prices, models) for event in jobs]
    query_costs = [evidence_search_cost(event, prices, models) for event in evidence_events]
    unknown = []
    total_jobs = _sum(job_costs)
    if jobs and total_jobs is None:
        unknown.append("an index job reported no embedding tokens or its model has no price")
    total_queries = _sum(query_costs)
    if evidence_events and total_queries is None:
        unknown.append("an evidence search reported no tokens or its model has no price")
    chunks = sum(event.fields["chunk_count"] or 0 for event in jobs)
    return CostSummary(
        price_date=prices.read_on,
        indexed_filings=len(jobs),
        queries=len(evidence_events),
        per_indexed_filing=None if total_jobs is None or not jobs else total_jobs / len(jobs),
        per_1000_chunks=(
            None if total_jobs is None or not chunks
            else total_jobs / chunks * _CHUNKS_PER_REPORT_UNIT),
        per_query=(None if total_queries is None or not evidence_events
                   else total_queries / len(evidence_events)),
        unknown=tuple(unknown),
    )


# --------------------------------------------------------------------------- retrieval run


@dataclass(frozen=True)
class VariantCosts:
    """The costs of one variant of the in-process retrieval run, in US dollars (None: unknown).

    ``per_query`` covers the query embedding and the reranker; ``per_indexed_filing`` and
    ``per_1000_chunks`` the embedding of the variant's collection, the filings built earlier and
    reused included (their recorded tokens).
    """

    per_query: float | None
    per_indexed_filing: float | None
    per_1000_chunks: float | None


def embedding_price_key(provider: str, model: str) -> str:
    return f"{provider}/{model}"


def rerank_price_key(model: str) -> str:
    return f"{_RERANK_PROVIDER}/{model}"


def variant_costs(
    *,
    embedding: tuple[str, str],
    reranker: str | None,
    queries: int,
    query_embedding_tokens: int | None,
    rerank_tokens: int | None,
    indexed_filings: int,
    chunks: int,
    index_embedding_tokens: int | None,
    prices: Prices,
) -> VariantCosts:
    """The costs of a variant from the usage its run reported.

    ``embedding`` is the provider and model, ``reranker`` the Voyage reranker model or None.
    """
    embedding_price = prices.embedding.get(embedding_price_key(*embedding))
    parts = [usage_cost(query_embedding_tokens, embedding_price)]
    if reranker is not None:
        parts.append(usage_cost(rerank_tokens, prices.rerank.get(rerank_price_key(reranker))))
    query_total = _sum(parts)
    index_total = usage_cost(index_embedding_tokens, embedding_price)
    return VariantCosts(
        per_query=None if query_total is None or not queries else query_total / queries,
        per_indexed_filing=(
            None if index_total is None or not indexed_filings else index_total / indexed_filings),
        per_1000_chunks=(
            None if index_total is None or not chunks
            else index_total / chunks * _CHUNKS_PER_REPORT_UNIT),
    )
