"""What the report and the decision read from a retrieval run: per variant its metrics over the
approved cases (overall, per language, over the gating cases), its server-side latency, its usage
and its costs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sec_rag.pipeline_eval.cases import LoadedCase, RetrievalCase
from sec_rag.pipeline_eval.cost import VariantCosts, variant_costs
from sec_rag.pipeline_eval.retrieval_metrics import CaseMetrics, mean_metrics
from sec_rag.pipeline_eval.retrieval_run import (
    CaseResult,
    IndexBuild,
    RetrievalRun,
    VariantResult,
)
from sec_rag.pipeline_eval.service_timings import Latency, latency
from sec_rag.pipeline_eval.settings import Prices
from sec_rag.pipeline_eval.variants import Variant


@dataclass(frozen=True)
class VariantSummary:
    """One variant of a run. ``metrics`` and ``by_language`` average the approved cases;
    ``gating_recall`` is the mean ``evidence_recall_at_budget`` of the gating cases (the gate's
    figure); ``latency`` is the server-side evidence latency (embed, search, rerank) per case."""

    name: str
    status: str
    reason: str | None
    cases: int
    approved_cases: int
    gating_cases: int
    metrics: CaseMetrics | None
    by_language: dict[str, CaseMetrics]
    gating_recall: float | None
    latency: Latency | None
    query_embedding_tokens: int | None
    rerank_tokens: int | None
    index_embedding_tokens: int | None
    indexed_filings: int
    chunks: int
    reranker_fallbacks: int
    costs: VariantCosts
    models: dict[str, str | None]


def evidence_seconds(case: CaseResult) -> float:
    """The server-side time of one evidence search: its embed, search and rerank stages."""
    stages = case.stages
    return sum(value or 0.0 for value in (stages.embed_seconds, stages.search_seconds,
                                          stages.rerank_seconds))


def approved_scores(result: VariantResult) -> dict[str, float]:
    """``evidence_recall_at_budget`` of each approved case, by case id."""
    return {case.case_id: case.metrics.evidence_recall_at_budget
            for case in result.cases if case.approved}


def build_of(run: RetrievalRun, variant: Variant) -> IndexBuild | None:
    digest = variant.index.digest(run.parser_version)
    return next((build for build in run.builds if build.digest == digest), None)


def model_names(variant: Variant) -> dict[str, str | None]:
    embedding = variant.index.embedding
    reranker = variant.query.reranker
    return {
        "embedding": f"{embedding.provider}/{embedding.model}/{embedding.dimensions}",
        "reranker": None if reranker is None else f"voyage/{reranker.model}",
    }


def summarize_variant(
    run: RetrievalRun,
    result: VariantResult,
    variant: Variant,
    cases: Mapping[str, LoadedCase],
    prices: Prices,
) -> VariantSummary:
    """The summary of ``result``, the result of ``variant`` in ``run``; ``cases`` by id."""
    approved = [case for case in result.cases if case.approved]
    gating = [case for case in approved if cases[case.case_id].gates]
    languages: dict[str, list[CaseMetrics]] = {}
    for case in approved:
        retrieval = cases[case.case_id].case
        assert isinstance(retrieval, RetrievalCase)
        languages.setdefault(retrieval.language, []).append(case.metrics)
    build = build_of(run, variant)
    indexed = 0 if build is None else len(build.filings)
    chunks = 0 if build is None else build.chunks
    index_tokens = None if build is None else build.embedding_tokens
    embedding = variant.index.embedding
    reranker = variant.query.reranker
    return VariantSummary(
        name=result.name,
        status=result.status,
        reason=result.reason,
        cases=len(result.cases),
        approved_cases=len(approved),
        gating_cases=len(gating),
        metrics=mean_metrics([case.metrics for case in approved]) if approved else None,
        by_language={language: mean_metrics(values)
                     for language, values in sorted(languages.items())},
        gating_recall=(sum(case.metrics.evidence_recall_at_budget for case in gating) / len(gating)
                       if gating else None),
        latency=latency([evidence_seconds(case) for case in result.cases]),
        query_embedding_tokens=result.embedding_tokens,
        rerank_tokens=result.rerank_tokens,
        index_embedding_tokens=index_tokens,
        indexed_filings=indexed,
        chunks=chunks,
        reranker_fallbacks=result.reranker_fallbacks,
        costs=variant_costs(
            embedding=(embedding.provider, embedding.model),
            reranker=None if reranker is None else reranker.model,
            queries=len(result.cases),
            query_embedding_tokens=result.embedding_tokens if result.cases else None,
            rerank_tokens=result.rerank_tokens,
            indexed_filings=indexed,
            chunks=chunks,
            index_embedding_tokens=index_tokens,
            prices=prices,
        ),
        models=model_names(variant),
    )


def summarize_run(
    run: RetrievalRun, variants: Sequence[Variant], cases: Sequence[LoadedCase], prices: Prices
) -> tuple[VariantSummary, ...]:
    """A summary of every variant of ``run``, in the run's order."""
    by_name = {variant.name: variant for variant in variants}
    by_id = {case.id: case for case in cases}
    return tuple(summarize_variant(run, result, by_name[result.name], by_id, prices)
                 for result in run.variants)
