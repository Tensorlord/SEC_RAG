"""Semantic evidence retrieval over the pipeline ports."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace

from sec_rag.pipeline.chunk_index import ChunkFilters, ChunkIndex, SearchResult, stable_point_id
from sec_rag.pipeline.embedder import Embedder
from sec_rag.pipeline.provider_usage import reported_tokens
from sec_rag.pipeline.reranker import RerankCandidate, Reranker, RerankerUnavailable

logger = logging.getLogger(__name__)
_LATENCY_BUDGET_SECONDS = 30.0


class RetrievalTimeout(TimeoutError):
    """Evidence retrieval exceeded its end-to-end latency budget."""


@dataclass(frozen=True)
class EvidenceStages:
    """What one retrieval spent: stage durations (None for a stage that did not run), the
    candidates sent to the reranker, and the tokens the providers reported (None: not reported)."""

    embed_seconds: float | None = None
    search_seconds: float | None = None
    rerank_seconds: float | None = None
    candidate_count: int = 0
    passage_count: int = 0
    embedding_tokens: int | None = None
    rerank_tokens: int | None = None


class EvidencePassages(list):
    """The passages ``search_evidence`` returns (a plain list to its callers) and its ``stages``."""

    stages: EvidenceStages

    def __init__(self, passages=(), *, stages: EvidenceStages) -> None:
        super().__init__(passages)
        self.stages = stages


@dataclass
class EvidenceProgress:
    """What a running evidence search has finished so far, for the caller that must report it
    when the search raises or is cancelled by a deadline before it can return its ``stages``.

    ``started`` is the caller's own clock reading at the beginning of the search (the caller
    sets it); ``stages`` is updated by ``search_evidence`` after each stage that ended.
    """

    started: float | None = None
    stages: EvidenceStages | None = None
    passage_count: int = 0


_active_progress: contextvars.ContextVar[EvidenceProgress | None] = contextvars.ContextVar(
    "evidence_progress", default=None)


@contextlib.contextmanager
def track_evidence_progress() -> Iterator[EvidenceProgress]:
    """Record the progress of the evidence search run inside this block (the current task only)."""
    progress = EvidenceProgress()
    token = _active_progress.set(progress)
    try:
        yield progress
    finally:
        _active_progress.reset(token)


def current_evidence_progress() -> EvidenceProgress | None:
    return _active_progress.get()


def _note(stages: EvidenceStages) -> EvidenceStages:
    progress = _active_progress.get()
    if progress is not None:
        progress.stages = stages
    return stages


async def search_evidence(
    query: str,
    *,
    embedder: Embedder,
    index: ChunkIndex,
    reranker: Reranker | None,
    candidate_pool: int,
    passage_limit: int,
    lexical: bool,
    filters: ChunkFilters | None = None,
    allowed_accessions: set[str] | frozenset[str] | None = None,
    published_generations: Mapping[str, str] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> list[SearchResult]:
    """Embed a query, retrieve in scope, and rerank with a logged fallback.

    The index returns ``candidate_pool`` candidates (dense, or dense and lexical fused when
    ``lexical`` is true); the reranker orders them and the best ``passage_limit`` are
    returned. With no reranker the candidates keep the index's order. None of the three
    numbers has a default: the caller states them (production: the ``retrieval`` section of
    the service configuration).

    ``allowed_accessions`` is an authorization boundary. It is intersected with
    caller filters before search and applied again to results returned by the
    index, so conflicting filters can only narrow the result.

    ``published_generations`` maps each accession to the generation its newest
    ready job published. Only those (accession, generation) pairs are
    searchable: points of failed, still-writing, crashed and superseded
    generations are never candidates. An accession absent from the mapping
    contributes nothing.

    The returned list is an ``EvidencePassages``: besides the passages it carries ``stages``,
    the stage durations (read from ``clock`` where the latency budget is checked) and the
    provider usage.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be nonempty")
    if type(passage_limit) is not int or passage_limit < 1:
        raise ValueError("passage_limit must be a positive integer")
    if type(candidate_pool) is not int or candidate_pool < passage_limit:
        raise ValueError("candidate_pool must be an integer of at least passage_limit")
    if type(lexical) is not bool:
        raise ValueError("lexical must be a boolean")

    if published_generations is not None:
        published = dict(published_generations)
        allowed_accessions = (
            set(published) if allowed_accessions is None else set(allowed_accessions) & set(published)
        )
        if not allowed_accessions:
            return EvidencePassages(stages=EvidenceStages())
    else:
        published = None

    started = clock()
    query_vectors = await embedder.embed_queries([query])
    embedding_tokens = reported_tokens(query_vectors)
    embedded_at = _check_budget(started, clock, lambda now: _note(EvidenceStages(
        embed_seconds=now - started, embedding_tokens=embedding_tokens)))
    stages = EvidenceStages(embed_seconds=embedded_at - started, embedding_tokens=embedding_tokens)
    if len(query_vectors) != 1:
        raise ValueError("embedder must return exactly one query vector")

    scope = filters or ChunkFilters()
    if allowed_accessions is not None:
        allowed = set(allowed_accessions)
        if scope.accessions:
            allowed.intersection_update(scope.accessions)
        if not allowed:
            _check_budget(started, clock)
            return EvidencePassages(stages=stages)
        scope = ChunkFilters(
            accessions=tuple(sorted(allowed)),
            cik=scope.cik,
            form=scope.form,
            year=scope.year,
            generation=scope.generation,
            generations=(
                tuple(sorted({published[accession] for accession in allowed}))
                if published is not None
                else scope.generations
            ),
        )

    candidates = await index.search(
        query_vectors[0], filters=scope, limit=candidate_pool,
        lexical_query=query if lexical else None,
    )
    searched_at = _check_budget(started, clock, lambda now: _note(
        replace(stages, search_seconds=now - embedded_at)))
    stages = replace(stages, search_seconds=searched_at - embedded_at)
    if allowed_accessions is not None:
        allowed = set(allowed_accessions)
        candidates = [item for item in candidates if item.chunk.accession in allowed]
    if published is not None:
        candidates = [
            item for item in candidates
            if published.get(item.chunk.accession) == item.chunk.generation
        ]
    stages = _note(replace(stages, candidate_count=len(candidates)))
    if not candidates:
        _check_budget(started, clock)
        return EvidencePassages(stages=stages)

    if reranker is None:
        _check_budget(started, clock)
        passages = candidates[:passage_limit]
        return EvidencePassages(passages, stages=replace(stages, passage_count=len(passages)))

    by_id = {stable_point_id(item.chunk): item for item in candidates}
    rerank_candidates = [
        RerankCandidate(candidate_id=point_id, text=item.chunk.text)
        for point_id, item in by_id.items()
    ]
    try:
        ranked = await reranker.rerank(query, rerank_candidates)
        reranked_at = _check_budget(started, clock, lambda now: _note(
            replace(stages, rerank_seconds=now - searched_at)))
    except RerankerUnavailable:
        logger.warning("Evidence reranker unavailable; returning unreranked results")
        reranked_at = _check_budget(started, clock)
        passages = candidates[:passage_limit]
        return EvidencePassages(passages, stages=replace(
            stages, rerank_seconds=reranked_at - searched_at, passage_count=len(passages)))
    stages = replace(
        stages, rerank_seconds=reranked_at - searched_at, rerank_tokens=reported_tokens(ranked))

    results: list[SearchResult] = []
    seen: set[str] = set()
    for candidate in ranked:
        result = by_id.get(candidate.candidate_id)
        if result is not None and candidate.candidate_id not in seen:
            results.append(result)
            seen.add(candidate.candidate_id)
        if len(results) == passage_limit:
            break
    _check_budget(started, clock)
    return EvidencePassages(results, stages=replace(stages, passage_count=len(results)))


def _check_budget(
    started: float, clock: Callable[[], float], on_reading: Callable[[float], object] | None = None,
) -> float:
    """The clock reading; raises when the budget since ``started`` is spent.

    ``on_reading`` receives the reading before the budget is judged, so the stage that ended
    over budget is still recorded.
    """
    now = clock()
    if on_reading is not None:
        on_reading(now)
    if now - started > _LATENCY_BUDGET_SECONDS:
        raise RetrievalTimeout("evidence retrieval exceeded 30 seconds")
    return now
