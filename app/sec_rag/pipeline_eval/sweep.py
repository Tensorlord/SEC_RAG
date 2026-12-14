"""The staged sweep of retrieval variants and the decision on the confirmation split.

Stage A varies the chunking (production embedding and query settings);
stage B varies candidate pool, lexical channel and reranker on the production chunker and on
stage A's best chunker; stage C varies the embedding model on the chunker of stage B's best
variant with its query settings. The production configuration is a variant of every stage and is
listed first, so it wins a tie.

Selection uses the tuning split alone: each stage runs on the approved tuning cases and picks the
variant with the highest mean ``evidence_recall_at_budget``. Only after the last stage has picked
does the confirmation split run, once, with production and the selected variant; the paired
cluster bootstrap (clusters are the filings) and the pre-registered decision rule decide there.

The runner is passed in (``RunVariants``), so the sweep is tested with a fake and the real run
uses :func:`~sec_rag.pipeline_eval.retrieval_run.run_retrieval`.

With a ``StageStore`` the run of each finished stage is written to disk, and a resumed sweep
takes it from there. A tuning stage is finished when it selected a variant, the confirmation
when every variant ran; any other stage runs again.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from sec_rag.pipeline_eval.cases import LoadedCase, RetrievalCase
from sec_rag.pipeline_eval.decision import (
    Decision,
    DecisionRule,
    Measure,
    best_variant,
    decide,
    paired_comparison,
)
from sec_rag.pipeline_eval.retrieval_run import RetrievalRun, VariantResult
from sec_rag.pipeline_eval.retrieval_summary import (
    VariantSummary,
    approved_scores,
    summarize_run,
)
from sec_rag.pipeline_eval.settings import (
    Prices,
    StageA,
    StageB,
    StageC,
    StatisticsSettings,
    Sweep,
)
from sec_rag.pipeline_eval.stage_store import StageStore
from sec_rag.pipeline_eval.variants import (
    PRODUCTION,
    ChunkingVariant,
    EmbeddingVariant,
    IndexVariant,
    QueryVariant,
    RerankerVariant,
    Variant,
)

TUNING = "tuning"
CONFIRMATION = "confirmation"
STAGES = ("stage_a", "stage_b", "stage_c")

# Runs ``variants`` over ``cases`` (retrieval cases of one split) and returns the run.
RunVariants = Callable[[Sequence[LoadedCase], Sequence[Variant]], Awaitable[RetrievalRun]]


# --------------------------------------------------------------------------- names


def _chunking_name(chunking: ChunkingVariant) -> str:
    boundary = "b" if chunking.boundary == "block" else "f"
    return f"c{chunking.max_characters}{boundary}{chunking.overlap_characters}"


def _embedding_name(embedding: EmbeddingVariant) -> str:
    return f"{embedding.model}-{embedding.dimensions}"


def _query_name(query: QueryVariant) -> str:
    channel = "lex" if query.lexical else "dense"
    reranker = "none" if query.reranker is None else query.reranker.model
    return f"p{query.candidate_pool}-{channel}-{reranker}"


def _same_query(one: QueryVariant, other: QueryVariant) -> bool:
    return (one.candidate_pool, one.passage_limit, one.lexical, one.reranker) == (
        other.candidate_pool, other.passage_limit, other.lexical, other.reranker)


def make_variant(
    production: Variant,
    chunking: ChunkingVariant,
    embedding: EmbeddingVariant,
    query: QueryVariant,
) -> Variant:
    """The variant of these parts, named by what differs from production (``production`` when
    nothing does)."""
    base_index, base_query = production.index, production.query
    same_index = chunking == base_index.chunking and embedding == base_index.embedding
    same_query = _same_query(query, base_query)
    if same_index and same_query:
        return production
    index_parts = [_chunking_name(chunking)]
    if embedding != base_index.embedding:
        index_parts.append(_embedding_name(embedding))
    index_name = PRODUCTION if same_index else ".".join(index_parts)
    query_name = PRODUCTION if same_query else _query_name(query)
    name_parts = [*index_parts, *([] if same_query else [query_name])]
    return Variant(
        name=".".join(name_parts),
        index=base_index if same_index else IndexVariant(
            name=index_name, chunking=chunking, embedding=embedding),
        query=base_query if same_query else query.model_copy(update={"name": query_name}),
    )


def _distinct(variants: Sequence[Variant]) -> list[Variant]:
    """``variants`` without repeats of the same parts; production first."""
    seen: list[Variant] = []
    for variant in variants:
        if not any(variant.index.chunking == other.index.chunking
                   and variant.index.embedding == other.index.embedding
                   and _same_query(variant.query, other.query) for other in seen):
            seen.append(variant)
    return seen


# --------------------------------------------------------------------------- grids


def stage_a_variants(production: Variant, grid: StageA, window: int) -> list[Variant]:
    """Every chunking of the grid with production's embedding and query settings.

    The overlap is a share of the size, rounded to characters. ``window`` is the window of the
    ``block`` rule; a ``fixed`` chunker keeps production's, which does not change its chunks.
    """
    base = production.index
    variants = [production]
    for size in grid.max_characters:
        for boundary in grid.boundaries:
            for share in grid.overlap_shares:
                chunking = ChunkingVariant(
                    max_characters=size,
                    overlap_characters=round(share * size),
                    boundary=boundary,
                    boundary_window_characters=(
                        window if boundary == "block" else base.chunking.boundary_window_characters),
                )
                variants.append(make_variant(production, chunking, base.embedding,
                                             production.query))
    return _distinct(variants)


def stage_b_variants(
    production: Variant, chunkings: Sequence[ChunkingVariant], grid: StageB
) -> list[Variant]:
    """Every query setting of the grid on each of ``chunkings`` (production's embedding)."""
    reranker_endpoint = _reranker_endpoint(production)
    variants = [production]
    for chunking in chunkings:
        for pool in grid.candidate_pools:
            for lexical in grid.lexical:
                for model in grid.rerankers:
                    if pool < production.query.passage_limit:
                        continue  # a pool below the passage limit is no valid query setting
                    query = QueryVariant(
                        name=PRODUCTION,  # renamed by make_variant when it differs
                        candidate_pool=pool,
                        passage_limit=production.query.passage_limit,
                        lexical=lexical,
                        reranker=None if model is None else RerankerVariant(
                            model=model, endpoint=reranker_endpoint),
                    )
                    variants.append(make_variant(production, chunking,
                                                 production.index.embedding, query))
    return _distinct(variants)


def stage_c_variants(production: Variant, best: Variant, grid: StageC) -> list[Variant]:
    """Every embedding of the grid on ``best``'s chunker with ``best``'s query settings."""
    variants = [production]
    for embedding in grid.embeddings:
        variants.append(make_variant(production, best.index.chunking, embedding, best.query))
    return _distinct(variants)


def _reranker_endpoint(production: Variant) -> str:
    """The endpoint of the hosted reranker: production's (the models of a grid are Voyage's)."""
    if production.query.reranker is None:
        raise ValueError("production has no reranker, so the reranker models of stage B have "
                         "no endpoint")
    return production.query.reranker.endpoint


# --------------------------------------------------------------------------- results


@dataclass(frozen=True)
class Interval:
    """The paired difference of a variant to production: mean and bootstrap interval."""

    mean_difference: float
    lower: float
    upper: float
    clusters: int
    queries: int


@dataclass(frozen=True)
class StageResult:
    name: str
    split: str
    variants: tuple[Variant, ...]
    run: RetrievalRun
    summaries: tuple[VariantSummary, ...]
    # Per variant that ran, its paired difference to production on this split (None for
    # production itself, or when the bootstrap cannot be computed).
    intervals: dict[str, Interval | None]
    selected: str | None


@dataclass(frozen=True)
class SweepResult:
    stages: tuple[StageResult, ...]
    selected: Variant | None
    confirmation: StageResult | None
    comparison: dict | None  # the paired comparison of the selected variant on confirmation
    decision: Decision | None
    incomplete: tuple[str, ...]  # why the sweep could not decide

    @property
    def exit_code(self) -> int:
        """0 when the rule decided, 2 when the sweep could not decide."""
        return 0 if self.decision is not None and not self.incomplete else 2


def _filing_cluster(case: LoadedCase) -> str:
    retrieval = case.case
    assert isinstance(retrieval, RetrievalCase)
    return "+".join(sorted(retrieval.filings))


def _interval(
    production: VariantResult,
    variant: VariantResult,
    clusters: dict[str, str],
    settings: StatisticsSettings,
) -> Interval | None:
    base, other = approved_scores(production), approved_scores(variant)
    if not base or set(base) != set(other):
        return None
    try:
        result = paired_comparison(
            base, other, clusters, replicates=settings.bootstrap_replicates, seed=settings.seed,
            confidence=settings.confidence)
    except ValueError:  # fewer than two filings
        return None
    return Interval(result["mean_difference"], result["lower"], result["upper"],
                    result["clusters"], result["queries"])


async def _run_stage(
    name: str,
    split: str,
    cases: Sequence[LoadedCase],
    variants: Sequence[Variant],
    run_variants: RunVariants,
    statistics_settings: StatisticsSettings,
    prices: Prices,
    store: StageStore | None = None,
) -> StageResult:
    stored = None if store is None else store.load(name, variants)
    run = await run_variants(cases, variants) if stored is None else stored
    results = {result.name: result for result in run.variants}
    clusters = {case.id: _filing_cluster(case) for case in cases}
    production = results[PRODUCTION]
    intervals = {
        result.name: (None if result.name == PRODUCTION or result.status != "ok"
                      or production.status != "ok"
                      else _interval(production, result, clusters, statistics_settings))
        for result in run.variants
    }
    scores = {
        result.name: approved_scores(result)
        for result in run.variants if result.status == "ok" and approved_scores(result)
    }
    selected = best_variant(scores) if PRODUCTION in scores else None
    finished = (selected is not None if split == TUNING
                else all(result.status == "ok" for result in run.variants))
    if store is not None and stored is None and finished:
        store.save(name, variants, run)
    return StageResult(name, split, tuple(variants), run,
                       summarize_run(run, variants, cases, prices), intervals, selected)


def _split(cases: Sequence[LoadedCase], split: str) -> tuple[LoadedCase, ...]:
    return tuple(case for case in cases
                 if isinstance(case.case, RetrievalCase) and case.case.split == split)


async def run_sweep(
    *,
    production: Variant,
    cases: Sequence[LoadedCase],
    grid: Sweep,
    boundary_window_characters: int,
    run_variants: RunVariants,
    rule: DecisionRule,
    statistics_settings: StatisticsSettings,
    prices: Prices,
    store: StageStore | None = None,
) -> SweepResult:
    """Run stages A, B and C on the tuning split, then the decision on the confirmation split.

    ``cases`` are the retrieval cases of the run; only their tuning cases reach a stage, and
    only their confirmation cases reach the one confirmation run, which follows the last
    selection.
    """
    tuning, confirmation = _split(cases, TUNING), _split(cases, CONFIRMATION)
    if not any(case.approved for case in tuning):
        return SweepResult((), None, None, None, None,
                           ("no approved retrieval case of the tuning split",))
    if not any(case.approved for case in confirmation):
        return SweepResult((), None, None, None, None,
                           ("no approved retrieval case of the confirmation split",))

    stages: list[StageResult] = []

    async def stage(name: str, variants: Sequence[Variant]) -> StageResult | None:
        result = await _run_stage(name, TUNING, tuning, variants, run_variants,
                                  statistics_settings, prices, store)
        stages.append(result)
        return result if result.selected is not None else None

    def stopped(name: str) -> SweepResult:
        return SweepResult(tuple(stages), None, None, None, None, (
            f"{name}: production did not run or no variant scored an approved case, so no "
            "variant could be selected",))

    first = await stage("stage_a", stage_a_variants(production, grid.stage_a,
                                                    boundary_window_characters))
    if first is None:
        return stopped("stage_a")
    best_a = _variant(first, first.selected)
    chunkings = [production.index.chunking]
    if best_a.index.chunking != production.index.chunking:
        chunkings.append(best_a.index.chunking)
    second = await stage("stage_b", stage_b_variants(production, chunkings, grid.stage_b))
    if second is None:
        return stopped("stage_b")
    best_b = _variant(second, second.selected)
    third = await stage("stage_c", stage_c_variants(production, best_b, grid.stage_c))
    if third is None:
        return stopped("stage_c")
    selected = _variant(third, third.selected)

    # The one evaluation on the confirmation split.
    finalists = [production] if selected.name == PRODUCTION else [production, selected]
    final = await _run_stage(CONFIRMATION, CONFIRMATION, confirmation, finalists, run_variants,
                             statistics_settings, prices, store)
    results = {result.name: result for result in final.run.variants}
    not_run = [result.name for result in final.run.variants if result.status != "ok"]
    if not_run:
        return SweepResult(tuple(stages), selected, final, None, None, (
            f"confirmation: {', '.join(not_run)} did not run",))
    base = approved_scores(results[PRODUCTION])
    chosen = approved_scores(results[selected.name])
    clusters = {case.id: _filing_cluster(case) for case in confirmation}
    try:
        comparison = paired_comparison(
            base, chosen, clusters, replicates=statistics_settings.bootstrap_replicates,
            seed=statistics_settings.seed, confidence=statistics_settings.confidence)
    except ValueError as failure:
        return SweepResult(tuple(stages), selected, final, None, None, (
            f"confirmation: the paired comparison cannot be computed: {failure}",))
    summaries = {summary.name: summary for summary in final.summaries}
    variant, base_summary = summaries[selected.name], summaries[PRODUCTION]
    decision = decide(
        comparison,
        latency_p95=Measure(_p95(variant), _p95(base_summary)),
        query_cost=Measure(variant.costs.per_query, base_summary.costs.per_query),
        index_cost=Measure(variant.costs.per_indexed_filing,
                           base_summary.costs.per_indexed_filing),
        rule=rule,
    )
    return SweepResult(tuple(stages), selected, final, comparison, decision, ())


def _variant(stage: StageResult, name: str | None) -> Variant:
    return next(variant for variant in stage.variants if variant.name == name)


def _p95(summary: VariantSummary) -> float | None:
    return None if summary.latency is None else summary.latency.p95
