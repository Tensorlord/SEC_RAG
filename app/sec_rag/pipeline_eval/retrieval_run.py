"""The retrieval run: build index variants from the frozen corpus, query them per case.

For each distinct index variant the run builds one collection from the frozen corpus (each filing
is parsed once per run, whatever the number of variants; each is embedded once per index variant)
and then asks it every case with each query variant that belongs to it, scoped as production
scopes an ``evidence search``: the case's accessions and the generations published for them. It
records per case and variant the ranked passages, the metrics, the stage latencies and the
provider usage, and per index variant the build time per stage and the embedding tokens.

The run reads the corpus only through :class:`FrozenCorpus` (local files pinned by hash); it holds
no fetcher and sends no SEC request.

A collection is named by the variant's digest (see :meth:`IndexVariant.digest`). A record next to
the reports (``<digest>.json``) lists the filings the collection holds with the hash of the parsed
text each was built from and its chunk count; a later run reuses a filing whose record matches its
pin and whose chunks the index still counts, and rebuilds any other. A variant whose provider call
still fails after the configured attempts is reported ``not_run`` and the run goes on; a failure
of the index, of the corpus or of a variant description is not a provider failure and stops the run.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict
from pydantic.dataclasses import dataclass as validated_dataclass

from sec_rag.pipeline.chunk_index import (
    ChunkFilters,
    ChunkIndex,
    ChunkRecord,
    IndexVerificationFailed,
)
from sec_rag.pipeline.embedder import Embedder, EmbeddingError
from sec_rag.pipeline.provider_usage import reported_tokens, total_tokens
from sec_rag.pipeline.reranker import RerankCandidate, Reranker, RerankerUnavailable
from sec_rag.pipeline.retrieval import EvidenceStages, RetrievalTimeout, search_evidence
from sec_rag.pipeline_eval.cases import LoadedCase, RetrievalCase
from sec_rag.pipeline_eval.corpus import FrozenCorpus
from sec_rag.pipeline_eval.retrieval_metrics import CaseMetrics, Span, mean_metrics, score_case
from sec_rag.pipeline_eval.variants import (
    IndexVariant,
    RerankerVariant,
    Variant,
    build_variant_embedder,
    build_variant_reranker,
)
from sec_rag.validated_json import FirstVersion, InvalidDocument, parse_document, read_text

COLLECTION_PREFIX = "eval_"
_COLLECTION_DIGEST_CHARACTERS = 24
# A provider that answers wrongly or too slowly; the adapters raise these (no detail of the provider).
_PROVIDER_FAILURES = (EmbeddingError, RetrievalTimeout)

Status = Literal["ok", "not_run"]
_T = TypeVar("_T")


class RunError(RuntimeError):
    """The run cannot continue: a description or a record is unusable, or a stage found the
    filings inconsistent."""


@dataclass(frozen=True)
class RetryPolicy:
    """A provider call is tried ``attempts`` times in all; after the n-th failure the run waits
    ``backoff_seconds * 2 ** (n - 1)``."""

    attempts: int
    backoff_seconds: float

    def __post_init__(self) -> None:
        if type(self.attempts) is not int or self.attempts < 1:
            raise ValueError("attempts must be a positive integer")
        if not isinstance(self.backoff_seconds, int | float) or self.backoff_seconds < 0:
            raise ValueError("backoff_seconds must not be negative")


@dataclass(frozen=True)
class Scoring:
    """The arguments of the metrics."""

    budget_characters: int
    k: int
    coverage_threshold: float


@dataclass(frozen=True)
class Components:
    """What a variant needs from the outside: an embedder per index variant, a reranker per
    reranker description and an index per collection name. Tests pass fakes."""

    embedder: Callable[[IndexVariant], Embedder]
    reranker: Callable[[RerankerVariant], Reranker]
    index: Callable[[str], ChunkIndex]


def production_components(qdrant_url: str) -> Components:
    """The hosted providers and the Qdrant of ``qdrant_url`` (the disposable stack's)."""

    def open_index(collection: str) -> ChunkIndex:
        from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex

        return QdrantChunkIndex(qdrant_url, collection)

    return Components(build_variant_embedder, build_variant_reranker, open_index)


# --------------------------------------------------------------------------- results


@validated_dataclass(frozen=True, config=ConfigDict(extra="forbid", strict=True))
class FilingBuild:
    """One filing in a collection, and what building it cost."""

    accession: str
    parsed_sha256: str
    chunks: int
    characters: int
    embedding_tokens: int | None  # as the provider reported them
    chunk_seconds: float
    embed_seconds: float
    write_seconds: float
    verify_seconds: float
    reused: bool


@dataclass(frozen=True)
class IndexBuild:
    """The build of one collection. The totals cover every filing the collection holds for this
    run, those built earlier (``reused``) included, so they describe the index."""

    name: str
    digest: str
    collection: str
    status: Status
    reason: str | None
    filings: tuple[FilingBuild, ...]
    chunks: int
    embedding_tokens: int | None
    chunk_seconds: float
    embed_seconds: float
    write_seconds: float
    verify_seconds: float


@dataclass(frozen=True)
class Passage:
    accession: str
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    approved: bool
    passages: tuple[Passage, ...]  # best first
    metrics: CaseMetrics
    stages: EvidenceStages
    attempts: int  # tries of the search; more than one means a provider failed and was retried
    reranker_fallback: bool  # the reranker failed; the passages are in the index's order


@dataclass(frozen=True)
class VariantResult:
    name: str
    index_variant: str
    query_variant: str
    status: Status
    reason: str | None
    cases: tuple[CaseResult, ...]
    # The mean over the approved cases (None when none is approved or the variant did not run).
    metrics: CaseMetrics | None
    approved_cases: int
    embedding_tokens: int | None  # query embedding tokens summed over the cases; None if any unknown
    rerank_tokens: int | None
    reranker_fallbacks: int


@dataclass(frozen=True)
class RetrievalRun:
    parser_version: str
    parse_seconds: dict[str, float]  # per filing, once per run
    builds: tuple[IndexBuild, ...]
    variants: tuple[VariantResult, ...]  # in the order they were asked for


# --------------------------------------------------------------------------- build records


class BuildRecordError(InvalidDocument):
    """A build record cannot be used."""


class _BuildFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    version: FirstVersion
    digest: str
    filings: tuple[FilingBuild, ...]


def collection_name(digest: str) -> str:
    return f"{COLLECTION_PREFIX}{digest[:_COLLECTION_DIGEST_CHARACTERS]}"


def generation_of(accession: str) -> str:
    """The generation a filing's chunks carry; one collection holds one build of each filing."""
    return f"eval-{accession}"


class _BuildRecords:
    def __init__(self, directory: Path, digest: str) -> None:
        self._path = directory / f"{digest}.json"
        self._digest = digest
        self._filings: dict[str, FilingBuild] = {}
        if self._path.exists():
            document, _ = parse_document(
                _BuildFile, read_text(self._path, BuildRecordError), str(self._path), BuildRecordError
            )
            if document.digest != self._digest:
                raise BuildRecordError(f"{self._path}: digest: does not match the file name")
            self._filings = {filing.accession: filing for filing in document.filings}

    def get(self, accession: str) -> FilingBuild | None:
        return self._filings.get(accession)

    def save(self, filing: FilingBuild) -> None:
        self._filings[filing.accession] = replace(filing, reused=False)
        document = _BuildFile(
            version=1, digest=self._digest, filings=tuple(self._filings.values())
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_name(self._path.name + ".tmp")
        temporary.write_text(
            json.dumps(document.model_dump(mode="json"), indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temporary, self._path)


# --------------------------------------------------------------------------- retries


async def _with_retries(
    call: Callable[[], Awaitable[_T]],
    retry: RetryPolicy,
    sleep: Callable[[float], Awaitable[None]],
    failures: tuple[type[BaseException], ...],
) -> tuple[_T, int]:
    """The result of ``call`` and the number of tries; the last failure is raised."""
    for attempt in range(1, retry.attempts + 1):
        try:
            return await call(), attempt
        except failures:
            if attempt == retry.attempts:
                raise
            await sleep(retry.backoff_seconds * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


class _RecordingReranker:
    """Retries the reranker like the other providers and counts the calls that still failed:
    ``search_evidence`` then falls back to the index's order, which the run must show."""

    def __init__(
        self, inner: Reranker, retry: RetryPolicy, sleep: Callable[[float], Awaitable[None]]
    ) -> None:
        self._inner = inner
        self._retry = retry
        self._sleep = sleep
        self.fallbacks = 0

    async def rerank(self, query: str, candidates: Sequence[RerankCandidate]):
        try:
            ranked, _ = await _with_retries(
                lambda: self._inner.rerank(query, candidates),
                self._retry,
                self._sleep,
                (RerankerUnavailable,),
            )
        except RerankerUnavailable:
            self.fallbacks += 1
            raise
        return ranked

    async def aclose(self) -> None:
        await _close(self._inner)


async def _close(resource: object) -> None:
    for name in ("aclose", "close"):
        method = getattr(resource, name, None)
        if method is not None:
            outcome = method()
            if inspect.isawaitable(outcome):
                await outcome
            return


# --------------------------------------------------------------------------- build


async def _build_index(
    *,
    variant: IndexVariant,
    digest: str,
    corpus: FrozenCorpus,
    accessions: Sequence[str],
    index: ChunkIndex,
    embedder: Embedder,
    records: _BuildRecords,
    retry: RetryPolicy,
    sleep: Callable[[float], Awaitable[None]],
    clock: Callable[[], float],
) -> IndexBuild:
    chunker = variant.chunker()
    filings: list[FilingBuild] = []
    failure: str | None = None
    await index.initialize(vector_size=embedder.dimensions)
    for accession in accessions:
        entry = corpus.filing(accession)
        assert entry.pin is not None  # FrozenCorpus refuses a filing without its pin
        generation = generation_of(accession)
        recorded = records.get(accession)
        if (
            recorded is not None
            and recorded.parsed_sha256 == entry.pin.parsed_sha256
            and await index.verify(generation, expected_count=recorded.chunks)
        ):
            filings.append(replace(recorded, reused=True))
            continue

        parsed = corpus.parsed_filing(accession)
        # A generation left by a build that stopped half way must not mix with this one.
        await index.delete_generation(generation)
        started = clock()
        chunks = chunker.chunk(parsed)
        chunk_seconds = clock() - started
        if not chunks:
            raise RunError(f"{accession}: the chunker produced no chunk")

        started = clock()
        try:
            vectors, _ = await _with_retries(
                partial(embedder.embed_documents, [chunk.text for chunk in chunks]),
                retry,
                sleep,
                _PROVIDER_FAILURES,
            )
        except _PROVIDER_FAILURES as exc:
            failure = f"embedding {accession} failed after {retry.attempts} attempts: {exc}"
            break
        embed_seconds = clock() - started
        if len(vectors) != len(chunks) or any(len(v) != embedder.dimensions for v in vectors):
            raise RunError(f"{accession}: the embedder returned vectors that do not fit the chunks")

        records_to_write = [
            ChunkRecord(
                generation=generation,
                accession=accession,
                start=chunk.start,
                end=chunk.end,
                label=chunk.label,
                text=chunk.text,
                vector=tuple(vector),
                cik=entry.cik,
                form=entry.form,
                year=entry.year,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        started = clock()
        await index.write(records_to_write)
        write_seconds = clock() - started
        started = clock()
        if not await index.verify(generation, expected_count=len(records_to_write)):
            raise IndexVerificationFailed(f"{accession}: the written chunks failed verification")
        verify_seconds = clock() - started

        built = FilingBuild(
            accession=accession,
            parsed_sha256=entry.pin.parsed_sha256,
            chunks=len(chunks),
            characters=sum(len(chunk.text) for chunk in chunks),
            embedding_tokens=reported_tokens(vectors),
            chunk_seconds=chunk_seconds,
            embed_seconds=embed_seconds,
            write_seconds=write_seconds,
            verify_seconds=verify_seconds,
            reused=False,
        )
        records.save(built)
        filings.append(built)

    return IndexBuild(
        name=variant.name,
        digest=digest,
        collection=collection_name(digest),
        status="ok" if failure is None else "not_run",
        reason=failure,
        filings=tuple(filings),
        chunks=sum(f.chunks for f in filings),
        embedding_tokens=total_tokens(f.embedding_tokens for f in filings),
        chunk_seconds=sum(f.chunk_seconds for f in filings),
        embed_seconds=sum(f.embed_seconds for f in filings),
        write_seconds=sum(f.write_seconds for f in filings),
        verify_seconds=sum(f.verify_seconds for f in filings),
    )


# --------------------------------------------------------------------------- query


def _not_run(variant: Variant, reason: str) -> VariantResult:
    return VariantResult(
        name=variant.name,
        index_variant=variant.index.name,
        query_variant=variant.query.name,
        status="not_run",
        reason=reason,
        cases=(),
        metrics=None,
        approved_cases=0,
        embedding_tokens=None,
        rerank_tokens=None,
        reranker_fallbacks=0,
    )


async def _query_variant(
    *,
    variant: Variant,
    cases: Sequence[LoadedCase],
    index: ChunkIndex,
    embedder: Embedder,
    reranker: _RecordingReranker | None,
    scoring: Scoring,
    retry: RetryPolicy,
    sleep: Callable[[float], Awaitable[None]],
    clock: Callable[[], float],
) -> VariantResult:
    query = variant.query
    results: list[CaseResult] = []
    for loaded in cases:
        case = loaded.case
        assert isinstance(case, RetrievalCase)
        # As the service's ``evidence search`` scopes a request: its accessions, and for each the
        # generation of its newest ready job (here the one generation of the build).
        scope = ChunkFilters(accessions=tuple(case.filings))
        published = {accession: generation_of(accession) for accession in case.filings}
        fallbacks_before = reranker.fallbacks if reranker is not None else 0
        try:
            hits, attempts = await _with_retries(
                partial(
                    search_evidence,
                    case.question,
                    embedder=embedder,
                    index=index,
                    reranker=reranker,
                    candidate_pool=query.candidate_pool,
                    passage_limit=query.passage_limit,
                    lexical=query.lexical,
                    filters=scope,
                    allowed_accessions=set(case.filings),
                    published_generations=published,
                    clock=clock,
                ),
                retry,
                sleep,
                _PROVIDER_FAILURES,
            )
        except _PROVIDER_FAILURES as exc:
            return _not_run(
                variant, f"case {case.id} failed after {retry.attempts} attempts: {exc}"
            )
        passages = tuple(
            Passage(hit.chunk.accession, hit.chunk.start, hit.chunk.end, hit.chunk.label)
            for hit in hits
        )
        items = [
            [Span(a.accession, a.start, a.end) for a in item.alternatives] for item in case.evidence
        ]
        metrics = score_case(
            [Span(p.accession, p.start, p.end) for p in passages],
            items,
            budget_characters=scoring.budget_characters,
            k=scoring.k,
            coverage_threshold=scoring.coverage_threshold,
        )
        results.append(
            CaseResult(
                case_id=case.id,
                approved=loaded.approved,
                passages=passages,
                metrics=metrics,
                stages=hits.stages,
                attempts=attempts,
                reranker_fallback=reranker is not None and reranker.fallbacks > fallbacks_before,
            )
        )

    counted = [r.metrics for r in results if r.approved]
    return VariantResult(
        name=variant.name,
        index_variant=variant.index.name,
        query_variant=variant.query.name,
        status="ok",
        reason=None,
        cases=tuple(results),
        metrics=mean_metrics(counted) if counted else None,
        approved_cases=len(counted),
        embedding_tokens=total_tokens(r.stages.embedding_tokens for r in results),
        # A case without a reranker call, or whose call failed, spent no rerank tokens.
        rerank_tokens=total_tokens(
            0 if query.reranker is None or r.reranker_fallback or r.stages.rerank_seconds is None
            else r.stages.rerank_tokens
            for r in results
        ),
        reranker_fallbacks=sum(r.reranker_fallback for r in results),
    )


# --------------------------------------------------------------------------- run


async def run_retrieval(
    *,
    corpus: FrozenCorpus,
    cases: Sequence[LoadedCase],
    variants: Sequence[Variant],
    components: Components,
    scoring: Scoring,
    retry: RetryPolicy,
    build_records: Path,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> RetrievalRun:
    """Build the index variants of ``variants`` over the filings ``cases`` name, and run every
    case with each variant.

    ``cases`` are retrieval cases; an unapproved or changed case runs and is listed but does not
    count in a variant's mean. ``build_records`` is the directory of the build records. A
    ``CorpusError`` (a filing that no longer matches its pin) or an index failure ends the run.
    """
    if not cases or not variants:
        raise RunError("a run needs at least one case and one variant")
    if any(not isinstance(case.case, RetrievalCase) for case in cases):
        raise RunError("the retrieval run takes retrieval cases only")
    names = [variant.name for variant in variants]
    if len(set(names)) != len(names):
        raise RunError("variant names must differ")

    accessions = sorted({accession for loaded in cases for accession in loaded.case.filings})
    parse_seconds: dict[str, float] = {}
    for accession in accessions:
        started = clock()
        corpus.parsed_filing(accession)  # refuses a filing that does not match its pin
        parse_seconds[accession] = clock() - started

    groups: dict[str, list[Variant]] = {}
    for variant in variants:
        groups.setdefault(variant.index.digest(corpus.parser_version), []).append(variant)

    builds: list[IndexBuild] = []
    results: dict[str, VariantResult] = {}
    for digest, group in groups.items():
        index_variant = group[0].index
        embedder = components.embedder(index_variant)
        index = components.index(collection_name(digest))
        try:
            build = await _build_index(
                variant=index_variant,
                digest=digest,
                corpus=corpus,
                accessions=accessions,
                index=index,
                embedder=embedder,
                records=_BuildRecords(build_records, digest),
                retry=retry,
                sleep=sleep,
                clock=clock,
            )
            builds.append(build)
            for variant in group:
                if build.status != "ok":
                    results[variant.name] = _not_run(variant, f"index build failed: {build.reason}")
                    continue
                reranker_spec = variant.query.reranker
                reranker = (
                    None
                    if reranker_spec is None
                    else _RecordingReranker(components.reranker(reranker_spec), retry, sleep)
                )
                try:
                    results[variant.name] = await _query_variant(
                        variant=variant,
                        cases=cases,
                        index=index,
                        embedder=embedder,
                        reranker=reranker,
                        scoring=scoring,
                        retry=retry,
                        sleep=sleep,
                        clock=clock,
                    )
                finally:
                    if reranker is not None:
                        await reranker.aclose()
        finally:
            await _close(embedder)
            await _close(index)

    return RetrievalRun(
        parser_version=corpus.parser_version,
        parse_seconds=parse_seconds,
        builds=tuple(builds),
        variants=tuple(results[name] for name in names),
    )
