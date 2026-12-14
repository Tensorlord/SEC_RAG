"""The retrieval run over fake providers and the in-memory index.

The corpus is two filings of four 30-character lines, one keyword per line. The fake embedder
maps a text to the counts of the keywords in it, so the question ``alpha`` is nearest to the chunk
that holds the line ``alpha fact line``; the expected passages follow from that, by hand.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Sequence

import pytest

from sec_rag.case_approval import content_sha256
from sec_rag.pipeline.chunk_index import ChunkFilters, InMemoryChunkIndex
from sec_rag.pipeline.embedder import EmbeddedVectors, EmbeddingError, validated_texts
from sec_rag.pipeline.parser import FilingSection, ParsedFiling
from sec_rag.pipeline.reranker import RankedCandidates, RerankCandidate, RerankerUnavailable
from sec_rag.pipeline.stage_events import count_sec_requests
from sec_rag.pipeline_eval.cases import load_cases
from sec_rag.pipeline_eval.corpus import CorpusParser
from sec_rag.pipeline_eval.retrieval_run import (
    BuildRecordError,
    Components,
    RetryPolicy,
    Scoring,
    collection_name,
    generation_of,
    run_retrieval,
)
from sec_rag.pipeline_eval.variants import (
    ChunkingVariant,
    EmbeddingVariant,
    IndexVariant,
    QueryVariant,
    RerankerVariant,
    Variant,
)
from tests.pipeline_eval_support import (
    ACCESSION_A,
    ACCESSION_B,
    freeze_corpus,
    frozen,
    retrieval_case,
    span,
    write_cases,
)

WORDS_A = ("alpha", "bravo", "charlie", "delta")
WORDS_B = ("echo", "foxtrot", "golf", "hotel")
VOCABULARY = WORDS_A + WORDS_B
LINE = 30


def line(word: str) -> str:
    return f"{word} fact line".ljust(LINE - 1) + "\n"


TEXT_A = "".join(line(word) for word in WORDS_A)
TEXT_B = "".join(line(word) for word in WORDS_B)
SCORING = Scoring(budget_characters=12_000, k=1, coverage_threshold=0.8)
RETRY = RetryPolicy(attempts=3, backoff_seconds=0.5)


# ---------------------------------------------------------------- doubles


class SectionParser:
    """Parses a filing into one section; counts the parses of each accession."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def parse(self, raw: bytes, metadata) -> ParsedFiling:
        self.calls.append(metadata["accession"])
        text = raw.decode("utf-8")
        return ParsedFiling(
            accession=metadata["accession"],
            source=text,
            sections=(FilingSection("Item 1", 0, len(text)),),
            metadata=metadata,
        )


class KeywordEmbedder:
    """One dimension per keyword (plus a constant), the vector of a text counts its keywords;
    reports one token per word. Fails the first ``document_failures`` / ``query_failures`` calls."""

    provider = "fake"
    model = "keywords"
    dimensions = len(VOCABULARY) + 1

    def __init__(self, *, document_failures: float = 0, query_failures: float = 0) -> None:
        self.document_failures = document_failures
        self.query_failures = query_failures
        self.document_calls: list[list[str]] = []
        self.query_calls: list[list[str]] = []

    def _vectors(self, texts: Sequence[str]) -> EmbeddedVectors:
        batch = validated_texts(texts)
        vectors = [
            [float(text.lower().split().count(word)) for word in VOCABULARY] + [0.1] for text in batch
        ]
        return EmbeddedVectors(vectors, tokens=sum(len(text.split()) for text in batch))

    async def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        if len(self.document_calls) <= self.document_failures:
            raise EmbeddingError("Embedding provider request failed")
        return self._vectors(texts)

    async def embed_queries(self, texts):
        self.query_calls.append(list(texts))
        if len(self.query_calls) <= self.query_failures:
            raise EmbeddingError("Embedding provider request failed")
        return self._vectors(texts)


class ReversingReranker:
    """Puts the candidates in reverse order and reports ten tokens per candidate."""

    def __init__(self, *, failures: float = 0) -> None:
        self.failures = failures
        self.calls = 0

    async def rerank(self, query: str, candidates: Sequence[RerankCandidate]):
        self.calls += 1
        if self.calls <= self.failures:
            raise RerankerUnavailable("reranker is unavailable")
        return RankedCandidates(reversed(candidates), tokens=10 * len(candidates))


class SpyIndex(InMemoryChunkIndex):
    def __init__(self) -> None:
        super().__init__()
        self.searches: list[tuple[ChunkFilters, int, str | None]] = []

    async def search(self, vector, *, filters, limit, lexical_query=None):
        self.searches.append((filters, limit, lexical_query))
        return await super().search(vector, filters=filters, limit=limit, lexical_query=lexical_query)


class Stack:
    """Embedders per index variant name, rerankers per model and indexes per collection, kept so
    that a test can look at them and a second run can find what the first one built."""

    def __init__(self, **embedders: KeywordEmbedder) -> None:
        self.embedders: dict[str, KeywordEmbedder] = embedders
        self.rerankers: dict[str, ReversingReranker] = {}
        self.indexes: dict[str, SpyIndex] = {}
        self.slept: list[float] = []

    def components(self) -> Components:
        def embedder(variant: IndexVariant):
            return self.embedders.setdefault(variant.name, KeywordEmbedder())

        def reranker(variant: RerankerVariant):
            return self.rerankers.setdefault(variant.model, ReversingReranker())

        def index(collection: str):
            return self.indexes.setdefault(collection, SpyIndex())

        return Components(embedder, reranker, index)

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)


# ---------------------------------------------------------------- builders


def index_variant(name: str, max_characters: int, **embedding) -> IndexVariant:
    return IndexVariant(
        name=name,
        chunking=ChunkingVariant(
            max_characters=max_characters, overlap_characters=0, boundary="fixed",
            boundary_window_characters=5),
        embedding=EmbeddingVariant(
            provider="openai", model=embedding.get("model", "keywords"),
            dimensions=KeywordEmbedder.dimensions, endpoint=None, output_dimension_supported=None),
    )


SMALL = index_variant("small", LINE)  # one chunk per line
WIDE = index_variant("wide", 2 * LINE)  # two lines per chunk
PLAIN = QueryVariant(name="plain", candidate_pool=3, passage_limit=2, lexical=False, reranker=None)
RERANKED = QueryVariant(
    name="reranked", candidate_pool=4, passage_limit=2, lexical=False,
    reranker=RerankerVariant(model="reverse", endpoint="https://rerank.example/v1"))


def variant(index: IndexVariant, query: QueryVariant) -> Variant:
    return Variant(name=f"{index.name}-{query.name}", index=index, query=query)


R1 = retrieval_case(
    id="R1", question="alpha", filings=[ACCESSION_A],
    evidence=[{"alternatives": [span(ACCESSION_A, TEXT_A, line("alpha"))]}])
R2 = retrieval_case(
    id="R2", question="golf", filings=[ACCESSION_A, ACCESSION_B],
    evidence=[{"alternatives": [span(ACCESSION_B, TEXT_B, line("golf"))]}])
R3 = retrieval_case(
    id="R3", question="echo", filings=[ACCESSION_B],
    evidence=[{"alternatives": [span(ACCESSION_B, TEXT_B, line("echo"))]}])


def approval_of(case):
    return {case["id"]: {"date": "2026-12-01", "content_sha256": content_sha256(case)}}


class Corpus:
    """A frozen corpus of the two filings, the cases loaded from it and a fresh corpus object
    for each run (so that every run parses afresh)."""

    def __init__(self, tmp_path, cases=(R1, R2, R3), approved=None):
        self.parser = SectionParser()
        parser = CorpusParser(self.parser, "parser-1")
        self.cases_directory, self.manifest, self.root, _ = freeze_corpus(
            tmp_path, {ACCESSION_A: TEXT_A, ACCESSION_B: TEXT_B}, parser)
        approved = cases if approved is None else approved
        approvals = {"version": 1, "approvals": {}}
        for case in approved:
            approvals["approvals"] |= approval_of(case)
        write_cases(self.cases_directory, approvals=approvals, retrieval=list(cases))
        self.cases = load_cases(
            self.cases_directory, frozen(self.manifest, self.root, parser)).cases
        self.parser.calls.clear()
        self.build_records = tmp_path / "builds"

    def fresh(self):
        return frozen(self.manifest, self.root, CorpusParser(self.parser, "parser-1"))


def run(corpus: Corpus, stack: Stack, variants, *, retry=RETRY):
    return asyncio.run(
        run_retrieval(
            corpus=corpus.fresh(), cases=corpus.cases, variants=variants,
            components=stack.components(), scoring=SCORING, retry=retry,
            build_records=corpus.build_records, sleep=stack.sleep))


def by_name(run_result):
    return {item.name: item for item in run_result.variants}


# ---------------------------------------------------------------- builds


def test_two_index_variants_give_two_builds_with_each_filing_parsed_once(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    with count_sec_requests() as sec_requests:
        result = run(corpus, stack, [variant(SMALL, PLAIN), variant(WIDE, PLAIN)])

    assert sorted(corpus.parser.calls) == [ACCESSION_A, ACCESSION_B]  # once each, not once per variant
    assert set(result.parse_seconds) == {ACCESSION_A, ACCESSION_B}
    assert [build.name for build in result.builds] == ["small", "wide"]
    assert len(stack.indexes) == 2 and len({build.collection for build in result.builds}) == 2
    # One embedding call per filing and index variant.
    for name in ("small", "wide"):
        assert [len(call) for call in stack.embedders[name].document_calls] == (
            [4, 4] if name == "small" else [2, 2])
    small, wide = result.builds
    assert (small.chunks, wide.chunks) == (8, 4)
    assert (small.embedding_tokens, wide.embedding_tokens) == (24, 24)  # three words a line
    assert sec_requests.count == 0  # the run reads the frozen corpus only


def test_query_variants_reuse_the_build_of_their_index_variant(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    result = run(corpus, stack, [variant(SMALL, PLAIN), variant(SMALL, RERANKED), variant(WIDE, PLAIN)])

    assert [build.name for build in result.builds] == ["small", "wide"]
    assert len(stack.embedders["small"].document_calls) == 2  # two filings, built once for two variants
    assert [item.status for item in result.variants] == ["ok", "ok", "ok"]
    assert [item.name for item in result.variants] == ["small-plain", "small-reranked", "wide-plain"]


def test_variants_with_equal_index_parameters_share_one_collection(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    twin = index_variant("twin", LINE)  # another name, the same chunks and embedding space
    result = run(corpus, stack, [variant(SMALL, PLAIN), variant(twin, RERANKED)])

    assert len(result.builds) == 1 and len(stack.indexes) == 1


def test_every_build_stage_has_a_time_and_the_collection_is_named_by_the_digest(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    ticks = iter(range(1000))
    result = asyncio.run(run_retrieval(
        corpus=corpus.fresh(), cases=corpus.cases, variants=[variant(SMALL, PLAIN)],
        components=stack.components(), scoring=SCORING, retry=RETRY,
        build_records=corpus.build_records, clock=lambda: float(next(ticks)), sleep=stack.sleep))

    (build,) = result.builds
    assert build.collection == collection_name(SMALL.digest("parser-1"))
    # The fake clock advances one unit per reading: each stage of a filing takes at least one.
    for filing in build.filings:
        assert min(filing.chunk_seconds, filing.embed_seconds, filing.write_seconds,
                   filing.verify_seconds) >= 1
        assert (filing.chunks, filing.characters) == (4, 4 * LINE)
    assert build.write_seconds == sum(f.write_seconds for f in build.filings)


# ---------------------------------------------------------------- queries


def test_each_case_is_scored_from_its_ranked_passages(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    result = by_name(run(corpus, stack, [variant(SMALL, PLAIN), variant(WIDE, PLAIN)]))

    small = {case.case_id: case for case in result["small-plain"].cases}
    # R1 "alpha": the nearest chunk is the alpha line [0, 30) of A; the second is a tie of the
    # others, broken by the point id (not asserted). Two passages of 30 characters.
    assert small["R1"].passages[0].accession == ACCESSION_A
    assert (small["R1"].passages[0].start, small["R1"].passages[0].end) == (0, 30)
    assert small["R1"].metrics.evidence_recall_at_budget == 1.0
    assert small["R1"].metrics.recall_at_k == 1.0
    assert small["R1"].metrics.reciprocal_rank == 1.0
    assert small["R1"].metrics.returned_characters == 60
    # R2 "golf" over both filings: the golf line is the third of B.
    assert (small["R2"].passages[0].accession, small["R2"].passages[0].start) == (ACCESSION_B, 60)
    # Chunks of two lines: the alpha chunk is [0, 60), 60 characters, and covers the alpha line.
    wide = {case.case_id: case for case in result["wide-plain"].cases}
    assert (wide["R1"].passages[0].start, wide["R1"].passages[0].end) == (0, 60)
    assert wide["R1"].metrics.evidence_recall_at_budget == 1.0
    assert wide["R1"].metrics.returned_characters == 120  # both chunks of A, two passages
    assert small["R1"].stages.candidate_count == 3 and small["R1"].stages.passage_count == 2


def test_the_variant_metrics_are_the_mean_over_the_approved_cases(tmp_path):
    corpus = Corpus(tmp_path, approved=(R1, R3))  # R2 was never approved
    result = by_name(run(corpus, Stack(), [variant(SMALL, PLAIN)]))["small-plain"]

    assert [(case.case_id, case.approved) for case in result.cases] == [
        ("R1", True), ("R2", False), ("R3", True)]  # R2 runs and is listed
    assert result.approved_cases == 2
    assert result.metrics.returned_characters == 60  # the mean of R1 and R3 only


def test_a_case_is_asked_with_the_scope_of_the_service(tmp_path):
    stack = Stack()
    # "golf" occurs only in B, which the collection holds, but the case names filing A only.
    scoped = retrieval_case(
        id="S1", question="golf", filings=[ACCESSION_A],
        evidence=[{"alternatives": [span(ACCESSION_A, TEXT_A, line("delta"))]}])
    corpus = Corpus(tmp_path, cases=(R2, scoped))
    result = by_name(run(corpus, stack, [variant(SMALL, PLAIN)]))["small-plain"]

    case = {item.case_id: item for item in result.cases}["S1"]
    assert {passage.accession for passage in case.passages} == {ACCESSION_A}
    (index,) = stack.indexes.values()
    filters = {tuple(f.accessions): f for f, _, _ in index.searches}
    # As ``evidence search`` filters: the request's accessions and, for them, the generations
    # of their published builds; no other field.
    assert filters[(ACCESSION_A,)] == ChunkFilters(
        accessions=(ACCESSION_A,), generations=(generation_of(ACCESSION_A),))
    assert filters[(ACCESSION_A, ACCESSION_B)] == ChunkFilters(
        accessions=(ACCESSION_A, ACCESSION_B),
        generations=(generation_of(ACCESSION_A), generation_of(ACCESSION_B)))


def test_the_query_variant_sets_pool_limit_lexical_and_reranker(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    lexical = QueryVariant(name="lex", candidate_pool=5, passage_limit=1, lexical=True, reranker=None)
    result = by_name(run(corpus, stack, [variant(SMALL, lexical), variant(SMALL, RERANKED)]))

    (index,) = stack.indexes.values()
    assert {(limit, query is not None) for _, limit, query in index.searches} == {(5, True), (4, False)}
    assert all(len(case.passages) == 1 for case in result["small-lex"].cases)
    # The reranker reverses the four candidates of R1 (all chunks of A, the alpha chunk first), so
    # the two passages returned are the last two and miss the alpha line.
    reranked = {case.case_id: case for case in result["small-reranked"].cases}["R1"]
    assert 0 not in [passage.start for passage in reranked.passages]
    assert reranked.metrics.evidence_recall_at_budget == 0.0
    assert stack.rerankers["reverse"].calls == 3


# ---------------------------------------------------------------- usage


def test_usage_is_summed_per_variant_and_per_build(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    result = by_name(run(corpus, stack, [
        variant(SMALL, PLAIN), variant(SMALL, RERANKED), variant(WIDE, RERANKED)]))

    # One word per question, three cases: three query tokens whatever the variant.
    assert [result[name].embedding_tokens for name in result] == [3, 3, 3]
    assert result["small-plain"].rerank_tokens == 0  # no reranker, no tokens
    # Pool 4: R1 and R3 have four chunks in their one filing; R2 takes four of eight; ten tokens each.
    assert result["small-reranked"].rerank_tokens == 10 * (4 + 4 + 4)
    # Chunks of two lines: two chunks in one filing, four in two; capped by the pool of 4.
    assert result["wide-reranked"].rerank_tokens == 10 * (2 + 4 + 2)


def test_unreported_usage_is_unknown_not_zero(tmp_path):
    class Silent(KeywordEmbedder):
        def _vectors(self, texts):
            return [[1.0] * 3 + [0.0] * (self.dimensions - 3) for _ in texts]

    corpus, stack = Corpus(tmp_path), Stack(small=Silent())
    result = run(corpus, stack, [variant(SMALL, PLAIN)])

    assert result.builds[0].embedding_tokens is None
    assert result.variants[0].embedding_tokens is None


# ---------------------------------------------------------------- provider failures


def test_a_provider_failure_marks_the_variant_not_run_and_the_run_goes_on(tmp_path):
    corpus = Corpus(tmp_path)
    stack = Stack(wide=KeywordEmbedder(document_failures=math.inf))
    result = by_name(run(corpus, stack, [variant(WIDE, PLAIN), variant(SMALL, PLAIN)]))

    assert result["wide-plain"].status == "not_run" and result["wide-plain"].cases == ()
    assert "failed after 3 attempts" in result["wide-plain"].reason
    assert result["small-plain"].status == "ok" and len(result["small-plain"].cases) == 3
    assert len(stack.embedders["wide"].document_calls) == 3  # the attempts, then it gave up
    assert stack.slept == [0.5, 1.0]  # backoff doubles; no wait after the last attempt


def test_a_failed_build_is_reported_with_its_status_and_no_filing(tmp_path):
    corpus = Corpus(tmp_path)
    stack = Stack(wide=KeywordEmbedder(document_failures=math.inf))
    result = run(corpus, stack, [variant(WIDE, PLAIN), variant(WIDE, RERANKED)])

    (build,) = result.builds
    assert (build.status, build.filings) == ("not_run", ())
    assert [item.status for item in result.variants] == ["not_run", "not_run"]
    assert all("index build failed" in item.reason for item in result.variants)


def test_a_transient_failure_is_retried_and_the_variant_runs(tmp_path):
    corpus = Corpus(tmp_path)
    stack = Stack(small=KeywordEmbedder(document_failures=1, query_failures=1))
    result = run(corpus, stack, [variant(SMALL, PLAIN)])

    assert result.variants[0].status == "ok"
    assert [case.attempts for case in result.variants[0].cases] == [2, 1, 1]
    assert stack.slept == [0.5, 0.5]  # one wait after the build's first failure, one after the query's


def test_a_failing_query_embedding_marks_only_that_variant_not_run(tmp_path):
    corpus = Corpus(tmp_path)
    stack = Stack(wide=KeywordEmbedder(query_failures=math.inf))
    result = by_name(run(corpus, stack, [variant(SMALL, PLAIN), variant(WIDE, PLAIN)]))

    assert result["small-plain"].status == "ok"
    assert result["wide-plain"].status == "not_run"
    assert result["wide-plain"].reason.startswith("case R1 failed after 3 attempts")
    assert result["wide-plain"].embedding_tokens is None


def test_a_reranker_that_keeps_failing_is_recorded_as_a_fallback(tmp_path):
    corpus = Corpus(tmp_path)
    stack = Stack()
    stack.rerankers["reverse"] = ReversingReranker(failures=math.inf)
    result = by_name(run(corpus, stack, [variant(SMALL, PLAIN), variant(SMALL, RERANKED)]))

    reranked, plain = result["small-reranked"], result["small-plain"]
    assert result["small-reranked"].status == "ok"
    assert reranked.reranker_fallbacks == 3 and all(case.reranker_fallback for case in reranked.cases)
    assert plain.reranker_fallbacks == 0
    assert stack.rerankers["reverse"].calls == 9  # three attempts for each of the three cases
    # The passages are in the index's order, as the plain variant (same pool and limit but pool 4).
    assert reranked.cases[0].passages[0] == plain.cases[0].passages[0]
    assert reranked.rerank_tokens == 0  # a failed call is not billed as a reported usage


# ---------------------------------------------------------------- reuse


def test_a_second_run_reuses_the_collection_whose_digest_matches(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    first = run(corpus, stack, [variant(SMALL, PLAIN)])
    calls = len(stack.embedders["small"].document_calls)
    second = run(corpus, stack, [variant(SMALL, RERANKED)])

    assert len(stack.embedders["small"].document_calls) == calls  # nothing embedded again
    assert [filing.reused for filing in first.builds[0].filings] == [False, False]
    assert [filing.reused for filing in second.builds[0].filings] == [True, True]
    # The recorded cost of the build is still reported.
    assert second.builds[0].embedding_tokens == first.builds[0].embedding_tokens == 24
    assert second.variants[0].status == "ok"


def test_a_collection_that_no_longer_holds_the_chunks_is_built_again(tmp_path):
    corpus = Corpus(tmp_path)
    run(corpus, Stack(), [variant(SMALL, PLAIN)])  # its index is gone with the stack
    stack = Stack()
    second = run(corpus, stack, [variant(SMALL, PLAIN)])

    assert len(stack.embedders["small"].document_calls) == 2
    assert [filing.reused for filing in second.builds[0].filings] == [False, False]


def test_a_new_digest_builds_a_new_collection(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    run(corpus, stack, [variant(SMALL, PLAIN)])
    other = index_variant("other-model", LINE, model="another-model")
    second = run(corpus, stack, [variant(other, PLAIN)])

    assert len(stack.indexes) == 2
    assert [filing.reused for filing in second.builds[0].filings] == [False, False]


def test_a_filing_whose_pin_changed_is_built_again(tmp_path):
    corpus, stack = Corpus(tmp_path), Stack()
    run(corpus, stack, [variant(SMALL, PLAIN)])
    path = next(corpus.build_records.glob("*.json"))
    document = json.loads(path.read_text(encoding="utf-8"))
    document["filings"][0]["parsed_sha256"] = "0" * 64  # as if built from another parse
    path.write_text(json.dumps(document), encoding="utf-8")
    second = run(corpus, stack, [variant(SMALL, PLAIN)])

    assert [filing.reused for filing in second.builds[0].filings] == [False, True]
    # The stale generation was removed before the rebuild: the collection holds each chunk once.
    (index,) = stack.indexes.values()
    assert asyncio.run(index.count()) == 8


def test_a_record_that_cannot_be_read_stops_the_run(tmp_path):
    corpus = Corpus(tmp_path)
    run(corpus, Stack(), [variant(SMALL, PLAIN)])
    next(corpus.build_records.glob("*.json")).write_text("{", encoding="utf-8")
    with pytest.raises(BuildRecordError):
        run(corpus, Stack(), [variant(SMALL, PLAIN)])


# ---------------------------------------------------------------- refusals


def test_a_filing_that_no_longer_matches_its_pin_stops_the_run(tmp_path):
    from sec_rag.pipeline_eval.corpus import CorpusError, raw_path

    corpus = Corpus(tmp_path)
    raw_path(corpus.root, ACCESSION_A).write_bytes(b"changed")
    with pytest.raises(CorpusError):
        run(corpus, Stack(), [variant(SMALL, PLAIN)])


def test_variant_names_must_differ(tmp_path):
    from sec_rag.pipeline_eval.retrieval_run import RunError

    corpus = Corpus(tmp_path)
    with pytest.raises(RunError):
        run(corpus, Stack(), [variant(SMALL, PLAIN), variant(SMALL, PLAIN)])
