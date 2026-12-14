from __future__ import annotations

import logging
from functools import partial

import pytest

from sec_rag.pipeline.chunk_index import (
    ChunkFilters,
    ChunkRecord,
    InMemoryChunkIndex,
    stable_point_id,
)
from sec_rag.pipeline.embedder import FakeEmbedder
from sec_rag.pipeline.reranker import FakeReranker
from sec_rag.pipeline.retrieval import RetrievalTimeout, search_evidence

# The shape of one evidence query before the retrieval parameters were configurable.
search = partial(search_evidence, candidate_pool=10, passage_limit=10, lexical=False)


def chunk(accession: str, text: str, *, cik: str = "1", form: str = "10-K", year: int = 2025):
    return ChunkRecord(
        generation="ready", accession=accession, start=0, end=len(text), label="Item 1",
        text=text, vector=(float(len(text)), 0.0), cik=cik, form=form, year=year,
    )


async def setup_index():
    index = InMemoryChunkIndex()
    await index.initialize(vector_size=2)
    records = [
        chunk("allowed", "one passage"),
        chunk("foreign", "two passages", cik="2"),
    ]
    await index.write(records)
    return index


async def test_query_uses_query_embedding_and_reranker_order():
    index = await setup_index()
    embedder = FakeEmbedder(dimensions=2)
    reranker = FakeReranker({stable_point_id(chunk("allowed", "one passage")): 0, stable_point_id(chunk("foreign", "two passages", cik="2")): 10})

    results = await search("question", embedder=embedder, index=index, reranker=reranker)

    assert embedder.query_calls == [["question"]]
    assert embedder.document_calls == []
    assert [r.chunk.accession for r in results] == ["foreign", "allowed"]


async def test_unavailable_reranker_returns_unmarked_candidates_and_logs_once(caplog):
    index = await setup_index()
    with caplog.at_level(logging.WARNING, logger="sec_rag.pipeline.retrieval"):
        results = await search(
            "question", embedder=FakeEmbedder(dimensions=2), index=index,
            reranker=FakeReranker({}, unavailable=True),
        )

    assert {r.chunk.accession for r in results} == {"foreign", "allowed"}
    assert all(not hasattr(r, "marker") for r in results)
    assert len(caplog.records) == 1
    assert "unavailable" in caplog.records[0].getMessage()


async def test_accession_allow_list_is_enforced_even_when_other_filters_conflict():
    index = await setup_index()
    results = await search(
        "question", embedder=FakeEmbedder(dimensions=2), index=index,
        reranker=FakeReranker({}),
        filters=ChunkFilters(accessions=("foreign",), cik="1"),
        allowed_accessions={"allowed"},
    )
    assert results == []


async def test_company_form_and_year_filters_scope_candidates():
    index = await setup_index()
    results = await search(
        "question", embedder=FakeEmbedder(dimensions=2), index=index,
        reranker=FakeReranker({stable_point_id(chunk("allowed", "one passage")): 1}),
        filters=ChunkFilters(cik="1", form="10-K", year=2025),
    )
    assert [result.chunk.accession for result in results] == ["allowed"]


async def test_allow_list_never_returns_foreign_accessions():
    index = await setup_index()
    results = await search(
        "question", embedder=FakeEmbedder(dimensions=2), index=index,
        reranker=FakeReranker({stable_point_id(chunk("allowed", "one passage")): 1}),
        allowed_accessions={"allowed"},
    )
    assert [r.chunk.accession for r in results] == ["allowed"]


async def test_latency_budget_uses_injected_clock():
    index = await setup_index()
    ticks = iter((0.0, 0.0, 31.0))
    with pytest.raises(RetrievalTimeout):
        await search(
            "question", embedder=FakeEmbedder(dimensions=2), index=index,
            reranker=FakeReranker({stable_point_id(chunk("allowed", "one passage")): 1, stable_point_id(chunk("foreign", "two passages", cik="2")): 0}),
            clock=lambda: next(ticks),
        )



async def _generations_index():
    """One accession with a published, a still-writing, a failed and a superseded generation."""
    index = InMemoryChunkIndex()
    await index.initialize(vector_size=2)

    def record(generation, text):
        return ChunkRecord(
            generation=generation, accession="acc", start=0, end=len(text), label="Item 1",
            text=text, vector=(1.0, 0.0), cik="1", form="10-K", year=2025,
        )

    await index.write([
        record("published", "published passage"),
        record("in-flight", "in-flight passage"),
        record("failed", "failed passage"),
        record("superseded", "superseded passage"),
    ])
    return index


class _PassThroughReranker:
    async def rerank(self, query, candidates):
        return list(candidates)


async def _texts(index, **kwargs):
    results = await search(
        "question", embedder=FakeEmbedder(dimensions=2), index=index,
        reranker=_PassThroughReranker(), **kwargs,
    )
    return sorted(result.chunk.text for result in results)


async def test_only_the_published_generation_is_returned():
    index = await _generations_index()
    assert await _texts(index, published_generations={"acc": "published"}) == ["published passage"]
    assert await _texts(index) == [  # without the published map they are all returned
        "failed passage", "in-flight passage", "published passage", "superseded passage"]


async def test_accession_without_a_published_generation_contributes_nothing():
    index = await _generations_index()
    embedder = FakeEmbedder(dimensions=2)
    results = await search(
        "question", embedder=embedder, index=index, reranker=_PassThroughReranker(),
        allowed_accessions={"acc"}, published_generations={},
    )
    assert results == [] and embedder.query_calls == []


async def test_a_published_generation_of_another_accession_does_not_widen_the_scope():
    index = await _generations_index()
    assert await _texts(
        index, allowed_accessions={"acc"},
        published_generations={"acc": "superseded", "other": "published"},
    ) == ["superseded passage"]


# --- retrieval parameters: candidate pool, passage limit, lexical channel, optional reranker ---


class RecordingIndex(InMemoryChunkIndex):
    """The in-memory index that records how it was searched."""

    def __init__(self):
        super().__init__()
        self.searches = []

    async def search(self, vector, *, filters, limit, lexical_query=None):
        self.searches.append({"limit": limit, "lexical_query": lexical_query, "filters": filters})
        return await super().search(vector, filters=filters, limit=limit, lexical_query=lexical_query)


class RecordingReranker:
    """Reverses what it gets, so the order differs from the index's, and records the input."""

    def __init__(self):
        self.received = []

    async def rerank(self, query, candidates):
        self.received.append((query, [candidate.text for candidate in candidates]))
        return list(reversed(candidates))


async def ranked_index(count, *, generation="ready", accession="acc"):
    """``count`` chunks whose cosine similarity to any query falls with their number."""
    index = RecordingIndex()
    await index.initialize(vector_size=2)
    await index.write([
        ChunkRecord(
            generation=generation, accession=accession, start=number * 100,
            end=number * 100 + len(f"chunk {number:02d}"),
            label="Item 1", text=f"chunk {number:02d}", vector=(1.0, 0.1 * number),
            cik="1", form="10-K", year=2025,
        ) for number in range(count)
    ])
    return index


def texts(results):
    return [result.chunk.text for result in results]


async def test_a_pool_of_30_with_a_limit_of_10_reranks_30_candidates_and_returns_10():
    index = await ranked_index(40)
    reranker = RecordingReranker()

    results = await search_evidence(
        "question", embedder=FakeEmbedder(dimensions=2), index=index, reranker=reranker,
        candidate_pool=30, passage_limit=10, lexical=False,
    )

    assert index.searches[0]["limit"] == 30
    assert reranker.received[0][1] == [f"chunk {number:02d}" for number in range(30)]
    # the reranker reversed its 30 inputs; the best 10 of its order are the last 10 candidates
    assert texts(results) == [f"chunk {number:02d}" for number in range(29, 19, -1)]


async def test_a_pool_equal_to_the_limit_sends_exactly_the_limit_to_the_reranker():
    index = await ranked_index(40)
    reranker = RecordingReranker()
    results = await search(
        "question", embedder=FakeEmbedder(dimensions=2), index=index, reranker=reranker)
    assert len(reranker.received[0][1]) == 10 and len(results) == 10


async def test_lexical_on_sends_the_query_to_the_index_and_off_sends_none():
    index = await ranked_index(5)
    for lexical, expected in ((True, "revenue by segment"), (False, None)):
        await search_evidence(
            "revenue by segment", embedder=FakeEmbedder(dimensions=2), index=index,
            reranker=RecordingReranker(), candidate_pool=10, passage_limit=10, lexical=lexical,
        )
        assert index.searches[-1]["lexical_query"] == expected


async def test_without_a_reranker_the_index_order_is_kept_and_cut_to_the_limit():
    index = await ranked_index(40)
    results = await search_evidence(
        "question", embedder=FakeEmbedder(dimensions=2), index=index, reranker=None,
        candidate_pool=30, passage_limit=4, lexical=False,
    )
    assert index.searches[0]["limit"] == 30
    assert texts(results) == [f"chunk {number:02d}" for number in range(4)]


async def test_an_unavailable_reranker_falls_back_to_the_index_order_cut_to_the_limit(caplog):
    index = await ranked_index(40)
    with caplog.at_level(logging.WARNING, logger="sec_rag.pipeline.retrieval"):
        results = await search_evidence(
            "question", embedder=FakeEmbedder(dimensions=2), index=index,
            reranker=FakeReranker({}, unavailable=True),
            candidate_pool=30, passage_limit=10, lexical=False,
        )
    assert texts(results) == [f"chunk {number:02d}" for number in range(10)]
    assert len(caplog.records) == 1


async def test_production_values_return_what_the_reranker_puts_first_among_ten():
    # Pool 10, limit 10, lexical off, a reranker: the shape before the parameters existed.
    index = await ranked_index(25)
    scores = {stable_point_id(item.chunk): float(item.chunk.text[-2:])  # higher number first
              for item in await index.search((1.0, 0.0), filters=ChunkFilters(), limit=25)}
    results = await search(
        "question", embedder=FakeEmbedder(dimensions=2), index=index, reranker=FakeReranker(scores))
    assert index.searches[-1]["limit"] == 10
    assert texts(results) == [f"chunk {number:02d}" for number in range(9, -1, -1)]


async def test_the_lexical_path_scopes_by_published_generation_and_accession():
    index = await ranked_index(3, generation="published")
    await index.write([
        ChunkRecord(generation="stale", accession="acc", start=0, end=11, label="Item 1",
                    text="stale chunk", vector=(1.0, 0.0), cik="1", form="10-K", year=2025),
        ChunkRecord(generation="published", accession="other", start=0, end=13, label="Item 1",
                    text="foreign chunk", vector=(1.0, 0.0), cik="1", form="10-K", year=2025),
    ])
    results = await search_evidence(
        "question", embedder=FakeEmbedder(dimensions=2), index=index, reranker=None,
        candidate_pool=10, passage_limit=10, lexical=True,
        allowed_accessions={"acc"}, published_generations={"acc": "published"},
    )
    scope = index.searches[-1]["filters"]
    assert scope.accessions == ("acc",) and scope.generations == ("published",)
    assert index.searches[-1]["lexical_query"] == "question"
    assert sorted(texts(results)) == ["chunk 00", "chunk 01", "chunk 02"]


class IgnoresItsScope(RecordingIndex):
    """An index that returns every chunk whatever the filters say (a faulty hybrid backend)."""

    async def search(self, vector, *, filters, limit, lexical_query=None):
        return await super().search(
            vector, filters=type(filters)(), limit=limit, lexical_query=lexical_query)


async def test_results_outside_the_scope_are_dropped_even_when_the_index_returns_them():
    index = IgnoresItsScope()
    await index.initialize(vector_size=2)
    await index.write([
        ChunkRecord(generation=generation, accession=accession, start=0, end=len(text), label="Item 1",
                    text=text, vector=(1.0, 0.0), cik="1", form="10-K", year=2025)
        for generation, accession, text in (
            ("published", "acc", "right"), ("stale", "acc", "stale"), ("published", "other", "foreign"))
    ])
    results = await search_evidence(
        "question", embedder=FakeEmbedder(dimensions=2), index=index, reranker=None,
        candidate_pool=10, passage_limit=10, lexical=True,
        allowed_accessions={"acc"}, published_generations={"acc": "published"},
    )
    assert texts(results) == ["right"]


@pytest.mark.parametrize(
    "arguments",
    [
        {"candidate_pool": 9, "passage_limit": 10}, {"candidate_pool": 0, "passage_limit": 0},
        {"candidate_pool": 10, "passage_limit": 0}, {"candidate_pool": 10.0, "passage_limit": 10},
        {"candidate_pool": True, "passage_limit": 1}, {"candidate_pool": 10, "passage_limit": 10, "lexical": 1},
    ],
)
async def test_invalid_retrieval_parameters_are_refused(arguments):
    index = await ranked_index(3)
    parameters = {"candidate_pool": 10, "passage_limit": 10, "lexical": False, **arguments}
    with pytest.raises(ValueError):
        await search_evidence(
            "question", embedder=FakeEmbedder(dimensions=2), index=index, reranker=None, **parameters)
