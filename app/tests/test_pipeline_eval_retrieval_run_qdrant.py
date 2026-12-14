"""The retrieval run against a disposable Qdrant (service-backed; needs a running Qdrant).

Set ``QDRANT_URL`` to a disposable Qdrant (for example a throwaway container started with `docker run`). The run builds a
two-filing variant into a collection named by its digest and queries it, dense and with the
lexical channel, then a second run reuses the collection.
"""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest
from qdrant_client import AsyncQdrantClient

from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex
from sec_rag.pipeline_eval.retrieval_run import Components, collection_name, run_retrieval
from tests.test_pipeline_eval_retrieval_run import (
    ACCESSION_A,
    ACCESSION_B,
    LINE,
    PLAIN,
    RETRY,
    SCORING,
    Corpus,
    QueryVariant,
    Stack,
    index_variant,
    variant,
)

QDRANT_URL = os.environ.get("QDRANT_URL")


@pytest.mark.skipif(QDRANT_URL is None, reason="set QDRANT_URL to a disposable Qdrant")
def test_a_two_filing_variant_is_built_into_qdrant_and_queried(tmp_path):
    assert QDRANT_URL is not None
    # A model name of its own gives the variant a digest, so a collection of its own.
    small = index_variant("small", LINE, model=f"keywords-{uuid.uuid4().hex}")
    collection = collection_name(small.digest("parser-1"))
    lexical = QueryVariant(name="lex", candidate_pool=3, passage_limit=2, lexical=True, reranker=None)
    corpus, stack = Corpus(tmp_path), Stack()
    components = Components(
        stack.components().embedder,
        stack.components().reranker,
        lambda name: QdrantChunkIndex(QDRANT_URL, name),
    )

    def run_on_qdrant():
        return asyncio.run(
            run_retrieval(
                corpus=corpus.fresh(), cases=corpus.cases,
                variants=[variant(small, PLAIN), variant(small, lexical)],
                components=components, scoring=SCORING, retry=RETRY,
                build_records=corpus.build_records, sleep=stack.sleep))

    try:
        first = run_on_qdrant()
        (build,) = first.builds
        assert (build.collection, build.status, build.chunks) == (collection, "ok", 8)
        for result in first.variants:
            cases = {case.case_id: case for case in result.cases}
            # R1 asks for "alpha", scoped to A: the alpha line [0, 30) first, nothing of B.
            assert (cases["R1"].passages[0].accession, cases["R1"].passages[0].start) == (ACCESSION_A, 0)
            assert {p.accession for p in cases["R1"].passages} == {ACCESSION_A}
            assert cases["R1"].metrics.evidence_recall_at_budget == 1.0
            # R2 asks for "golf" over A and B: the golf line is the third of B.
            assert (cases["R2"].passages[0].accession, cases["R2"].passages[0].start) == (ACCESSION_B, 60)
        documents = len(stack.embedders["small"].document_calls)

        second = run_on_qdrant()
        assert len(stack.embedders["small"].document_calls) == documents  # reused, not embedded again
        assert all(filing.reused for filing in second.builds[0].filings)
        assert [r.status for r in second.variants] == ["ok", "ok"]
    finally:
        async def drop() -> None:
            client = AsyncQdrantClient(url=QDRANT_URL)
            await client.delete_collection(collection)
            await client.close()

        asyncio.run(drop())
