"""Variant descriptions: their digest, their validation and the production variant."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from sec_rag.pipeline_eval.variants import (
    PRODUCTION,
    ChunkingVariant,
    EmbeddingVariant,
    IndexVariant,
    QueryVariant,
    RerankerVariant,
    production_variant,
)


def index_variant(**overrides) -> IndexVariant:
    values = {
        "name": "base",
        "chunking": ChunkingVariant(
            max_characters=1200, overlap_characters=0, boundary="fixed", boundary_window_characters=200
        ),
        "embedding": EmbeddingVariant(
            provider="openai", model="text-embedding-3-small", dimensions=1536,
            endpoint=None, output_dimension_supported=None,
        ),
    }
    return IndexVariant(**(values | overrides))


def chunking(**overrides) -> ChunkingVariant:
    values = {
        "max_characters": 1200, "overlap_characters": 0, "boundary": "fixed",
        "boundary_window_characters": 200,
    }
    return ChunkingVariant(**(values | overrides))


def embedding(**overrides) -> EmbeddingVariant:
    values = {
        "provider": "openai", "model": "text-embedding-3-small", "dimensions": 1536,
        "endpoint": None, "output_dimension_supported": None,
    }
    return EmbeddingVariant(**(values | overrides))


def test_the_digest_ignores_the_name_and_the_endpoint():
    base = index_variant()
    voyage = index_variant(embedding=embedding(
        provider="voyage", model="voyage-3", dimensions=1024,
        endpoint="https://one.example/embed", output_dimension_supported=True))
    moved = index_variant(embedding=embedding(
        provider="voyage", model="voyage-3", dimensions=1024,
        endpoint="https://two.example/embed", output_dimension_supported=True))
    assert base.digest("p1") == index_variant(name="renamed").digest("p1")
    assert voyage.digest("p1") == moved.digest("p1")


@pytest.mark.parametrize(
    "changed",
    [
        {"chunking": chunking(max_characters=2400)},
        {"chunking": chunking(overlap_characters=100)},
        {"chunking": chunking(boundary="block")},
        {"embedding": embedding(model="text-embedding-3-large")},
        {"embedding": embedding(dimensions=512)},
        {"embedding": embedding(
            provider="voyage", endpoint="https://one.example/embed", output_dimension_supported=True)},
    ],
    ids=["max", "overlap", "boundary", "model", "dimensions", "provider"],
)
def test_every_parameter_of_the_index_changes_the_digest(changed):
    assert index_variant(**changed).digest("p1") != index_variant().digest("p1")


def test_the_window_of_a_fixed_boundary_is_still_part_of_the_digest():
    # The chunker reports all four values as the index parameters, so the digest follows them.
    assert (
        index_variant(chunking=chunking(boundary_window_characters=100)).digest("p1")
        != index_variant().digest("p1")
    )


def test_the_parser_version_changes_the_digest():
    assert index_variant().digest("p1") != index_variant().digest("p2")


@pytest.mark.parametrize(
    "bad",
    [
        {"chunking": chunking(overlap_characters=1200)},
        {"chunking": chunking(boundary="sentence")},
        {"chunking": chunking(max_characters=0)},
        {"embedding": embedding(provider="cohere")},
        {"embedding": embedding(dimensions=0)},
        {"embedding": embedding(endpoint="https://one.example/embed")},
    ],
    ids=["overlap", "boundary", "max", "provider", "dimensions", "endpoint-for-openai"],
)
def test_an_index_description_the_pipeline_refuses_is_refused(bad):
    with pytest.raises(ValidationError):
        index_variant(**bad)


def test_a_query_description_needs_a_pool_that_holds_the_limit():
    with pytest.raises(ValidationError):
        QueryVariant(name="q", candidate_pool=5, passage_limit=6, lexical=False, reranker=None)
    with pytest.raises(ValidationError):
        QueryVariant(name="q", candidate_pool=5, passage_limit=5, lexical=False,
                     reranker=RerankerVariant(model="m", endpoint=" "))


def test_the_production_variant_is_today_s_configuration():
    # Values of the service configuration: chunks of 1200
    # characters, no overlap, text-embedding-3-small at 1536 dimensions, pool 10, limit 10,
    # dense only, the hosted reranker rerank-3.
    variant = production_variant()
    assert variant.name == variant.index.name == variant.query.name == PRODUCTION
    assert variant.index.chunking.model_dump() == {
        "max_characters": 1200, "overlap_characters": 0, "boundary": "fixed",
        "boundary_window_characters": 200,
    }
    assert variant.index.embedding.model_dump() == {
        "provider": "openai", "model": "text-embedding-3-small", "dimensions": 1536,
        "endpoint": None, "output_dimension_supported": None,
    }
    query = variant.query
    assert (query.candidate_pool, query.passage_limit, query.lexical) == (10, 10, False)
    assert query.reranker is not None
    assert (query.reranker.model, query.reranker.endpoint) == (
        "rerank-3", "https://api.voyageai.com/v1/rerank")


def test_the_production_variant_without_a_reranker(tmp_path):
    from sec_rag.pipeline_eval.variants import SERVICE_CONFIGURATION

    document = json.loads(SERVICE_CONFIGURATION.read_text(encoding="utf-8"))
    document["retrieval"]["rerank"] = False
    path = tmp_path / "service.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert production_variant(path).query.reranker is None
