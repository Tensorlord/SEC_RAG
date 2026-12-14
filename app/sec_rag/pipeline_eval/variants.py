"""Variants of the retrieval layer, and the pipeline components each one names.

An *index variant* decides which chunks a filing yields and how they are embedded: the chunker's
four parameters and the embedding provider, model and dimensions. A *query variant* decides how
the index is asked: candidate pool, passage limit, lexical channel and reranker (or none). A
*variant* pairs one of each under a name; ``production`` is today's configuration.

The descriptions are plain, validated data (the configuration of a run supplies them). Turning one
into a component is the job of the pipeline's own builders (``CharacterChunker``,
``build_embedder``, ``VoyageReranker``); this module copies none of their rules and refuses a
description they refuse. The production variant is read from the service configuration, so there
is one copy of its values.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from sec_rag.bulk.parsing import ChunkingConfig
from sec_rag.errors import ConfigurationError
from sec_rag.pipeline.chunker import CharacterChunker
from sec_rag.pipeline.embedder import Embedder, EmbeddingConfig, build_embedder
from sec_rag.pipeline.reranker import Reranker, VoyageReranker
from sec_rag.pipeline.retrieval_config import RetrievalConfig
from sec_rag.validated_json import Text

APP_DIRECTORY = Path(__file__).resolve().parents[2]
SERVICE_CONFIGURATION = APP_DIRECTORY / "config" / "on_demand.v1.json"
CHUNKING_CONFIGURATION = APP_DIRECTORY / "config" / "bulk" / "chunking.json"

PRODUCTION = "production"
# A variant's name appears in file names and report keys.
VariantName = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*$", max_length=64)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ChunkingVariant(_Model):
    max_characters: int
    overlap_characters: int
    boundary: str
    boundary_window_characters: int


class EmbeddingVariant(_Model):
    provider: str
    model: str
    dimensions: int
    # The provider's URL (null for a provider reached through its SDK) and whether the model takes
    # an output dimension option; see ``EmbeddingConfig``.
    endpoint: str | None
    output_dimension_supported: bool | None


class IndexVariant(_Model):
    name: VariantName
    chunking: ChunkingVariant
    embedding: EmbeddingVariant

    @model_validator(mode="after")
    def _components_accept_the_values(self) -> IndexVariant:
        try:
            self.chunker()
            self.embedding_config()
        except (ValueError, ConfigurationError) as failure:
            raise ValueError(str(failure)) from None
        return self

    def chunker(self) -> CharacterChunker:
        values = self.chunking
        return CharacterChunker(
            max_characters=values.max_characters,
            overlap_characters=values.overlap_characters,
            boundary=values.boundary,
            boundary_window_characters=values.boundary_window_characters,
        )

    def embedding_config(self) -> EmbeddingConfig:
        return EmbeddingConfig(**self.embedding.model_dump())

    def digest(self, parser_version: str) -> str:
        """What decides the content of the collection: the parser version, every chunker value
        and the embedding provider, model and dimensions. The name and the endpoint do not."""
        values = self.embedding
        content = {
            "parser_version": parser_version,
            "chunker": self.chunker().index_parameters,
            "embedder": {
                "provider": values.provider,
                "model": values.model,
                "dimensions": values.dimensions,
            },
        }
        canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RerankerVariant(_Model):
    model: Text
    endpoint: Text


class QueryVariant(_Model):
    name: VariantName
    candidate_pool: Annotated[int, Field(ge=1)]
    passage_limit: Annotated[int, Field(ge=1)]
    lexical: bool
    # None: no reranker, the candidates keep the index's order.
    reranker: RerankerVariant | None

    @model_validator(mode="after")
    def _pool_holds_the_limit(self) -> QueryVariant:
        if self.candidate_pool < self.passage_limit:
            raise ValueError("candidate_pool must be at least passage_limit")
        return self


class Variant(_Model):
    """An index variant with a query variant, under the name the report uses."""

    name: VariantName
    index: IndexVariant
    query: QueryVariant


# --------------------------------------------------------------------------- components


def build_variant_embedder(variant: IndexVariant) -> Embedder:
    return build_embedder(variant.embedding_config())


def build_variant_reranker(variant: RerankerVariant) -> Reranker:
    """The hosted reranker of the variant; its key is read from the environment as in production."""
    return VoyageReranker(endpoint=variant.endpoint, model=variant.model)


# --------------------------------------------------------------------------- production


def production_variant(
    service_configuration: Path = SERVICE_CONFIGURATION,
    chunking_configuration: Path = CHUNKING_CONFIGURATION,
) -> Variant:
    """Today's configuration as a variant, read from the files the service reads."""
    document: dict[str, Any] = json.loads(service_configuration.read_text(encoding="utf-8"))
    retrieval = RetrievalConfig.from_mapping(document.get("retrieval"))
    max_characters = ChunkingConfig.from_path(chunking_configuration).max_characters
    embedding = retrieval.embedding
    reranker = (
        RerankerVariant(
            model=document["hosted_reranker_model"], endpoint=document["hosted_reranker_endpoint"]
        )
        if retrieval.rerank
        else None
    )
    return Variant(
        name=PRODUCTION,
        index=IndexVariant(
            name=PRODUCTION,
            chunking=ChunkingVariant(
                max_characters=max_characters,
                overlap_characters=retrieval.chunking.overlap_characters,
                boundary=retrieval.chunking.boundary,
                boundary_window_characters=retrieval.chunking.boundary_window_characters,
            ),
            embedding=EmbeddingVariant(
                provider=embedding.provider,
                model=embedding.model,
                dimensions=embedding.dimensions,
                endpoint=embedding.endpoint,
                output_dimension_supported=embedding.output_dimension_supported,
            ),
        ),
        query=QueryVariant(
            name=PRODUCTION,
            candidate_pool=retrieval.candidate_pool,
            passage_limit=retrieval.passage_limit,
            lexical=retrieval.lexical,
            reranker=reranker,
        ),
    )
