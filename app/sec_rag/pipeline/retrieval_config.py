"""The ``retrieval`` section of the service configuration: the production retrieval values."""

from __future__ import annotations

from dataclasses import dataclass

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline.chunker import ChunkingOptions
from sec_rag.pipeline.embedder import EmbeddingConfig

RETRIEVAL_KEYS = frozenset({"chunking", "embedding", "candidate_pool", "passage_limit", "lexical", "rerank"})


@dataclass(frozen=True)
class RetrievalConfig:
    """Exactly these keys, no default of its own; an error names the key it refuses.

    ``chunking`` is the chunker's overlap and boundary rule (its size is ``max_characters`` of
    ``config/bulk/chunking.json``), ``candidate_pool`` candidates come from the index, ``passage_limit`` passages are
    returned, ``lexical`` fuses the lexical channel into the candidates and ``rerank`` sends
    the candidates through the hosted reranker.
    """

    chunking: ChunkingOptions
    embedding: EmbeddingConfig
    candidate_pool: int
    passage_limit: int
    lexical: bool
    rerank: bool

    def __post_init__(self) -> None:
        if type(self.passage_limit) is not int or self.passage_limit < 1:
            raise ConfigurationError("retrieval.passage_limit must be a positive integer")
        if type(self.candidate_pool) is not int or self.candidate_pool < self.passage_limit:
            raise ConfigurationError(
                "retrieval.candidate_pool must be an integer of at least retrieval.passage_limit")
        if type(self.lexical) is not bool:
            raise ConfigurationError("retrieval.lexical must be true or false")
        if type(self.rerank) is not bool:
            raise ConfigurationError("retrieval.rerank must be true or false")

    @classmethod
    def from_mapping(cls, values) -> RetrievalConfig:
        if not isinstance(values, dict):
            raise ConfigurationError("retrieval is missing or is not an object")
        for name in sorted(RETRIEVAL_KEYS):
            if name not in values:
                raise ConfigurationError(f"retrieval.{name} is missing")
        extra = sorted(set(values) - RETRIEVAL_KEYS)
        if extra:
            raise ConfigurationError(f"retrieval.{extra[0]} is not a known key")
        return cls(
            chunking=ChunkingOptions.from_mapping(values["chunking"]),
            embedding=EmbeddingConfig.from_mapping(values["embedding"]),
            **{name: values[name] for name in RETRIEVAL_KEYS - {"chunking", "embedding"}},
        )
