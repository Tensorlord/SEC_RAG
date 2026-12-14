"""Pinned local retrieval encoders with explicit roles and strict input limits.

Model assets must already exist in the configured local cache. This module never
falls back to a hosted encoder, an alternate device, or truncated input.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

Role = Literal["document", "query"]


@dataclass(frozen=True)
class LocalEmbeddingConfig:
    schema_version: int
    encoding_version: str
    model_id: str
    revision: str
    tokenizer_id: str
    tokenizer_revision: str
    dimensions: int
    max_tokens: int
    pooling: str
    normalization: str
    precision: str
    device: str
    batch_size: int
    query_prefix: str
    document_prefix: str
    truncation: str
    cache_dir: str
    local_files_only: bool
    license: str
    source: str

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("Unsupported embedding configuration schema")
        for name in ("revision", "tokenizer_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", getattr(self, name)):
                raise ValueError(f"{name} must be an immutable Hugging Face commit SHA")
        for name in ("dimensions", "max_tokens", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.pooling not in {"last_token", "masked_mean"}:
            raise ValueError("Unsupported pooling")
        if self.normalization != "l2" or self.truncation != "reject":
            raise ValueError("Local embeddings require l2 normalization and reject truncation")
        if self.precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError("Unsupported embedding precision")
        if self.local_files_only is not True:
            raise ValueError("Provision pinned assets separately; local_files_only must be true")
        for name in (
            "encoding_version",
            "model_id",
            "tokenizer_id",
            "device",
            "cache_dir",
            "license",
            "source",
        ):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be a nonempty string")
        if not isinstance(self.query_prefix, str) or not isinstance(self.document_prefix, str):
            raise ValueError("Role prefixes must be strings")

    @classmethod
    def from_path(cls, path: str | Path) -> LocalEmbeddingConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def index_fingerprint(self, parser_version: str, chunker_version: str) -> dict:
        """Describe the vector space and source representation, excluding placement."""
        if not parser_version or not chunker_version:
            raise ValueError("Parser and chunker versions are required")
        embedding = asdict(self)
        for field in (
            "schema_version",
            "device",
            "batch_size",
            "cache_dir",
            "local_files_only",
            "license",
            "source",
        ):
            del embedding[field]
        payload = {
            "schema_version": self.schema_version,
            "embedding": embedding,
            "parser_version": parser_version,
            "chunker_version": chunker_version,
        }
        payload["sha256"] = _digest(payload)
        return payload

    def collection_name(self, parser_version: str, chunker_version: str) -> str:
        return "sec_local_" + self.index_fingerprint(parser_version, chunker_version)["sha256"]


def _digest(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def validate_fingerprint(expected: dict, actual: dict) -> None:
    """Reject mismatched or corrupted persisted index identities before use."""
    for fingerprint in (expected, actual):
        content = {key: value for key, value in fingerprint.items() if key != "sha256"}
        if fingerprint.get("sha256") != _digest(content):
            raise ValueError("Invalid index fingerprint digest")
    if expected != actual:
        raise ValueError("Incompatible index fingerprint")


class LocalEmbedder:
    """Local Hugging Face encoder; callers provide raw, unformatted text.

    ``embed_texts`` retains the original indexing contract as a document alias.
    Retrieval MUST use ``embed_query`` or ``embed_queries``. Injected tokenizer
    and model objects are an offline testing seam and must be provided together.
    """

    def __init__(self, config: LocalEmbeddingConfig, *, tokenizer=None, model=None) -> None:
        import torch

        self.config = config
        self._torch = torch
        self._device = torch.device(config.device)
        if self._device.type not in {"cpu", "cuda"}:
            raise ValueError("Supported local devices are cpu and cuda")
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Configured CUDA device is unavailable; no CPU fallback")
        if (tokenizer is None) != (model is None):
            raise ValueError("Provide tokenizer and model together")
        if tokenizer is None:
            from transformers import AutoModel, AutoTokenizer

            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    config.tokenizer_id,
                    revision=config.tokenizer_revision,
                    cache_dir=config.cache_dir,
                    local_files_only=config.local_files_only,
                    trust_remote_code=False,
                )
                model = AutoModel.from_pretrained(
                    config.model_id,
                    revision=config.revision,
                    cache_dir=config.cache_dir,
                    local_files_only=config.local_files_only,
                    trust_remote_code=False,
                    dtype=getattr(torch, config.precision),
                )
            except OSError as exc:
                raise RuntimeError(
                    f"Pinned local assets unavailable for {config.model_id}@{config.revision}"
                ) from exc
        self._tokenizer = tokenizer
        self._model = model.eval().to(self._device)
        model_limit = getattr(model.config, "max_position_embeddings", None)
        tokenizer_limit = getattr(tokenizer, "model_max_length", None)
        if any(
            limit is not None and config.max_tokens > limit
            for limit in (model_limit, tokenizer_limit)
        ):
            raise ValueError("Configured max_tokens exceeds tokenizer or model capacity")

    @property
    def dimensions(self) -> int:
        return self.config.dimensions

    def index_fingerprint(self, parser_version: str, chunker_version: str) -> dict:
        return self.config.index_fingerprint(parser_version, chunker_version)

    def collection_name(self, parser_version: str, chunker_version: str) -> str:
        return self.config.collection_name(parser_version, chunker_version)

    def _format(self, texts: list[str], role: Role) -> list[str]:
        if role not in {"document", "query"}:
            raise ValueError("Unknown embedding role")
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Provide at least one nonempty text")
        prefix = self.config.query_prefix if role == "query" else self.config.document_prefix
        if role == "query" and prefix and any(text.startswith(prefix) for text in texts):
            raise ValueError("Queries must be raw unformatted text; instruction is applied once")
        return [prefix + text for text in texts]

    def token_lengths(self, texts: list[str], *, role: Role) -> list[int]:
        """Exact role-aware lengths including special tokens; no truncation."""
        return [
            len(ids)
            for ids in self._tokenizer(
                self._format(texts, role),
                truncation=False,
                padding=False,
                add_special_tokens=True,
            )["input_ids"]
        ]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "document")

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts, "query")

    def embed_query(self, text: str) -> list[float]:
        return self.embed_queries([text])[0]

    def _encode(self, texts: list[str], role: Role) -> list[list[float]]:
        torch = self._torch
        lengths = self.token_lengths(texts, role=role)
        for index, length in enumerate(lengths):
            if length > self.config.max_tokens:
                raise ValueError(
                    f"{role} input {index} has {length} tokens; exceeds {self.config.max_tokens}"
                )
        formatted = self._format(texts, role)
        vectors: list[list[float]] = []
        for start in range(0, len(formatted), self.config.batch_size):
            batch = formatted[start : start + self.config.batch_size]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=False,
                add_special_tokens=True,
                return_tensors="pt",
            )
            inputs = {name: tensor.to(self._device) for name, tensor in inputs.items()}
            mask = inputs["attention_mask"].bool()
            if not mask.any(dim=1).all():
                raise ValueError("Tokenizer produced an empty input")
            with torch.inference_mode():
                hidden = self._model(**inputs).last_hidden_state.float()
                if hidden.ndim != 3 or hidden.shape[:2] != mask.shape:
                    raise ValueError(
                        "Local model returned incompatible vector batch or sequence shape"
                    )
                if self.config.pooling == "last_token":
                    # Select the last nonpadding position for either padding side.
                    positions = torch.arange(mask.shape[1], device=mask.device)
                    last = positions.expand_as(mask).masked_fill(~mask, -1).max(dim=1).values
                    pooled = hidden[torch.arange(len(batch), device=hidden.device), last]
                else:
                    pooled = (
                        hidden.masked_fill(~mask[..., None], 0).sum(dim=1)
                        / mask.sum(dim=1)[:, None]
                    )
                if pooled.shape != (len(batch), self.dimensions):
                    raise ValueError("Local model returned incompatible vector count or dimensions")
                norms = torch.linalg.vector_norm(pooled, dim=1, keepdim=True)
                if (
                    not torch.isfinite(pooled).all()
                    or not torch.isfinite(norms).all()
                    or (norms <= 0).any()
                ):
                    raise ValueError("Local model returned a nonfinite or zero vector")
                normalized = pooled / norms
                vectors.extend(normalized.cpu().tolist())
        if len(vectors) != len(texts) or any(
            not math.isfinite(value) for vector in vectors for value in vector
        ):
            raise ValueError("Local model returned invalid vectors")
        return vectors
