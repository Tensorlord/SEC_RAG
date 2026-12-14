"""Offline public contract checks; scenario data lives in the versioned fixture."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sec_rag.index.local_embedder import LocalEmbedder, LocalEmbeddingConfig, validate_fingerprint


@pytest.fixture
def scenario():
    return json.loads((Path(__file__).parent / "fixtures/local_embeddings_v1.json").read_text())


class Tokenizer:
    def __init__(self, scenario, padding_side):
        self.scenario = scenario
        self.padding_side = padding_side
        self.model_max_length = scenario["model_max_tokens"]
        self.calls = []

    def __call__(self, texts, *, truncation, padding, add_special_tokens, **kwargs):
        assert truncation is False
        assert add_special_tokens is True
        self.calls.append(texts)
        rows = [self.scenario["tokenized"][text] for text in texts]
        if not padding:
            return {"input_ids": rows}
        width = max(map(len, rows))
        ids, masks = [], []
        for row in rows:
            gap = width - len(row)
            if self.padding_side == "left":
                ids.append([0] * gap + row)
                masks.append([0] * gap + [1] * len(row))
            else:
                ids.append(row + [0] * gap)
                masks.append([1] * len(row) + [0] * gap)
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks)}


class Model:
    def __init__(self, scenario, lookup, repeats):
        self.config = SimpleNamespace(max_position_embeddings=scenario["model_max_tokens"])
        self.lookup = torch.tensor(scenario[lookup], dtype=torch.float32)
        self.calls = 0
        self.repeats = repeats

    def eval(self):
        return self

    def to(self, device):
        self.lookup = self.lookup.to(device)
        return self

    def __call__(self, input_ids, attention_mask):
        self.calls += 1
        return SimpleNamespace(last_hidden_state=self.lookup[input_ids].repeat(*self.repeats))


def adapter(scenario, **settings):
    defaults = scenario["adapter_defaults"]
    config = replace(
        LocalEmbeddingConfig(**scenario["config"]),
        **{key: value for key, value in settings.items() if key in scenario["config"]},
    )
    tokenizer = Tokenizer(scenario, settings.get("padding_side", defaults["padding_side"]))
    model = Model(
        scenario,
        settings.get("lookup", defaults["lookup"]),
        settings.get("model_repeats", defaults["model_repeats"]),
    )
    return LocalEmbedder(config, tokenizer=tokenizer, model=model), tokenizer, model


def test_roles_pooling_and_document_compatibility(scenario):
    embedder, tokenizer, model = adapter(scenario)
    result = embedder.embed_documents(scenario["documents"])
    assert torch.allclose(
        torch.tensor(result), torch.tensor(scenario["last_expected"]), atol=scenario["tolerance"]
    )
    assert embedder.embed_texts(scenario["documents"]) == result
    embedder.embed_queries(scenario["queries"])
    assert scenario["formatted_queries"] in tokenizer.calls
    assert scenario["documents"] in tokenizer.calls
    assert model.calls == len(scenario["documents"]) * 2 + len(scenario["queries"])
    with pytest.raises(ValueError, match="unformatted"):
        embedder.embed_queries(scenario["formatted_queries"])


def test_limits_are_checked_before_any_inference(scenario):
    embedder, _, model = adapter(scenario)
    assert (
        embedder.token_lengths(scenario["documents"], role="document")
        == scenario["expected_lengths"]
    )
    with pytest.raises(ValueError, match="exceeds"):
        embedder.embed_documents(scenario["oversize"])
    assert model.calls == 0
    assert len(embedder.embed_documents(scenario["at_limit"])) == len(scenario["at_limit"])
    for texts in scenario["empty_inputs"]:
        with pytest.raises(ValueError):
            embedder.embed_documents(texts)


def test_padding_and_masked_mean(scenario):
    for padding_side in scenario["padding_sides"]:
        for pooling, expected in scenario["pooling_expectations"].items():
            # Batch both different-length inputs to make padding behavior observable.
            embedder, _, _ = adapter(
                scenario,
                padding_side=padding_side,
                pooling=pooling,
                batch_size=len(scenario["documents"]),
            )
            actual = embedder.embed_documents(scenario["documents"])
            assert torch.allclose(
                torch.tensor(actual), torch.tensor(scenario[expected]), atol=scenario["tolerance"]
            )


def test_invalid_model_vectors_fail(scenario):
    for lookup in ("bad_hidden_lookup", "wide_hidden_lookup"):
        embedder, _, _ = adapter(scenario, lookup=lookup)
        with pytest.raises(ValueError, match="vector"):
            embedder.embed_documents(scenario["documents"])


def test_raw_model_batch_and_sequence_shape_must_match_inputs(scenario):
    for repeats in scenario["invalid_model_shapes"].values():
        embedder, _, _ = adapter(scenario, model_repeats=repeats)
        with pytest.raises(ValueError, match="vector"):
            embedder.embed_documents(scenario["documents"])


def test_fingerprint_is_stable_and_rejects_incompatibility(scenario):
    embedder, _, _ = adapter(scenario)
    fingerprint = embedder.index_fingerprint(
        scenario["parser_version"], scenario["chunker_version"]
    )
    validate_fingerprint(
        fingerprint,
        embedder.index_fingerprint(scenario["parser_version"], scenario["chunker_version"]),
    )
    changed = embedder.index_fingerprint(
        scenario["other_parser_version"], scenario["chunker_version"]
    )
    with pytest.raises(ValueError, match="fingerprint"):
        validate_fingerprint(fingerprint, changed)
    assert fingerprint["sha256"] in embedder.collection_name(
        scenario["parser_version"], scenario["chunker_version"]
    )
    for field, value in scenario["incompatible_settings"].items():
        changed_config = replace(embedder.config, **{field: value})
        with pytest.raises(ValueError, match="fingerprint"):
            validate_fingerprint(
                fingerprint,
                changed_config.index_fingerprint(
                    scenario["parser_version"], scenario["chunker_version"]
                ),
            )


def test_configuration_and_missing_asset_errors(scenario):
    config = LocalEmbeddingConfig(**scenario["config"])
    for field, value in scenario["invalid_settings"].items():
        with pytest.raises(ValueError):
            replace(config, **{field: value})
    with (
        patch(
            "transformers.AutoTokenizer.from_pretrained",
            side_effect=OSError(scenario["unavailable_assets_error"]),
        ),
        pytest.raises(RuntimeError, match="Pinned local assets unavailable"),
    ):
        LocalEmbedder(config)
