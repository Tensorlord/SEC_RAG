"""Complete body coverage and source lineage from independent JSON expectations."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from sec_rag.bulk.parsing import ChunkingConfig, ParsingConfig, chunk_primary, parse_primary

FIXTURES = Path(__file__).parent / "fixtures" / "bulk" / "parsing"
CONFIG = Path(__file__).parents[1] / "config" / "bulk"
CASES = json.loads((FIXTURES / "four_forms.v1.json").read_text(encoding="utf-8"))["cases"]
EDGES = json.loads((FIXTURES / "edge_cases.v1.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_complete_body_and_section_lineage(case):
    document = parse_primary(
        case["source"].encode("utf-8"), case["metadata"],
        config=ParsingConfig.from_path(CONFIG / "parsing.json"),
    )
    assert document.text == case["expected_text"]
    assert [section.title for section in document.sections] == case["expected_headings"]
    assert [section.item for section in document.sections] == case["expected_items"]
    assert [section.part for section in document.sections] == case["expected_parts"]
    assert "".join(document.text[s.text_start:s.text_end] for s in document.sections) == document.text
    assert document.metadata["form_type"] == case["metadata"].get("form_type", case["metadata"].get("form"))
    assert json.loads(json.dumps(asdict(document)))
    for span in document.source_spans:
        assert 0 <= span.source_start < span.source_end <= len(case["source"])
        assert document.text[span.text_start:span.text_end]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_chunk_corpus_is_complete_stable_and_fits_every_counter(case):
    document = parse_primary(
        case["source"].encode("utf-8"), case["metadata"],
        config=ParsingConfig.from_path(CONFIG / "parsing.json"),
    )
    config = ChunkingConfig.from_path(FIXTURES / "chunking.v1.json")
    counters = {"fixture_words": lambda text: len(text.split()), "fixture_characters": len}
    chunks = chunk_primary(document, config=config, token_counters=counters)
    assert "".join(chunk.text for chunk in chunks) == case["expected_text"]
    assert chunk_primary(document, config=config, token_counters=counters) == chunks
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert chunks[-1].text_end == len(case["expected_text"])
    for chunk in chunks:
        assert chunk.text == document.text[chunk.text_start:chunk.text_end]
        assert chunk.accession == case["metadata"]["accession"]
        assert chunk.source_url == case["metadata"]["source_url"]
        assert chunk.source_sha256 == document.source_sha256
        assert chunk.metadata == document.metadata
        assert chunk.source_spans
        section = next(s for s in document.sections if s.section_id == chunk.section_id)
        assert section.text_start <= chunk.text_start < chunk.text_end <= section.text_end
        for model, count in chunk.token_counts.items():
            assert count == counters[model](chunk.text) <= config.token_limits[model]
        assert json.loads(json.dumps(asdict(chunk)))


@pytest.mark.parametrize("check", EDGES["source_checks"], ids=lambda check: check["case"])
def test_source_location_points_to_original_entity_or_inline_value(check):
    case = next(case for case in CASES if case["name"] == check["case"])
    document = parse_primary(case["source"].encode(), case["metadata"], config=ParsingConfig.from_path(CONFIG / "parsing.json"))
    source_start = case["source"].index(check["source"])
    assert any(
        document.text[span.text_start:span.text_end] == check["text"]
        and span.source_start == source_start
        and span.source_end == source_start + len(check["source"])
        for span in document.source_spans
    )


@pytest.mark.parametrize("case", EDGES["encoding_cases"], ids=lambda case: case["name"])
def test_decoding_html_variants_and_visible_tail(case):
    document = parse_primary(case["source"].encode(case["input_encoding"]), EDGES["metadata"], config=ParsingConfig.from_path(CONFIG / "parsing.json"))
    assert document.text == case["expected_text"]


@pytest.mark.parametrize("case", EDGES["invalid_documents"], ids=lambda case: case["name"])
def test_invalid_primary_is_explicit_failure(case):
    with pytest.raises(ValueError, match=case["expected_error"]):
        parse_primary(case["source"].encode(), EDGES["metadata"], config=ParsingConfig.from_path(CONFIG / "parsing.json"))


@pytest.mark.parametrize("case", EDGES["invalid_metadata"], ids=lambda case: case["name"])
def test_invalid_metadata_is_explicit_failure(case):
    with pytest.raises(ValueError, match=case["expected_error"]):
        parse_primary(EDGES["simple_source"].encode(), case["metadata"], config=ParsingConfig.from_path(CONFIG / "parsing.json"))


@pytest.mark.parametrize("case", EDGES["counter_failures"], ids=lambda case: case["name"])
def test_unqualified_or_impossible_token_budget_fails_closed(case):
    document = parse_primary(EDGES["simple_source"].encode(), EDGES["metadata"], config=ParsingConfig.from_path(CONFIG / "parsing.json"))
    counters = {"fixture_words": lambda text: len(text.split()), "fixture_characters": len}
    if case["counter_mode"] == "missing":
        counters.clear()
    elif case["counter_mode"] == "overhead":
        counters["fixture_words"] = lambda text: case["overhead"] + len(text.split())
    else:
        counters["fixture_words"] = lambda text: case["count"]
    with pytest.raises(ValueError, match=case["expected_error"]):
        chunk_primary(document, config=ChunkingConfig.from_path(FIXTURES / "chunking.v1.json"), token_counters=counters)


def test_stable_id_matches_published_protocol_and_changes_with_source_or_version():
    config = ParsingConfig.from_path(CONFIG / "parsing.json")
    document = parse_primary(EDGES["simple_source"].encode(), EDGES["metadata"], config=config)
    counters = {"fixture_words": lambda text: len(text.split()), "fixture_characters": len}
    chunking = ChunkingConfig.from_path(FIXTURES / "chunking.v1.json")
    chunks = chunk_primary(document, config=chunking, token_counters=counters)
    assert [chunk.chunk_id for chunk in chunks] == [EDGES["expected_id"]]
    changed = parse_primary(EDGES["changed_source"].encode(), EDGES["metadata"], config=config)
    assert chunk_primary(changed, config=chunking, token_counters=counters)[0].chunk_id != chunks[0].chunk_id
    assert chunk_primary(document, config=ChunkingConfig(**EDGES["alternate_chunking"]), token_counters=counters)[0].chunk_id != chunks[0].chunk_id


def _whitespace_rejecting_counters(character_limit):
    """Counters behaving like the embedder's: whitespace-only text is an error, not zero tokens."""
    def words(text):
        if not text.strip():
            raise ValueError("Provide at least one nonempty text")
        return len(text.split())

    def characters(text):
        if not text.strip():
            raise ValueError("Provide at least one nonempty text")
        return len(text)
    return {"fixture_words": words, "fixture_characters": characters}, {
        "fixture_words": 100000, "fixture_characters": character_limit,
    }


def _document_with_first_section_length(length):
    heading = "Item 1. Business\n"
    source = heading + "w" * (length - len(heading) - 1) + "\nItem 2. Properties\nclosing words"
    document = parse_primary(
        source.encode("utf-8"), EDGES["metadata"], config=ParsingConfig.from_path(CONFIG / "parsing.json"),
    )
    assert document.text == source
    assert len(document.sections[0].title) and document.sections[1].text_start == length
    return document


@pytest.mark.parametrize("windows", [1, 2, 3])
@pytest.mark.parametrize("character_limit", [5000, 1200], ids=["absorbed", "moved_back"])
def test_remainder_of_one_whitespace_character_never_becomes_a_chunk(windows, character_limit):
    maximum = 1200
    document = _document_with_first_section_length(maximum * windows + 1)
    counters, limits = _whitespace_rejecting_counters(character_limit)
    config = ChunkingConfig(
        schema_version=1, chunker_version="test-chunker", max_characters=maximum, token_limits=limits,
    )
    chunks = chunk_primary(document, config=config, token_counters=counters)
    assert "".join(chunk.text for chunk in chunks) == document.text
    assert all(chunk.text.strip() for chunk in chunks)
    assert all(chunk.text_start < chunk.text_end for chunk in chunks)
    assert all(
        left.text_end == right.text_start for left, right in zip(chunks, chunks[1:], strict=False)
    )
    first_section = [chunk for chunk in chunks if chunk.section_id == document.sections[0].section_id]
    assert first_section[0].text_start == 0 and first_section[-1].text_end == maximum * windows + 1
    for chunk in chunks:
        assert chunk.token_counts == {name: counter(chunk.text) for name, counter in counters.items()}
        assert chunk.token_counts["fixture_characters"] <= character_limit
    if character_limit == 5000:
        assert len(first_section) == windows
    else:
        assert len(first_section) == windows + 1
        assert first_section[-1].text == "w\n"
