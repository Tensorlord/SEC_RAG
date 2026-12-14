"""Chunker parameters: size, overlap and boundary rule, checked with sections built
in the tests."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from sec_rag.pipeline.chunker import CharacterChunker
from sec_rag.pipeline.parser import FilingSection, ParsedFiling

ACCESSION = "0000000001-26-000001"
CHUNKING_CONFIG = Path(__file__).parents[1] / "config" / "bulk" / "chunking.json"
SERVICE_CONFIG = Path(__file__).parents[1] / "config" / "on_demand.v1.json"


def chunker(max_characters, *, overlap=0, boundary="fixed", window=1):
    return CharacterChunker(
        max_characters=max_characters, overlap_characters=overlap, boundary=boundary,
        boundary_window_characters=window,
    )


def filing(source, *sections):
    """A filing whose sections are given as (label, start, end)."""
    return ParsedFiling(
        ACCESSION, source, tuple(FilingSection(*section) for section in sections), {}
    )


def random_filing(seed: int) -> ParsedFiling:
    """Prose-like text with words, line breaks and runs without any whitespace."""
    rng = random.Random(seed)
    pieces = []
    while sum(map(len, pieces)) < 3000:
        kind = rng.random()
        if kind < 0.6:
            pieces.append("w" * rng.randint(1, 12) + " ")
        elif kind < 0.8:
            pieces.append("x" * rng.randint(1, 12) + "\n")
        else:
            pieces.append("y" * rng.randint(20, 90))  # longer than a small window
    source = "".join(pieces)
    first = rng.randint(1, 700)
    second = rng.randint(first + 1, len(source) - 5)
    return filing(source, ("Item 1", 0, first), ("Item 2", first, second), ("Item 3", second, len(source)))


SEEDS = range(25)
SETTINGS = [
    (50, 0, "fixed", 10), (50, 12, "fixed", 10), (120, 0, "block", 30), (120, 25, "block", 30),
    (80, 0, "block", 80), (80, 40, "block", 40), (7, 0, "block", 3),
]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("size", "overlap", "boundary", "window"), SETTINGS)
def test_every_chunk_is_a_slice_of_the_source_inside_one_section_and_within_the_limit(
    seed, size, overlap, boundary, window
):
    parsed = random_filing(seed)
    chunks = chunker(size, overlap=overlap, boundary=boundary, window=window).chunk(parsed)
    assert chunks
    for item in chunks:
        assert item.text == parsed.source[item.start : item.end]
        assert 0 < item.end - item.start <= size
        assert item.accession == ACCESSION
        containing = [s for s in parsed.sections if s.start <= item.start and item.end <= s.end]
        assert [s.label for s in containing] == [item.label]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("size", "boundary", "window"),
                         [(50, "fixed", 10), (120, "block", 30), (80, "block", 80), (7, "block", 3)])
def test_without_overlap_the_chunks_of_a_section_tile_it_exactly(seed, size, boundary, window):
    parsed = random_filing(seed)
    chunks = chunker(size, boundary=boundary, window=window).chunk(parsed)
    for section in parsed.sections:
        inside = [c for c in chunks if c.label == section.label]
        assert inside[0].start == section.start
        assert inside[-1].end == section.end
        assert all(a.end == b.start for a, b in zip(inside, inside[1:], strict=False))


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize(("size", "overlap", "boundary", "window"),
                         [(50, 12, "fixed", 10), (120, 25, "block", 30), (80, 40, "block", 40)])
def test_with_overlap_each_chunk_starts_overlap_characters_before_the_previous_end(
    seed, size, overlap, boundary, window
):
    parsed = random_filing(seed)
    chunks = chunker(size, overlap=overlap, boundary=boundary, window=window).chunk(parsed)
    for section in parsed.sections:
        inside = [c for c in chunks if c.label == section.label]
        assert inside[0].start == section.start and inside[-1].end == section.end
        for earlier, later in zip(inside, inside[1:], strict=False):
            assert later.start == earlier.end - overlap
            assert later.start > earlier.start
        # every character of the section is in some chunk
        covered = set()
        for item in inside:
            covered.update(range(item.start, item.end))
        assert covered == set(range(section.start, section.end))


def test_fixed_boundary_cuts_every_max_characters_and_the_last_chunk_is_shorter():
    source = "abcdefghij" * 3 + "kl"  # 32 characters
    chunks = chunker(10).chunk(filing(source, ("Item 1", 0, 32)))
    assert [(c.start, c.end) for c in chunks] == [(0, 10), (10, 20), (20, 30), (30, 32)]


def test_fixed_overlap_example():
    source = "0123456789" * 3  # 30 characters
    chunks = chunker(10, overlap=4).chunk(filing(source, ("Item 1", 0, 30)))
    assert [(c.start, c.end) for c in chunks] == [(0, 10), (6, 16), (12, 22), (18, 28), (24, 30)]


def test_a_section_that_fits_in_one_chunk_is_one_chunk_for_every_boundary_rule():
    source = "short section\ntext"
    for boundary in ("fixed", "block"):
        chunks = chunker(100, overlap=10, boundary=boundary, window=20).chunk(
            filing(source, ("Item 1", 0, len(source))))
        assert [(c.start, c.end) for c in chunks] == [(0, len(source))]


def test_an_empty_section_gives_no_chunk():
    chunks = chunker(10).chunk(filing("abc", ("Item 1", 0, 0), ("Item 2", 0, 3)))
    assert [(c.label, c.start, c.end) for c in chunks] == [("Item 2", 0, 3)]


def test_block_cuts_after_the_last_line_break_inside_the_window():
    # limit 20; window 8 covers indices 12..19; line breaks at 5, 14 and 17 ("\n"), a space at 18.
    source = "aaaaa\nbbbbbbbb\ncc\ndd ee" + "f" * 10
    assert source[5] == "\n" and source[14] == "\n" and source[17] == "\n" and source[18] == "d"
    first = chunker(20, boundary="block", window=8).chunk(filing(source, ("Item 1", 0, len(source))))[0]
    assert (first.start, first.end) == (0, 18)  # the last line break in 12..19 is index 17
    assert first.text.endswith("\n")


def test_block_prefers_a_line_break_to_a_later_space_in_the_window():
    source = "aaaa bbbb\ncccc dddd eeee ffff"  # limit 20; window 10 covers 10..19; no break there
    parsed = filing(source, ("Item 1", 0, len(source)))
    # a line break exists only at index 9, outside the window: the last space (index 14... ) wins
    first = chunker(20, boundary="block", window=10).chunk(parsed)[0]
    assert source[: first.end].endswith(" ") and first.end == 20 - 10 + source[10:20].rfind(" ") + 1
    # widen the window to include the line break: a space still comes later, but the line break wins
    wide = chunker(20, boundary="block", window=11).chunk(parsed)[0]
    assert wide.end == 10 and wide.text.endswith("\n")


def test_block_cuts_at_the_last_whitespace_when_the_window_has_no_line_break():
    source = "aaaaaaaaaa bbbbb ccccccccccccc"
    first = chunker(20, boundary="block", window=8).chunk(filing(source, ("Item 1", 0, len(source))))[0]
    assert first.end == 17  # the space at index 16 is the last in 12..19; the chunk ends after it
    assert first.text == "aaaaaaaaaa bbbbb "


def test_block_cuts_at_the_limit_when_the_window_holds_no_whitespace():
    source = "a" * 15 + " " + "b" * 40  # the only space is at 15, before the window 20-4..19
    first = chunker(20, boundary="block", window=4).chunk(filing(source, ("Item 1", 0, len(source))))[0]
    assert (first.start, first.end) == (0, 20)


def test_block_does_not_look_for_a_break_before_the_window():
    source = "a\n" + "b" * 30
    first = chunker(10, boundary="block", window=3).chunk(filing(source, ("Item 1", 0, len(source))))[0]
    assert first.end == 10


@pytest.mark.parametrize("seed", SEEDS)
def test_block_ends_each_nonfinal_chunk_where_the_specification_says(seed):
    parsed = random_filing(seed)
    size, window = 120, 30
    chunks = chunker(size, boundary="block", window=window).chunk(parsed)
    for item in chunks:
        section = next(s for s in parsed.sections if s.label == item.label)
        limit = item.start + size
        if limit >= section.end:
            assert item.end == section.end
            continue
        tail = parsed.source[limit - window : limit]
        if "\n" in tail:
            expected = limit - window + tail.rfind("\n") + 1
        elif any(ch.isspace() for ch in tail):
            expected = limit - window + max(i for i, ch in enumerate(tail) if ch.isspace()) + 1
        else:
            expected = limit
        assert item.end == expected


def test_production_values_reproduce_the_chunks_of_the_original_algorithm():
    from sec_rag.bulk.parsing import ChunkingConfig
    from sec_rag.pipeline.chunker import ChunkingOptions, build_chunker

    size = ChunkingConfig.from_path(CHUNKING_CONFIG).max_characters
    options = json.loads(SERVICE_CONFIG.read_text(encoding="utf-8"))["retrieval"]["chunking"]
    production = build_chunker(size, ChunkingOptions.from_mapping(options))
    parsed = random_filing(3)
    parsed = filing(parsed.source * 3, ("Item 1", 0, 2500), ("Item 2", 2500, 8000))
    expected = []
    for section in parsed.sections:  # the original rule: cut every max_characters, no overlap
        start = section.start
        while start < section.end:
            end = min(start + size, section.end)
            expected.append((section.label, start, end, parsed.source[start:end]))
            start = end
    produced = [(c.label, c.start, c.end, c.text) for c in production.chunk(parsed)]
    assert produced == expected
    assert (size, options["overlap_characters"], options["boundary"]) == (1200, 0, "fixed")


@pytest.mark.parametrize(
    "arguments",
    [
        {"max_characters": 0}, {"max_characters": True}, {"max_characters": 1.5},
        {"overlap_characters": -1}, {"overlap_characters": 50}, {"overlap_characters": 51},
        {"overlap_characters": 1.0}, {"boundary": "sentence"}, {"boundary": None},
        {"boundary_window_characters": 0}, {"boundary_window_characters": 51},
        {"boundary": "block", "boundary_window_characters": 30, "overlap_characters": 21},
    ],
)
def test_invalid_chunker_parameters_are_refused(arguments):
    valid = {"max_characters": 50, "overlap_characters": 0, "boundary": "fixed",
             "boundary_window_characters": 10}
    with pytest.raises(ValueError):
        CharacterChunker(**{**valid, **arguments})


def test_block_overlap_may_use_the_rest_of_the_limit_after_the_window():
    CharacterChunker(max_characters=50, overlap_characters=20, boundary="block",
                     boundary_window_characters=30)  # 20 + 30 = 50: allowed


def test_the_parameters_that_decide_the_chunks_are_exposed():
    item = chunker(50, overlap=5, boundary="block", window=9)
    assert item.index_parameters == {
        "max_characters": 50, "overlap_characters": 5, "boundary": "block",
        "boundary_window_characters": 9,
    }


VALID_OPTIONS = {"overlap_characters": 0, "boundary": "fixed", "boundary_window_characters": 200}


@pytest.mark.parametrize("missing", sorted(VALID_OPTIONS))
def test_the_options_name_a_missing_key(missing):
    from sec_rag.errors import ConfigurationError
    from sec_rag.pipeline.chunker import ChunkingOptions

    values = {key: value for key, value in VALID_OPTIONS.items() if key != missing}
    with pytest.raises(ConfigurationError, match=f"retrieval.chunking.{missing} is missing"):
        ChunkingOptions.from_mapping(values)


@pytest.mark.parametrize(
    ("key", "value"),
    [("overlap_characters", -5), ("overlap_characters", 1.0), ("boundary", "paragraph"),
     ("boundary_window_characters", "wide"), ("boundary_window_characters", 0), ("unread", 1)],
)
def test_the_options_name_an_invalid_or_unknown_key(key, value):
    from sec_rag.errors import ConfigurationError
    from sec_rag.pipeline.chunker import ChunkingOptions

    with pytest.raises(ConfigurationError, match=f"retrieval.chunking.{key}"):
        ChunkingOptions.from_mapping({**VALID_OPTIONS, key: value})


@pytest.mark.parametrize(
    ("size", "options", "named"),
    [(0, VALID_OPTIONS, "chunking.max_characters"),
     (200, {**VALID_OPTIONS, "overlap_characters": 200}, "retrieval.chunking.overlap_characters"),
     (100, VALID_OPTIONS, "retrieval.chunking.boundary_window_characters")],
)
def test_a_value_the_chunker_refuses_is_named_by_its_key(size, options, named):
    from sec_rag.errors import ConfigurationError
    from sec_rag.pipeline.chunker import ChunkingOptions, build_chunker

    with pytest.raises(ConfigurationError, match=named.replace(".", r"\.")):
        build_chunker(size, ChunkingOptions.from_mapping(options))
