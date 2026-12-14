"""Unit tests for section chunker metadata and overlap."""

from __future__ import annotations

import pytest

from sec_rag.parse.chunk import chunk_section, chunk_sections
from sec_rag.parse.sections import Section

# ── fixtures ──────────────────────────────────────────────────────────────────

_META = dict(
    cik="0000320193",
    ticker="AAPL",
    company="Apple Inc.",
    form_type="10-K",
    fiscal_year=2023,
    fiscal_period="FY",
    filing_date="2023-11-03",
    accession="0000320193-23-000106",
)


def _make_section(item: str = "1", n_sentences: int = 50) -> Section:
    text = " ".join(
        [
            f"This is sentence number {i} of the section about important topics."
            for i in range(n_sentences)
        ]
    )
    return Section(item=item, title="Business", text=text, lineage=f"10-K.{item}")


# ── tests ─────────────────────────────────────────────────────────────────────


def test_chunk_returns_list() -> None:
    section = _make_section(n_sentences=5)
    chunks = chunk_section(section, **_META)
    assert isinstance(chunks, list)


def test_chunk_non_empty_section() -> None:
    section = _make_section(n_sentences=30)
    chunks = chunk_section(section, **_META)
    assert len(chunks) >= 1


def test_chunk_metadata_fields() -> None:
    section = _make_section(n_sentences=10)
    chunks = chunk_section(section, **_META)
    for chunk in chunks:
        assert chunk.cik == "0000320193"
        assert chunk.ticker == "AAPL"
        assert chunk.company == "Apple Inc."
        assert chunk.form_type == "10-K"
        assert chunk.fiscal_year == 2023
        assert chunk.fiscal_period == "FY"
        assert chunk.filing_date == "2023-11-03"
        assert chunk.accession == "0000320193-23-000106"
        assert chunk.item == "1"
        assert chunk.section_title == "Business"
        assert chunk.parent_id == "0000320193-23-000106/1/section"


def test_chunk_id_format() -> None:
    section = _make_section(n_sentences=10)
    chunks = chunk_section(section, **_META)
    for i, chunk in enumerate(chunks):
        expected_id = f"{chunk.parent_id}/{chunk.chunk_index}"
        assert chunk.chunk_id == expected_id
        assert chunk.chunk_index == i


def test_chunk_text_non_empty() -> None:
    section = _make_section(n_sentences=10)
    chunks = chunk_section(section, **_META)
    for chunk in chunks:
        assert len(chunk.text.strip()) > 0


def test_chunk_to_dict_has_all_keys() -> None:
    section = _make_section(n_sentences=5)
    chunks = chunk_section(section, **_META)
    assert chunks
    d = chunks[0].to_dict()
    required_keys = {
        "cik",
        "ticker",
        "company",
        "form_type",
        "fiscal_year",
        "fiscal_period",
        "filing_date",
        "accession",
        "item",
        "section_title",
        "parent_id",
        "chunk_index",
        "chunk_id",
        "text",
    }
    assert required_keys.issubset(set(d.keys()))


def test_chunk_respects_token_limit() -> None:
    """Each chunk should not greatly exceed chunk_tokens * 4 chars."""
    section = _make_section(n_sentences=200)
    chunk_tokens = 512
    chunks = chunk_section(section, **_META, chunk_tokens=chunk_tokens, overlap_tokens=64)
    char_limit = chunk_tokens * 4 * 2  # allow 2x for the last chunk / overlap
    for chunk in chunks:
        assert len(chunk.text) <= char_limit, (
            f"Chunk too long: {len(chunk.text)} chars (limit {char_limit})"
        )


def test_chunk_multiple_sections() -> None:
    sections = [
        _make_section(item="1", n_sentences=20),
        _make_section(item="1a", n_sentences=20),
        _make_section(item="7", n_sentences=20),
    ]
    sections[1].title = "Risk Factors"
    sections[2].title = "MD&A"
    chunks = chunk_sections(sections, **_META)
    items_present = {c.item for c in chunks}
    assert "1" in items_present
    assert "1a" in items_present
    assert "7" in items_present


def test_empty_section_yields_no_chunks() -> None:
    section = Section(item="1", title="Business", text="", lineage="10-K.1")
    chunks = chunk_section(section, **_META)
    assert chunks == []


def test_overlap_gte_chunk_tokens_raises() -> None:
    """overlap_tokens >= chunk_tokens must raise ValueError immediately (no hang)."""
    section = Section(item="1", title="Business", text="Some text.", lineage="10-K.1")
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_section(section, **_META, chunk_tokens=100, overlap_tokens=200)


def test_overlap_equal_chunk_tokens_raises() -> None:
    """overlap_tokens == chunk_tokens must also raise ValueError (boundary case)."""
    section = Section(item="1", title="Business", text="Some text.", lineage="10-K.1")
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_section(section, **_META, chunk_tokens=64, overlap_tokens=64)


def test_oversized_single_segment_hard_split() -> None:
    """A single sentence longer than chunk_chars must be split into multiple chunks.

    Regression test: a ~3000-char sentence with no
    sentence-ending punctuation was emitted as one chunk exceeding chunk_chars.
    Each emitted chunk must satisfy ``len(text) <= chunk_tokens * 4``.
    """
    chunk_tokens = 512
    chunk_chars = chunk_tokens * 4  # 2048 chars

    # Build a single ~3000-char sentence with no sentence breaks so the
    # sentence splitter returns exactly one segment.
    long_sentence = "A" * 3000
    section = Section(item="1", title="Business", text=long_sentence, lineage="10-K.1")

    chunks = chunk_section(section, **_META, chunk_tokens=chunk_tokens, overlap_tokens=64)

    # Must produce more than one chunk because 3000 > 2048
    assert len(chunks) > 1, (
        f"Expected multiple chunks for a {len(long_sentence)}-char sentence, got {len(chunks)}"
    )
    # Every chunk must respect the hard budget
    for chunk in chunks:
        assert len(chunk.text) <= chunk_chars, (
            f"Chunk exceeds budget: {len(chunk.text)} chars (limit {chunk_chars})"
        )
