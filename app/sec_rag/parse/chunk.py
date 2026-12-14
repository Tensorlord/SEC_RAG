"""Section-aware chunker for SEC 10-K sections.

Splits each :class:`~sec_rag.parse.sections.Section` into overlapping
child chunks of approximately *chunk_tokens* tokens (default 512), with
*overlap_tokens* (default 64) of context carried over between chunks.

Token estimation: 1 token ~= 4 characters (conservative approximation
that avoids a heavyweight tokenizer dependency).

Each output chunk carries full filing metadata::

    {
        "cik": "0000320193",
        "ticker": "AAPL",
        "company": "Apple Inc.",
        "form_type": "10-K",
        "fiscal_year": 2023,
        "fiscal_period": "FY",
        "filing_date": "2023-11-03",
        "accession": "0000320193-23-000106",
        "item": "1a",
        "section_title": "Risk Factors",
        "parent_id": "<accession>/<item>/section",
        "chunk_index": 0,
        "chunk_id": "<parent_id>/0",
        "text": "...",
    }
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from sec_rag.parse.sections import Section

# Characters per token (rough approximation; 1 tok ≈ 4 chars in English)
_CHARS_PER_TOKEN = 4


@dataclass
class Chunk:
    """A single child chunk emitted by the chunker.

    All metadata fields are required for downstream indexing.
    """

    cik: str
    ticker: str
    company: str
    form_type: str
    fiscal_year: int
    fiscal_period: str
    filing_date: str
    accession: str
    item: str
    section_title: str
    parent_id: str
    chunk_index: int
    chunk_id: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "cik": self.cik,
            "ticker": self.ticker,
            "company": self.company,
            "form_type": self.form_type,
            "fiscal_year": self.fiscal_year,
            "fiscal_period": self.fiscal_period,
            "filing_date": self.filing_date,
            "accession": self.accession,
            "item": self.item,
            "section_title": self.section_title,
            "parent_id": self.parent_id,
            "chunk_index": self.chunk_index,
            "chunk_id": self.chunk_id,
            "text": self.text,
        }


def _split_into_sentences(text: str) -> list[str]:
    """Split *text* into sentence-ish segments.

    Uses a simple regex; good enough for financial prose.
    """
    # Split on sentence-ending punctuation followed by whitespace or end
    segments = re.split(r"(?<=[.!?])\s+", text)
    return [s for s in segments if s.strip()]


def chunk_section(
    section: Section,
    *,
    cik: str,
    ticker: str,
    company: str,
    form_type: str,
    fiscal_year: int,
    fiscal_period: str,
    filing_date: str,
    accession: str,
    chunk_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[Chunk]:
    """Split *section* into overlapping child chunks with full metadata.

    Args:
        section: A parsed :class:`~sec_rag.parse.sections.Section`.
        cik: Zero-padded 10-char CIK.
        ticker: Ticker symbol (upper-case).
        company: Company display name.
        form_type: SEC form type (e.g. ``"10-K"``).
        fiscal_year: Fiscal year integer (e.g. ``2023``).
        fiscal_period: Period label (e.g. ``"FY"``).
        filing_date: ISO-format filing date string.
        accession: Accession number with dashes.
        chunk_tokens: Target chunk size in tokens.
        overlap_tokens: Overlap size in tokens.

    Returns:
        List of :class:`Chunk` instances.
    """
    if overlap_tokens >= chunk_tokens:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be less than chunk_tokens "
            f"({chunk_tokens}); otherwise the sliding window step is <= 0 and "
            "the chunker would loop infinitely."
        )

    chunk_chars = chunk_tokens * _CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * _CHARS_PER_TOKEN

    parent_id = f"{accession}/{section.item}/section"

    text = section.text.strip()
    if not text:
        return []

    # Split into sentences first; then greedily pack into chunks.
    sentences = _split_into_sentences(text)
    if not sentences:
        return []

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_len = 0
    chunk_index = 0

    def _make_chunk(sentence_list: list[str], idx: int) -> Chunk:
        body = " ".join(sentence_list).strip()
        chunk_id = f"{parent_id}/{idx}"
        return Chunk(
            cik=cik,
            ticker=ticker,
            company=company,
            form_type=form_type,
            fiscal_year=fiscal_year,
            fiscal_period=fiscal_period,
            filing_date=filing_date,
            accession=accession,
            item=section.item,
            section_title=section.title,
            parent_id=parent_id,
            chunk_index=idx,
            chunk_id=chunk_id,
            text=body,
        )

    for sentence in sentences:
        s_len = len(sentence)

        # Hard-split a single segment that is itself longer than the budget.
        # This guarantees no emitted chunk exceeds chunk_chars.
        if s_len > chunk_chars:
            # First flush whatever is in the buffer
            if buf:
                chunks.append(_make_chunk(buf, chunk_index))
                chunk_index += 1
                buf = []
                buf_len = 0
            # Slide a window over the oversized sentence with overlap
            start = 0
            while start < s_len:
                end = min(start + chunk_chars, s_len)
                chunks.append(_make_chunk([sentence[start:end]], chunk_index))
                chunk_index += 1
                start += chunk_chars - overlap_chars
            continue

        if buf_len + s_len > chunk_chars and buf:
            # Flush current buffer
            chunks.append(_make_chunk(buf, chunk_index))
            chunk_index += 1
            # Keep overlap: retain sentences that fit within overlap_chars
            overlap_buf: list[str] = []
            overlap_len = 0
            for s in reversed(buf):
                if overlap_len + len(s) <= overlap_chars:
                    overlap_buf.insert(0, s)
                    overlap_len += len(s)
                else:
                    break
            buf = overlap_buf
            buf_len = overlap_len

        buf.append(sentence)
        buf_len += s_len

    # Flush remaining content
    if buf:
        chunks.append(_make_chunk(buf, chunk_index))

    return chunks


def chunk_sections(
    sections: list[Section],
    *,
    cik: str,
    ticker: str,
    company: str,
    form_type: str,
    fiscal_year: int,
    fiscal_period: str,
    filing_date: str,
    accession: str,
    chunk_tokens: int = 512,
    overlap_tokens: int = 64,
) -> list[Chunk]:
    """Chunk all *sections* and return a flat list of :class:`Chunk` objects.

    Convenience wrapper around :func:`chunk_section`.
    """
    all_chunks: list[Chunk] = []
    for section in sections:
        all_chunks.extend(
            chunk_section(
                section,
                cik=cik,
                ticker=ticker,
                company=company,
                form_type=form_type,
                fiscal_year=fiscal_year,
                fiscal_period=fiscal_period,
                filing_date=filing_date,
                accession=accession,
                chunk_tokens=chunk_tokens,
                overlap_tokens=overlap_tokens,
            )
        )
    return all_chunks
