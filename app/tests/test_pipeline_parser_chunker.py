"""Parser and chunker port tests against sanitized, independently specified samples."""

import json
from pathlib import Path

import pytest

from sec_rag.bulk.parsing import ParsingConfig
from sec_rag.pipeline.parser import HtmlFilingParser
from tests.chunker_builders import fixed_chunker

FIXTURES = Path(__file__).parent / "fixtures" / "pipeline"
PARSING_CONFIG = Path(__file__).parents[1] / "config" / "bulk" / "parsing.json"
METADATA = {
    "accession": "0000000001-26-000001",
    "form_type": "10-K",
    "source_url": "https://example.invalid/sample.htm",
}


def _sample():
    source = (FIXTURES / "unclosed_head.html").read_bytes()
    expected = json.loads((FIXTURES / "unclosed_head.golden.json").read_text(encoding="utf-8"))
    return source, expected


def _pipeline():
    parser = HtmlFilingParser(ParsingConfig.from_path(PARSING_CONFIG))
    return parser, fixed_chunker(200)


def test_unclosed_head_still_produces_labeled_chunks():
    source, _ = _sample()
    parser, chunker = _pipeline()
    filing = parser.parse(source, METADATA)
    chunks = chunker.chunk(filing)
    assert chunks
    assert all(chunk.label for chunk in chunks)


def test_sample_filing_matches_golden_chunks_and_exact_spans():
    source, expected = _sample()
    parser, chunker = _pipeline()
    filing = parser.parse(source, METADATA)
    chunks = chunker.chunk(filing)
    assert filing.source == expected["source_text"]
    assert filing.accession == expected["accession"]
    assert [
        {"start": c.start, "end": c.end, "label": c.label, "text": c.text}
        for c in chunks
    ] == expected["chunks"]
    for chunk in chunks:
        assert filing.source[chunk.start:chunk.end] == chunk.text


def test_golden_regeneration_command_is_documented():
    guide = FIXTURES / "README.md"
    assert guide.exists()
    assert "python -m sec_rag.pipeline.golden" in guide.read_text(encoding="utf-8")


def _labelled_text(*paragraphs):
    """The (label, text) of each section of a filing made of these paragraphs."""
    source = "".join(f"<p>{paragraph}</p>" for paragraph in paragraphs)
    parser, _ = _pipeline()
    filing = parser.parse(f"<html><body>{source}</body></html>".encode(), METADATA)
    return [(s.label, filing.source[s.start:s.end]) for s in filing.sections]


@pytest.mark.parametrize("sentence", [
    "Part III incorporates certain information by reference from the proxy statement.",
    "Part III of this Form 10-K incorporates by reference the proxy statement.",
    "Item 10 of this report is incorporated by reference from the proxy statement.",
])
def test_a_cover_sentence_that_opens_like_a_heading_stays_in_the_cover(sentence):
    sections = _labelled_text(
        "DOCUMENTS INCORPORATED BY REFERENCE",
        sentence,
        "This report contains forward-looking statements.",
        "PART I",
        "ITEM 1. Business",
        "Example issuer sells equipment.",
    )

    assert sections == [
        ("Preamble", "DOCUMENTS INCORPORATED BY REFERENCE\n" + sentence
         + "\nThis report contains forward-looking statements.\n"),
        ("Part I", "PART I\n"),
        ("Part I, Item 1", "ITEM 1. Business\nExample issuer sells equipment."),
    ]


@pytest.mark.parametrize("heading, label", [
    ("PART III", "Part III"),
    ("Part III.", "Part III"),
    ("PART II — OTHER INFORMATION", "Part II"),
    ("PART II OTHER INFORMATION", "Part II"),
    ("Part II (continued)", "Part II"),
    ("Item 6 [Reserved]", "Item 6"),
    ("Item 7A Quantitative and Qualitative Disclosures", "Item 7a"),
    ("ITEM 5.MARKET FOR COMMON EQUITY", "Item 5"),
])
def test_part_and_item_headings_label_their_sections(heading, label):
    assert _labelled_text("Cover page.", heading, "Body text.") == [
        ("Preamble", "Cover page.\n"),
        (label, heading + "\nBody text."),
    ]


def test_single_document_sgml_envelope_parses_and_chunks_inner_html():
    inner = b"""<!--HTML document created with filing software-->
<!doctype html><html><head><title>10-K</title></head><body>
<h1>Form 10-K</h1><h2>Part I</h2><h3>Item 1. Business</h3>
<p>Revenue was $10 million in the year ended December 31.</p>
</body></html>"""
    wrapped = b"<SEC-DOCUMENT>0000000001-26-000001.txt\n<DOCUMENT>\n<TYPE>10-Q\n<SEQUENCE>1\n<FILENAME>sample.htm\n<TEXT>\n" + inner + b"\n</TEXT>\n</DOCUMENT>\n</SEC-DOCUMENT>"
    parser, chunker = _pipeline()

    filing = parser.parse(wrapped, METADATA)
    chunks = chunker.chunk(filing)

    assert filing.metadata["form_type"] == "10-K"
    assert filing.metadata["form_type"] != "10-Q"
    assert filing.metadata["accession"] == METADATA["accession"]
    assert chunks
    for chunk in chunks:
        assert filing.source[chunk.start:chunk.end] == chunk.text


def test_wrapped_html_uses_inner_charset_and_preserves_catalog_metadata():
    metadata = {**METADATA, "form": "10-K", "filing_date": "2026-02-03"}
    inner = (
        b"<html><head><meta charset='windows-1252'></head><body>"
        b"<p>R\xe9sum\xe9 revenue rose \x80.</p></body></html>"
    )
    wrapped = b"<DOCUMENT><TYPE>10-Q<TEXT>" + inner + b"</TEXT></DOCUMENT>"
    parser, _ = _pipeline()

    filing = parser.parse(wrapped, metadata)

    assert "R\u00e9sum\u00e9 revenue rose \u20ac." in filing.source
    assert filing.metadata["form_type"] == "10-K"
    assert filing.metadata["filing_date"] == "2026-02-03"


def test_wrapped_html_still_requires_primary_document_metadata():
    wrapped = b"<DOCUMENT><TEXT><p>Filing text.</p></TEXT></DOCUMENT>"
    parser, _ = _pipeline()

    with pytest.raises(ValueError, match="Required primary-document metadata: source_url"):
        parser.parse(wrapped, {"accession": METADATA["accession"], "form": "10-K"})


def test_plain_and_wrapped_html_produce_byte_identical_chunks():
    inner = b"""<!doctype html><html><body><h1>Form 10-K</h1>
<h2>Part I</h2><h3>Item 1. Business</h3><p>Sales increased.</p>
</body></html>"""
    wrapped = b"<DOCUMENT><TYPE>10-K<TEXT>" + inner + b"</TEXT></DOCUMENT>"
    parser, chunker = _pipeline()

    plain_chunks = chunker.chunk(parser.parse(inner, METADATA))
    wrapped_chunks = chunker.chunk(parser.parse(wrapped, METADATA))

    assert [(chunk.start, chunk.end, chunk.label, chunk.text) for chunk in wrapped_chunks] == [
        (chunk.start, chunk.end, chunk.label, chunk.text) for chunk in plain_chunks
    ]


@pytest.mark.parametrize("wrapped", [
    b"<DOCUMENT><TEXT><p>One</p></TEXT></DOCUMENT><DOCUMENT><TEXT><p>Two</p></TEXT></DOCUMENT>",
    b"<DOCUMENT><TYPE>10-K><p>Missing TEXT</p></DOCUMENT>",
    b"<DOCUMENT><TEXT> \n </TEXT></DOCUMENT>",
    b"<DOCUMENT><TEXT>%PDF-1.7\x00binary</TEXT></DOCUMENT>",
    b"<DOCUMENT><TEXT>begin 644 image.jpg\nM0V%T\n`\n</TEXT></DOCUMENT>",
])
def test_invalid_single_document_envelopes_are_rejected(wrapped):
    parser, _ = _pipeline()

    with pytest.raises(ValueError):
        parser.parse(wrapped, METADATA)
