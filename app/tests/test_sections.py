"""Unit tests for the section parser (regex path only — no live SEC calls)."""

from __future__ import annotations

from unittest.mock import MagicMock

from sec_rag.parse.sections import (
    MIN_SECTION_CHARS,
    TARGET_ITEMS,
    Section,
    _clean_text,
    _extract_financial_statements_from_text,
    _extract_via_regex,
    _html_to_text,
    _is_incorporated_by_reference,
    _needs_fallback,
    extract_sections,
)

# ── _clean_text ───────────────────────────────────────────────────────────────


def test_clean_text_collapses_blank_lines() -> None:
    raw = "line1\n\n\n\n\nline2"
    result = _clean_text(raw)
    assert "\n\n\n" not in result


def test_clean_text_collapses_spaces() -> None:
    raw = "word1   word2\t\tword3"
    result = _clean_text(raw)
    assert "  " not in result


# ── _html_to_text ─────────────────────────────────────────────────────────────


def test_html_to_text_strips_tags() -> None:
    html = "<p>Hello <b>World</b></p>"
    result = _html_to_text(html)
    assert "<" not in result
    assert "Hello" in result
    assert "World" in result


def test_html_to_text_decodes_entities() -> None:
    html = "AT&amp;T &nbsp; &lt;ticker&gt;"
    result = _html_to_text(html)
    assert "AT&T" in result


# ── _extract_via_regex ────────────────────────────────────────────────────────


_SAMPLE_10K = """
Some header content about the company.

ITEM 1.  BUSINESS

Apple Inc. designs, manufactures, and markets smartphones. This is a long
description of the business that spans multiple sentences and paragraphs.
The company sells products worldwide.

ITEM 1A. Risk Factors

The following risk factors could materially affect our business, financial
condition, and results of operations. There are many risks.

ITEM 7.  MANAGEMENT'S DISCUSSION AND ANALYSIS

Management's discussion goes here. Revenue was $394B.

ITEM 8.  FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA

The financial statements are presented below.
"""


def test_regex_extraction_finds_item_1() -> None:
    sections = _extract_via_regex(_SAMPLE_10K)
    assert "1" in sections, f"Expected item '1', got keys: {list(sections)}"


def test_regex_extraction_finds_item_1a() -> None:
    sections = _extract_via_regex(_SAMPLE_10K)
    assert "1a" in sections, f"Expected item '1a', got keys: {list(sections)}"


def test_regex_extraction_finds_item_7() -> None:
    sections = _extract_via_regex(_SAMPLE_10K)
    assert "7" in sections


def test_regex_extraction_finds_item_8() -> None:
    sections = _extract_via_regex(_SAMPLE_10K)
    assert "8" in sections


def test_regex_extraction_text_non_empty() -> None:
    sections = _extract_via_regex(_SAMPLE_10K)
    for key, section in sections.items():
        assert len(section.text.strip()) > 10, f"Item {key} has empty text"


def test_regex_extraction_lineage_format() -> None:
    sections = _extract_via_regex(_SAMPLE_10K)
    for key, section in sections.items():
        assert section.lineage == f"10-K.{key}", f"Bad lineage for item {key}: {section.lineage!r}"


def test_regex_extraction_deduplicates_items() -> None:
    """Repeated item headers (e.g. in Table of Contents) should not cause duplicates."""
    repeated = _SAMPLE_10K + "\n\nITEM 1. BUSINESS\n\nDuplicate content.\n"
    sections = _extract_via_regex(repeated)
    # Should only have one entry per item key
    assert list(sections.keys()).count("1") == 1


def test_section_dataclass() -> None:
    s = Section(item="7", title="MD&A", text="Some text.", lineage="10-K.7")
    assert s.item == "7"
    assert s.title == "MD&A"
    assert s.lineage == "10-K.7"


def test_target_items_coverage() -> None:
    """TARGET_ITEMS must include items 1, 1a, 7, 8."""
    assert "1" in TARGET_ITEMS
    assert "1a" in TARGET_ITEMS
    assert "7" in TARGET_ITEMS
    assert "8" in TARGET_ITEMS


# ── _needs_fallback ───────────────────────────────────────────────────────────


def test_needs_fallback_returns_true_for_short_section() -> None:
    """A section shorter than MIN_SECTION_CHARS should trigger fallback."""
    short_text = "ITEM 8. Financial Statements and Supplementary Data"
    assert len(short_text) < MIN_SECTION_CHARS
    section = Section(item="8", title="Financial Statements", text=short_text, lineage="10-K.8")
    assert _needs_fallback(section) is True


def test_needs_fallback_returns_false_for_full_section() -> None:
    """A section at or above MIN_SECTION_CHARS should NOT trigger fallback."""
    # Build text that is definitely longer than the threshold
    long_text = "Revenue increased significantly. " * 50  # ~1650 chars
    assert len(long_text.strip()) >= MIN_SECTION_CHARS
    section = Section(item="8", title="Financial Statements", text=long_text, lineage="10-K.8")
    assert _needs_fallback(section) is False


def test_needs_fallback_boundary_below() -> None:
    """One character below MIN_SECTION_CHARS → needs fallback."""
    text = "x" * (MIN_SECTION_CHARS - 1)
    section = Section(item="1", title="Business", text=text, lineage="10-K.1")
    assert _needs_fallback(section) is True


def test_needs_fallback_boundary_at_threshold() -> None:
    """Exactly MIN_SECTION_CHARS characters → does NOT need fallback."""
    text = "x" * MIN_SECTION_CHARS
    section = Section(item="1", title="Business", text=text, lineage="10-K.1")
    assert _needs_fallback(section) is False


# ── extract_sections: per-item fallback ──────────────────────────────────────

# A synthetic filing raw text with all four items.  Item 8 content is
# deliberately long (> MIN_SECTION_CHARS) so the regex can recover it.
_SYNTHETIC_RAW_10K = """
ANNUAL REPORT ON FORM 10-K

ITEM 1.  BUSINESS

SynthCorp designs and sells widgets. Our business model is based on
recurring revenue from subscription services. We have operations in
North America, Europe, and Asia-Pacific.

ITEM 1A. RISK FACTORS

Market competition is intense. We may not be able to maintain our
current pricing. Supply chain disruptions could affect our margins.
These risks could have a material adverse effect on our business.

ITEM 7.  MANAGEMENT'S DISCUSSION AND ANALYSIS

Revenue for fiscal year 2023 was $5.2 billion, an increase of 12%
compared to fiscal year 2022. Operating income was $1.1 billion.
We expect continued growth in our subscription business.

ITEM 8.  FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA

The consolidated balance sheets, statements of operations, statements
of cash flows, and notes to consolidated financial statements are
included herein. Total assets were $42 billion. Cash and equivalents
totaled $8.5 billion. Long-term debt was $6.2 billion. Net income for
the fiscal year ended January 29, 2023 was $4.4 billion. Earnings
per diluted share were $1.74. The Board of Directors declared quarterly
dividends. Capital expenditures were $1.2 billion. Depreciation and
amortization was $800 million. Return on equity was 18.5%.
"""


def _make_mock_filing(
    edgartools_item8_text: str,
    primary_document_raw: str,
) -> MagicMock:
    """Build a minimal mock edgar.Filing for testing extract_sections.

    The mock patches:
    - filing.obj() -> tenk with tenk.sections.items() returning a dict
      that has part_ii_item_8 set to a short/truncated section object.
    - filing.text() -> the full synthetic raw text for regex / anchor fallback.

    ``_get_raw_filing_text`` uses ``filing.text()`` (the edgartools API for
    plain-text rendering).  ``filing.primary_document`` returns a filename
    string in edgartools, not a document object — it is explicitly set here
    to mirror real behaviour.
    """
    # Build the section object that edgartools returns for item 8
    item8_sec_obj = MagicMock()
    item8_sec_obj.text = edgartools_item8_text  # short/truncated

    # tenk.sections.items() should return all four items, but item 8 is short
    long_item_text = "x" * 1000  # long enough to pass the min-length guard
    long_sec_obj = MagicMock()
    long_sec_obj.text = long_item_text

    sections_dict = {
        "part_i_item_1": long_sec_obj,
        "part_i_item_1a": long_sec_obj,
        "part_ii_item_7": long_sec_obj,
        "part_ii_item_8": item8_sec_obj,
    }
    tenk_sections = MagicMock()
    tenk_sections.items.return_value = sections_dict.items()

    tenk = MagicMock()
    tenk.sections = tenk_sections
    # Ensure named-attribute fallback doesn't interfere (no extra attrs)
    tenk.business = None
    tenk.risk_factors = None
    tenk.management_discussion = None

    filing = MagicMock()
    filing.obj.return_value = tenk

    # filing.text() is the correct API used by _get_raw_filing_text.
    filing.text.return_value = primary_document_raw
    filing.html.return_value = None
    filing.full_text_submission = None
    # primary_document is a filename string in modern edgartools (not a doc object)
    filing.primary_document = "synthcorp-20230129.htm"
    filing.document = None

    return filing


def test_extract_sections_fallback_when_item_too_short() -> None:
    """extract_sections must use regex when an edgartools section is too short."""
    # edgartools returns only 100 chars for item 8 (clearly heading-only)
    short_item8 = "Item 8. Financial Statements and Supplementary Data"
    assert len(short_item8) < MIN_SECTION_CHARS

    mock_filing = _make_mock_filing(
        edgartools_item8_text=short_item8,
        primary_document_raw=_SYNTHETIC_RAW_10K,
    )

    result = extract_sections(mock_filing)

    # Should return sections for all four items
    keys = {s.item for s in result}
    assert "8" in keys, f"Item 8 not found in result. Keys: {keys}"

    # Item 8 must now be full-length (recovered from regex)
    item8 = next(s for s in result if s.item == "8")
    assert len(item8.text.strip()) >= MIN_SECTION_CHARS, (
        f"Item 8 still too short after fallback: {len(item8.text.strip())} chars"
    )
    # The recovered text must contain financial content (not just the heading)
    assert "financial" in item8.text.lower() or "balance" in item8.text.lower(), (
        f"Item 8 text doesn't look like real content: {item8.text[:200]!r}"
    )


def test_extract_sections_no_fallback_when_item_long_enough() -> None:
    """extract_sections must NOT replace a section that meets the min-length."""
    # edgartools returns a long (non-truncated) item 8
    long_item8 = "Financial data and statements. " * 50  # ~1550 chars
    assert len(long_item8.strip()) >= MIN_SECTION_CHARS

    mock_filing = _make_mock_filing(
        edgartools_item8_text=long_item8,
        primary_document_raw=_SYNTHETIC_RAW_10K,
    )

    result = extract_sections(mock_filing)

    item8 = next((s for s in result if s.item == "8"), None)
    assert item8 is not None, "Item 8 not in result"
    # The text should be the long edgartools text, not the regex-recovered one
    assert len(item8.text.strip()) >= MIN_SECTION_CHARS


def test_extract_sections_fallback_recovers_larger_body() -> None:
    """Regex fallback must produce MORE chars than the truncated edgartools text."""
    short_item8 = "ITEM 8. Financial Statements"  # ~28 chars
    mock_filing = _make_mock_filing(
        edgartools_item8_text=short_item8,
        primary_document_raw=_SYNTHETIC_RAW_10K,
    )

    result = extract_sections(mock_filing)
    item8 = next((s for s in result if s.item == "8"), None)
    assert item8 is not None

    # Recovered text must be significantly longer than the 28-char stub
    assert len(item8.text.strip()) > len(short_item8.strip()) + 100, (
        f"Regex did not significantly improve item 8 length. Got: {len(item8.text.strip())} chars"
    )


# ── _is_incorporated_by_reference ─────────────────────────────────────────────


def test_is_incorporated_by_reference_detects_nvda_style() -> None:
    """Detect the 'set forth in our consolidated financial statements' phrase."""
    nvda_stub = (
        "ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA\n\n"
        "The information required by this Item is set forth in our "
        "Consolidated Financial Statements and Notes thereto included in "
        "this Annual Report on Form 10-K."
    )
    assert _is_incorporated_by_reference(nvda_stub) is True


def test_is_incorporated_by_reference_detects_explicit_phrase() -> None:
    """Detect 'incorporated by reference' verbatim."""
    stub = "The financial statements are incorporated by reference from Exhibit 99."
    assert _is_incorporated_by_reference(stub) is True


def test_is_incorporated_by_reference_false_for_real_content() -> None:
    """A section with real financial content should NOT be flagged as a stub."""
    real_content = (
        "CONSOLIDATED BALANCE SHEETS\n"
        "Total assets: $42,000 million\n"
        "Total liabilities: $20,000 million\n"
        "Shareholders equity: $22,000 million\n"
        "Net income for the year was $4,400 million.\n"
        "Revenue grew 61% year over year.\n"
    )
    assert _is_incorporated_by_reference(real_content) is False


# ── _extract_financial_statements_from_text ───────────────────────────────────

# A synthetic filing text that mirrors NVDA's structure:
# - Item 8 stub (incorporated by reference)
# - Item 9 immediately after
# - Real financial statements appear later (after F-pages TOC)
#   anchored by "Report of Independent Registered Public Accounting Firm"
_FS_BODY = (
    "Report of Independent Registered Public Accounting Firm\n\n"
    "To the Board of Directors and Shareholders of SynthCorp, Inc.\n\n"
    "CONSOLIDATED STATEMENTS OF INCOME\n"
    "For the fiscal year ended January 29, 2023\n\n"
    "Revenue                              $16,675\n"
    "Cost of revenue                       (6,279)\n"
    "Gross profit                          10,396\n"
    "Operating expenses                    (4,100)\n"
    "Operating income                       6,296\n"
    "Net income                             4,368\n\n"
    "CONSOLIDATED BALANCE SHEETS\n"
    "Total assets                         $41,193\n"
    "Total liabilities                    $19,081\n"
    "Shareholders equity                  $22,112\n\n"
    "CONSOLIDATED STATEMENTS OF CASH FLOWS\n"
    "Net cash from operations               $5,641\n"
    "Capital expenditures                  ($1,833)\n"
    "Free cash flow                         $3,808\n\n"
    "Notes to Consolidated Financial Statements\n"
    "Note 1: Basis of Presentation. The financial statements are prepared\n"
    "in accordance with US GAAP. Note 2: Revenue Recognition. Revenue is\n"
    "recognized when control transfers to the customer.\n"
) * 5  # repeat to stay well above _FS_MIN_CHARS (5000 chars); single body ~3132 chars


def _build_nvda_style_raw_text() -> str:
    """Build a synthetic full-filing text that mimics NVDA's incorporated-by-reference layout."""
    # Preamble / TOC area (first ~60000 chars)
    preamble = (
        "UNITED STATES SECURITIES AND EXCHANGE COMMISSION\n"
        "FORM 10-K\n"
        "SYNTHCORP INC\n\n"
        "Table of Contents\n"
        "  Item 1.   Business                                       5\n"
        "  Item 1A.  Risk Factors                                   8\n"
        "  Item 7.   Management Discussion and Analysis            40\n"
        "  Item 8.   Financial Statements and Supplementary Data   47\n"
        "  Item 9.   Changes in Disagreements with Accountants     47\n"
        "  Item 15.  Exhibit and Financial Statement Schedules     48\n\n"
        # Brief mention of audit report in TOC (should be skipped as it's < 50000 chars offset)
        "  Report of Independent Registered Public Accounting Firm 52\n\n"
    )
    # Pad preamble to be well past the 50000-char TOC skip threshold
    preamble = preamble + ("x" * (55_000 - len(preamble)))

    business_section = (
        "\nITEM 1. BUSINESS\n\nSynthCorp designs and sells semiconductors. " * 30 + "\n"
    )
    risk_section = (
        "\nITEM 1A. RISK FACTORS\n\nCompetition is intense. Supply chains are complex. " * 30 + "\n"
    )
    mda_section = (
        "\nITEM 7. MANAGEMENT DISCUSSION AND ANALYSIS\n\n"
        "Revenue for fiscal year 2023 was $16.7 billion. " * 30 + "\n"
    )
    # Item 8 stub: incorporated by reference
    item8_stub = (
        "\nITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA\n\n"
        "The information required by this Item is set forth in our "
        "Consolidated Financial Statements and Notes thereto included "
        "in this Annual Report on Form 10-K.\n"
    )
    item9 = "\nITEM 9. CHANGES IN AND DISAGREEMENTS WITH ACCOUNTANTS\n\nNone.\n"
    item15 = (
        "\nITEM 15. EXHIBIT AND FINANCIAL STATEMENT SCHEDULES\n\n"
        "See Index to Financial Statements on page F-1.\n"
    )
    # The real financial statements (F-pages), anchored by PCAOB report
    financial_statements = "\n" + _FS_BODY

    return (
        preamble
        + business_section
        + risk_section
        + mda_section
        + item8_stub
        + item9
        + item15
        + financial_statements
    )


_NVDA_STYLE_RAW = _build_nvda_style_raw_text()


def test_extract_financial_statements_finds_pcaob_anchor() -> None:
    """_extract_financial_statements_from_text must locate the F-pages block."""
    fs_text = _extract_financial_statements_from_text(_NVDA_STYLE_RAW)
    assert fs_text is not None, "Should have found financial statements"
    assert len(fs_text.strip()) >= 5_000, f"Extracted block too short: {len(fs_text.strip())} chars"


def test_extract_financial_statements_contains_financial_content() -> None:
    """Extracted block must contain balance-sheet and income-statement markers."""
    fs_text = _extract_financial_statements_from_text(_NVDA_STYLE_RAW)
    assert fs_text is not None
    lower = fs_text.lower()
    assert "consolidated" in lower
    assert "balance sheet" in lower or "statements of income" in lower


def test_extract_financial_statements_skips_toc_occurrence() -> None:
    """The TOC mention of the audit report (< 50000 chars) must be ignored."""
    # The TOC contains "Report of Independent Registered Public Accounting Firm"
    # at a low offset (inside the preamble, before the 50000-char threshold).
    # Verify the function still returns the body occurrence, not the TOC one.
    fs_text = _extract_financial_statements_from_text(_NVDA_STYLE_RAW)
    assert fs_text is not None
    # The TOC line just says "...52" — the body has the actual audit text
    assert "To the Board of Directors" in fs_text or "Statements of Income" in fs_text


def test_extract_financial_statements_returns_none_for_plain_text() -> None:
    """Returns None when no PCAOB anchor is present at all."""
    no_anchor_text = "x" * 100_000  # long but no financial anchor
    result = _extract_financial_statements_from_text(no_anchor_text)
    assert result is None


# ── extract_sections: incorporated-by-reference Item 8 path ──────────────────


def _make_mock_filing_nvda_style(
    edgartools_item8_text: str,
    raw_filing_text: str,
) -> MagicMock:
    """Build a mock edgar.Filing that mirrors the NVDA incorporated-by-reference pattern.

    filing.text() returns the full raw text (the correct edgartools API).
    filing.obj().sections has a short/stub Item 8.
    """
    # Short/stub item 8 section object
    item8_sec_obj = MagicMock()
    item8_sec_obj.text = edgartools_item8_text

    long_sec_obj = MagicMock()
    long_sec_obj.text = "x" * 1000

    sections_dict = {
        "part_i_item_1": long_sec_obj,
        "part_i_item_1a": long_sec_obj,
        "part_ii_item_7": long_sec_obj,
        "part_ii_item_8": item8_sec_obj,
    }
    tenk_sections = MagicMock()
    tenk_sections.items.return_value = sections_dict.items()

    tenk = MagicMock()
    tenk.sections = tenk_sections
    tenk.business = None
    tenk.risk_factors = None
    tenk.management_discussion = None

    filing = MagicMock()
    filing.obj.return_value = tenk
    # filing.text() is the correct API; primary_document returns a filename string
    filing.text.return_value = raw_filing_text
    filing.html.return_value = None
    filing.full_text_submission = None
    filing.primary_document = "nvda-20230129.htm"  # just a filename, not a doc object
    filing.document = None

    return filing


def test_extract_sections_incorporated_by_reference_uses_anchor() -> None:
    """When Item 8 is an incorporated-by-reference stub, extract_sections must
    use the anchor-based path (PCAOB report) to recover the real financials."""
    # The NVDA-style stub text
    stub = (
        "ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA\n\n"
        "The information required by this Item is set forth in our "
        "Consolidated Financial Statements and Notes thereto included "
        "in this Annual Report on Form 10-K."
    )
    assert len(stub) < MIN_SECTION_CHARS

    mock_filing = _make_mock_filing_nvda_style(
        edgartools_item8_text=stub,
        raw_filing_text=_NVDA_STYLE_RAW,
    )

    result = extract_sections(mock_filing)
    keys = {s.item for s in result}
    assert "8" in keys, f"Item 8 not found. Keys: {keys}"

    item8 = next(s for s in result if s.item == "8")
    assert len(item8.text.strip()) >= MIN_SECTION_CHARS, (
        f"Item 8 still too short after anchor fallback: {len(item8.text.strip())} chars"
    )
    lower = item8.text.lower()
    assert "consolidated" in lower or "balance sheet" in lower, (
        f"Item 8 doesn't contain financial content: {item8.text[:300]!r}"
    )
    # Must be much longer than the 207-char stub
    assert len(item8.text.strip()) > len(stub) + 1000, (
        f"Anchor path didn't significantly improve Item 8: {len(item8.text.strip())} chars"
    )


def test_extract_sections_filing_text_api_is_used() -> None:
    """_get_raw_filing_text must use filing.text() (not primary_document.text).

    primary_document returns a filename string ('nvda-20230129.htm'), so reading
    the raw text through it would fail silently.
    """
    stub = (
        "ITEM 8. Financial Statements\n\n"
        "The information required by this Item is set forth in our "
        "Consolidated Financial Statements and Notes thereto."
    )

    mock_filing = _make_mock_filing_nvda_style(
        edgartools_item8_text=stub,
        raw_filing_text=_NVDA_STYLE_RAW,
    )

    result = extract_sections(mock_filing)

    # Without filing.text() Item 8 would remain at the stub length.  Verify
    # filing.text() was called.
    mock_filing.text.assert_called()

    item8 = next((s for s in result if s.item == "8"), None)
    assert item8 is not None
    assert len(item8.text.strip()) >= MIN_SECTION_CHARS, (
        f"filing.text() not used; Item 8 = {len(item8.text.strip())} chars"
    )


# ── Relative TOC-skip (small / early-anchor filer) ───────────────


_EARLY_ANCHOR_BODY = (
    "To the Board of Directors of SmallCorp Inc.\n\n"
    "We have audited the accompanying consolidated balance sheets of SmallCorp.\n\n"
    "CONSOLIDATED BALANCE SHEETS\n"
    "As of December 31, 2022\n"
    "Total assets: $200 million\n"
    "Total liabilities: $80 million\n"
    "Shareholders equity: $120 million\n\n"
    "CONSOLIDATED STATEMENTS OF INCOME\n"
    "Revenue: $100 million\n"
    "Net income: $20 million\n\n"
    "CONSOLIDATED STATEMENTS OF CASH FLOWS\n"
    "Net cash from operations: $25 million\n"
    "Capital expenditures: -$5 million\n\n"
    "Notes to Consolidated Financial Statements\n"
    "Note 1: Basis of Presentation. Prepared in accordance with US GAAP.\n"
    "Note 2: Revenue Recognition. Revenue is recognized when earned.\n"
    "Note 3: Income Taxes. The effective tax rate was 21% for fiscal year.\n"
    "Note 4: Property and Equipment. Net property was $40 million.\n"
    "Note 5: Debt. Long-term debt was $50 million as of December 31, 2022.\n"
    "Note 6: Commitments. Future minimum lease payments are $5 million per year.\n"
    "Note 7: Subsequent Events. No material events occurred after year end.\n"
) * 8  # repeat to ensure body is well above _FS_MIN_CHARS (5000 chars)


def _build_early_anchor_doc(toc_offset: int = 500) -> str:
    """Build a filing where the PCAOB anchor appears before the old 50K threshold.

    The TOC reference appears at *toc_offset*, the real body immediately after
    (typically at toc_offset + ~80 chars).  Total document length is much less
    than 50 000 characters so both hits are early.
    """
    toc_line = "Report of Independent Registered Public Accounting Firm\n"
    preamble = "FORM 10-K\nSmallCorp Inc.\n\n" + "x" * (toc_offset - 28)
    return (
        preamble
        + toc_line
        + "x" * 20
        + "\nReport of Independent Registered Public Accounting Firm\n"
        + _EARLY_ANCHOR_BODY
        + "\nITEM 9. None.\n"
    )


def test_early_anchor_relative_toc_skip_recovers_small_filer() -> None:
    """Relative TOC-skip must recover F-pages when the anchor is before 50 000 chars.

    An absolute skip of the first 50 000 characters would discard every anchor
    of a short filing and return None, so only the FIRST occurrence is skipped,
    and only when a later one exists.
    """
    doc = _build_early_anchor_doc(toc_offset=500)

    import re

    hits = [
        m.start()
        for m in re.finditer(
            r"Report of Independent Registered Public Accounting Firm", doc, re.IGNORECASE
        )
    ]
    # Confirm both anchors are well below 50 000 characters
    assert all(h < 50_000 for h in hits), f"Test setup error: anchors not early enough: {hits}"
    assert len(hits) >= 2, f"Expected >=2 anchor hits; got {hits}"

    result = _extract_financial_statements_from_text(doc)
    assert result is not None, (
        "Small-filer recovery failed: relative TOC-skip should use second hit "
        "when the anchor is before 50 000 characters"
    )
    assert len(result.strip()) >= 5_000, f"Recovered block too short: {len(result.strip())} chars"
    assert "CONSOLIDATED BALANCE SHEETS" in result
    assert "CONSOLIDATED STATEMENTS OF INCOME" in result


def test_single_anchor_small_filer_is_used_directly() -> None:
    """When only one anchor occurrence exists (no TOC duplicate) it must be used.

    Covers the case of a short filing where the audit report appears only once.
    An absolute 50 K skip would discard this anchor; the relative logic must
    use the single hit directly.
    """
    body = _EARLY_ANCHOR_BODY
    # Only ONE occurrence of the PCAOB phrase — no TOC reference preceding it
    doc = (
        "x" * 1_000
        + "\nReport of Independent Registered Public Accounting Firm\n"
        + body
        + "\nITEM 9. None.\n"
    )

    import re

    hits = [
        m.start()
        for m in re.finditer(
            r"Report of Independent Registered Public Accounting Firm", doc, re.IGNORECASE
        )
    ]
    assert len(hits) == 1, f"Expected exactly 1 anchor hit; got {hits}"
    assert hits[0] < 50_000, f"Anchor not in early position: {hits[0]}"

    result = _extract_financial_statements_from_text(doc)
    assert result is not None, (
        "Single-anchor recovery failed: the sole anchor should be used directly "
        "instead of being discarded by an absolute TOC-skip threshold"
    )
    assert "CONSOLIDATED BALANCE SHEETS" in result


# ── Over-capture — exhibit / Item-15 tail exclusion ───────────────


_FS_NOTES_BODY = (
    "CONSOLIDATED BALANCE SHEETS\n"
    "Total assets: $1,000 million\n"
    "Total liabilities: $400 million\n"
    "Shareholders equity: $600 million\n\n"
    "CONSOLIDATED STATEMENTS OF INCOME\n"
    "Revenue: $500 million\n"
    "Cost of revenue: $200 million\n"
    "Gross profit: $300 million\n"
    "Operating income: $150 million\n"
    "Net income: $100 million\n\n"
    "CONSOLIDATED STATEMENTS OF CASH FLOWS\n"
    "Net cash from operating activities: $120 million\n"
    "Net cash used in investing activities: -$50 million\n"
    "Net cash from financing activities: -$30 million\n\n"
    "Notes to Consolidated Financial Statements\n"
    "Note 1: Accounting Policies. Basis of presentation in US GAAP.\n"
    "Note 2: Revenue Recognition. When performance obligation satisfied.\n"
    "Note 3: Income Taxes. Effective rate 21%. Deferred tax assets recognized.\n"
    "Note 4: Property and Equipment. Straight-line depreciation method used.\n"
    "Note 5: Debt. Senior notes outstanding at fixed interest rates.\n"
    "Note 6: Equity. Common stock and additional paid-in capital details.\n"
    "Note 7: Commitments. Operating lease obligations disclosed.\n"
    "Note 8: Subsequent Events. No material events after balance sheet date.\n"
) * 6  # ensure total body is well above _FS_MIN_CHARS (5000 chars)

_EXHIBIT_TAIL = (
    "\n\nEXHIBIT INDEX\n\n"
    "Exhibit 10.1 — Employment Agreement\n"
    "Exhibit 21 — Subsidiaries of the Registrant\n"
    "Exhibit 23 — Consent of Independent Registered Public Accounting Firm\n"
    "\n\nCopies of above exhibits not contained herein are available to any "
    "shareholder upon written request to:\n\n"
    "Investor Relations: NVIDIA Corporation, 2788 San Tomas Expressway, "
    "Santa Clara, CA 95051\n"
)


def _build_overcapture_doc() -> str:
    """Build a filing with real statements followed by an EXHIBIT INDEX tail.

    An end pattern of ITEM 9-19 alone stops only at ITEM 16, pulling the exhibit
    list and IR mailing address into Item 8.  The exhibit-aware end pattern must
    stop at the EXHIBIT INDEX heading.
    """
    preamble = "x" * 60_000  # push everything past 50K, beyond any TOC skip
    toc_ref = "Report of Independent Registered Public Accounting Firm pg 52\n"
    audit_anchor = "\nReport of Independent Registered Public Accounting Firm\n\n"
    exhibit_tail = _EXHIBIT_TAIL
    after_exhibit = (
        "\nITEM 16. FORM 10-K SUMMARY\n\nNot Applicable.\n\nSIGNATURES\n\n"
        "Pursuant to the requirements of Section 13 or 15(d) of the Securities "
        "Exchange Act of 1934 ...\n"
    )
    return (
        preamble
        + toc_ref
        + "x" * 1_000
        + audit_anchor
        + _FS_NOTES_BODY  # _FS_NOTES_BODY already repeats its content internally (* 4)
        + exhibit_tail
        + after_exhibit
    )


def test_exhibit_index_tail_excluded_from_item8() -> None:
    """EXHIBIT INDEX and everything after it must be excluded from the FS block.

    The block must end at the exhibit index, not at ITEM 16, so the exhibit
    list and IR contact boilerplate are not captured.
    """
    doc = _build_overcapture_doc()

    result = _extract_financial_statements_from_text(doc)
    assert result is not None, "Expected FS block to be found"
    assert len(result.strip()) >= 5_000
    assert "CONSOLIDATED BALANCE SHEETS" in result
    assert "EXHIBIT INDEX" not in result.upper(), (
        "EXHIBIT INDEX must be excluded from the financial-statements block"
    )
    assert "Investor Relations" not in result, (
        "IR mailing address must be excluded from the financial-statements block"
    )


def test_ir_mailing_address_excluded_from_item8() -> None:
    """IR mailing address (in the exhibit tail) must be absent from Item 8."""
    doc = _build_overcapture_doc()
    result = _extract_financial_statements_from_text(doc)
    assert result is not None
    # Specifically check neither the address fragment nor the phone/name appear
    assert "Santa Clara, CA" not in result, (
        "IR postal address must not be present in Item 8 FS block"
    )
    assert "Investor Relations" not in result
