"""SEC 10-K section parser.

Extracts Items 1, 1A, 7, and 8 from a 10-K filing with section lineage.
Converts HTML tables inline to Markdown.

The approach:
1. Attempt edgartools' native section extraction first (uses the XBRL/HTML
   structure when available).
2. Fall back to regex-based chunking of the raw filing text when native
   extraction yields no content **or** when a returned section is below
   ``MIN_SECTION_CHARS`` characters (heading-only truncation guard).

Special case — "incorporated by reference" Item 8 (e.g. NVDA 10-K 2023):
   Some 10-K filings have Item 8 pointing to a separate financial-statements
   section rather than embedding the content between the ITEM 8 and ITEM 9
   headings.  In this case, plain regex finds only the stub.  The fallback
   locates the real financial-statements body by searching for content anchors
   (the PCAOB audit-report heading, consolidated balance sheet, etc.) that
   appear in the F-pages section of the full filing text.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import edgar  # edgartools

from sec_rag.parse.tables import convert_tables_in_html

logger = logging.getLogger(__name__)

# Minimum character count for a section to be considered valid.
# Sections shorter than this are assumed to be heading-only truncations and
# will trigger a per-item regex fallback.  207 chars is the known NVDA Item 8
# truncation length, so we use 500 as a conservative threshold.
MIN_SECTION_CHARS: int = 500

# Items we extract
TARGET_ITEMS: dict[str, str] = {
    "1": "Business",
    "1a": "Risk Factors",
    "7": "Management Discussion and Analysis",
    "8": "Financial Statements and Supplementary Data",
}

# Normalise item keys: accept "1A" -> "1a", etc.
_ITEM_ALIASES: dict[str, str] = {k.lower(): k.lower() for k in TARGET_ITEMS} | {
    k.upper(): k.lower() for k in TARGET_ITEMS
}


@dataclass
class Section:
    """A parsed 10-K section.

    Attributes:
        item: Normalised item key, e.g. ``"1"``, ``"1a"``, ``"7"``, ``"8"``.
        title: Human-readable section title from the filing.
        text: Clean plain text / Markdown content of the section.
        lineage: Dot-separated path of parent sections, e.g. ``"10-K.1.1a"``.
    """

    item: str
    title: str
    text: str
    lineage: str = field(default="")


# ── regex patterns for fallback extraction ────────────────────────────────────

# Matches lines like:
#   "ITEM 1.  BUSINESS"
#   "Item 1A. Risk Factors"
#   "ITEM 7 - Management's Discussion"
_ITEM_HEADER_RE = re.compile(
    r"(?im)^[\s]*ITEM\s+(1A?|7|8)\b[.\-\s]*([^\n]{0,120})",
)


def _clean_text(raw: str) -> str:
    """Strip excessive whitespace and non-printable characters."""
    # Collapse runs of blank lines to at most two
    text = re.sub(r"\n{3,}", "\n\n", raw)
    # Collapse runs of spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _html_to_text(html: str) -> str:
    """Convert HTML to plain text, rendering tables as Markdown."""
    # First convert tables
    text_with_md_tables = convert_tables_in_html(html)
    # Strip remaining tags
    text = re.sub(r"<[^>]+>", " ", text_with_md_tables)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&#\d+;", " ", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    return _clean_text(text)


# ── edgartools native extraction ──────────────────────────────────────────────


def _section_obj_to_text(section_obj: object) -> str | None:
    """Extract plain text from an edgartools Section object."""
    for attr in ("text", "markdown", "content"):
        try:
            val = getattr(section_obj, attr, None)
            if val is None:
                continue
            t = val() if callable(val) else str(val)
            if t and len(t.strip()) > 100:
                return t
        except Exception:  # noqa: BLE001
            pass
    # Fallback: str()
    try:
        t = str(section_obj)
        if t and len(t.strip()) > 100:
            return t
    except Exception:  # noqa: BLE001
        pass
    return None


def _extract_via_edgartools(filing: edgar.Filing) -> dict[str, Section]:
    """Try native edgartools section extraction.

    Uses the TenK.sections dict (edgartools >= 3.0 style with
    ``part_i_item_1``, ``part_i_item_1a``, ``part_ii_item_7``,
    ``part_ii_item_8`` keys) and falls back to named attributes
    (``business``, ``risk_factors``, ``management_discussion``).

    Returns a mapping of normalised item key -> Section.
    Falls back to empty dict on any error.
    """
    sections: dict[str, Section] = {}
    try:
        # edgartools >= 3.0: Filing.obj() returns a TenK object with sections
        tenk = filing.obj()
        if tenk is None:
            return sections

        # ── Attempt 1: TenK.sections dict (preferred) ──────────────────────
        try:
            secs_obj = tenk.sections
            if secs_obj is not None:
                all_secs: dict[str, object] = dict(secs_obj.items())
                # Map section dict keys to our item keys
                section_key_map: dict[str, str] = {
                    "part_i_item_1": "1",
                    "part_i_item_1a": "1a",
                    "part_ii_item_7": "7",
                    "part_ii_item_8": "8",
                }
                for sec_key, item_key in section_key_map.items():
                    sec = all_secs.get(sec_key)
                    if sec is None:
                        continue
                    raw_text = _section_obj_to_text(sec)
                    if raw_text:
                        clean = _html_to_text(raw_text)
                        if len(clean.strip()) > 50:
                            sections[item_key] = Section(
                                item=item_key,
                                title=TARGET_ITEMS[item_key],
                                text=clean,
                                lineage=f"10-K.{item_key}",
                            )
                            logger.debug(
                                "edgartools sections[%s] extracted item %s: %d chars",
                                sec_key,
                                item_key,
                                len(clean),
                            )
        except Exception as exc:  # noqa: BLE001
            logger.debug("TenK.sections path failed: %s", exc)

        # ── Attempt 2: named attributes (fallback for older edgartools) ─────
        attr_map: dict[str, str] = {
            "business": "1",
            "risk_factors": "1a",
            "management_discussion": "7",
        }
        for attr, item_key in attr_map.items():
            if item_key in sections:
                continue  # already extracted
            section_obj = getattr(tenk, attr, None)
            if section_obj is None:
                continue
            raw_text = _section_obj_to_text(section_obj)
            if raw_text:
                clean = _html_to_text(raw_text)
                if len(clean.strip()) > 50:
                    sections[item_key] = Section(
                        item=item_key,
                        title=TARGET_ITEMS[item_key],
                        text=clean,
                        lineage=f"10-K.{item_key}",
                    )
                    logger.debug(
                        "edgartools attr %s extracted item %s: %d chars",
                        attr,
                        item_key,
                        len(clean),
                    )
    except Exception as exc:  # noqa: BLE001
        logger.warning("edgartools native extraction failed: %s", exc)
    return sections


# ── regex fallback ────────────────────────────────────────────────────────────


def _extract_via_regex(full_text: str) -> dict[str, Section]:
    """Fall back to regex-based item extraction from the full filing text."""
    sections: dict[str, Section] = {}
    item_normalise = {"1": "1", "1a": "1a", "7": "7", "8": "8"}

    matches: list[tuple[int, str, str]] = []
    for m in _ITEM_HEADER_RE.finditer(full_text):
        raw_item = m.group(1).strip().lower()
        item_key = item_normalise.get(raw_item)
        if item_key:
            matches.append((m.start(), item_key, m.group(2).strip()))

    # De-duplicate: keep first occurrence of each item
    seen: set[str] = set()
    deduped: list[tuple[int, str, str]] = []
    for pos, key, title in matches:
        if key not in seen:
            deduped.append((pos, key, title))
            seen.add(key)

    # Extract text between consecutive items
    for i, (start, item_key, title) in enumerate(deduped):
        end = deduped[i + 1][0] if i + 1 < len(deduped) else len(full_text)
        chunk = full_text[start:end]
        clean = _html_to_text(chunk) if "<" in chunk else _clean_text(chunk)
        if len(clean.strip()) > 50:
            sections[item_key] = Section(
                item=item_key,
                title=title or TARGET_ITEMS.get(item_key, ""),
                text=clean,
                lineage=f"10-K.{item_key}",
            )
            logger.debug("regex extracted item %s: %d chars", item_key, len(clean))
    return sections


# ── public API ────────────────────────────────────────────────────────────────


def _needs_fallback(section: Section) -> bool:
    """Return True if *section* is too short to be a real section.

    A section below ``MIN_SECTION_CHARS`` characters is treated as a
    heading-only truncation and will be replaced by regex extraction.
    """
    return len(section.text.strip()) < MIN_SECTION_CHARS


def _get_raw_filing_text(filing: edgar.Filing) -> str | None:
    """Attempt to retrieve the full plain-text rendering of *filing*.

    Uses ``filing.text()`` (edgartools' plain-text renderer) as the primary
    source; it returns the entire 10-K as a single string (typically 200 KB –
    2 MB).  ``filing.html()`` and ``full_text_submission`` follow as fallbacks.
    ``filing.primary_document`` is not used: in current edgartools versions it
    is a *filename string*, not a document object.

    Returns ``None`` if all attempts fail.
    """
    # Attempt 1: filing.text() — the preferred edgartools plain-text renderer.
    try:
        raw = filing.text()
        if raw and len(raw.strip()) > 1000:
            logger.debug("_get_raw_filing_text: filing.text() -> %d chars", len(raw))
            return raw
    except Exception as exc:  # noqa: BLE001
        logger.debug("filing.text() failed: %s", exc)

    # Attempt 2: filing.html() — full HTML; larger but still usable.
    try:
        raw_html = filing.html()
        if raw_html and len(raw_html.strip()) > 1000:
            logger.debug("_get_raw_filing_text: filing.html() -> %d chars", len(raw_html))
            return raw_html
    except Exception as exc:  # noqa: BLE001
        logger.debug("filing.html() failed: %s", exc)

    # Attempt 3: full_text_submission (SGML wrapper, last resort)
    try:
        raw_fts = filing.full_text_submission
        if raw_fts and len(str(raw_fts).strip()) > 1000:
            logger.debug(
                "_get_raw_filing_text: full_text_submission -> %d chars",
                len(str(raw_fts)),
            )
            return str(raw_fts)
    except Exception as exc:  # noqa: BLE001
        logger.debug("full_text_submission failed: %s", exc)

    return None


# ── financial-statements anchor extraction ────────────────────────────────────

# Pattern that identifies the start of the financial-statements F-pages in
# 10-K filings where Item 8 is "incorporated by reference".  The PCAOB audit
# report appears at the top of every financial-statements section and is far
# more reliable than "Consolidated Balance Sheet" (which also appears in
# the MD&A section).
_FS_START_ANCHORS: list[str] = [
    r"Report of Independent Registered Public Accounting Firm",
]

# Patterns that mark the end of the financial-statements block.  We look for
# the EARLIEST match after the start anchor.
#
# Priority 1 — Exhibit / Item-15 boundaries: these appear BEFORE the major
# Item headings (9–19) in filings like NVDA where the F-pages are physically
# inserted between Items 9–15 and the exhibit schedules.  Stopping here
# prevents over-capture of exhibit boilerplate and the IR mailing address.
_FS_EXHIBIT_END_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:"
    r"EXHIBIT\s+INDEX"  # "EXHIBIT INDEX" standalone heading
    r"|EXHIBITS?\s+AND\s+FINANCIAL"  # "EXHIBITS AND FINANCIAL STATEMENT SCHEDULES"
    r"|INDEX\s+TO\s+EXHIBITS?"  # "INDEX TO EXHIBITS"
    r"|REGULATION\s+S-K\s+EXHIBIT"  # Reg S-K exhibit label
    r")"
)

# Priority 2 — Major Item heading (9 or above).  Only used when no exhibit
# boundary is found first.
_FS_ITEM_END_PATTERN = re.compile(r"(?im)^[ \t]*ITEM\s+(?:9[ABC]?|1[0-9])\b")

# Minimum chars to be considered real financial-statement content (not TOC stub)
_FS_MIN_CHARS: int = 5_000

# Maximum block size for the F-pages section.  When no end marker is found
# (very short filings, unusual layouts) we cap at this length from the start
# anchor so we never swallow the entire tail of the document.
_FS_MAX_BLOCK_CHARS: int = 300_000

# Phrases that identify an "incorporated by reference" stub.
_INC_BY_REF_PHRASES: tuple[str, ...] = (
    "incorporated by reference",
    "set forth in our consolidated financial statements",
    "see financial statements",
    "refer to the financial statements",
)


def _is_incorporated_by_reference(text: str) -> bool:
    """Return True if *text* looks like an 'incorporated by reference' stub."""
    lower = text.lower()
    return any(phrase in lower for phrase in _INC_BY_REF_PHRASES)


def _extract_financial_statements_from_text(full_text: str) -> str | None:
    """Locate the F-pages (financial statements) block in the filing text.

    Uses the PCAOB audit-report heading as an anchor, which appears at the
    top of the financial-statements section in every audit-reviewed 10-K.
    Returns the extracted block, or ``None`` if the anchor is not found or
    the recovered text is too short.

    This is specifically designed for filings where Item 8 is a short
    "incorporated by reference" pointer and the actual financial statements
    are presented in a separate section (often after ITEM 15 in the TOC).

    TOC-skip strategy
    -----------------
    Rather than an absolute character offset (which would miss smaller filings
    whose F-pages start early in the document), we collect *all*
    anchor occurrences and skip the first one only when a later occurrence
    exists.  This makes the skip relative to the filing's own structure:
    a TOC reference is almost never the last occurrence in the document, so
    the real audit-report body is always found as a later hit.  For filings
    with only a single anchor occurrence (small filers whose entire document
    is short), that single occurrence is used directly.

    End-boundary strategy
    ---------------------
    We look for the earliest of two stopping conditions after the start anchor:

    1. An exhibit-index / Item-15-schedule heading (``EXHIBIT INDEX``,
       ``EXHIBITS AND FINANCIAL STATEMENT SCHEDULES``, etc.).  This prevents
       over-capture of exhibit boilerplate and IR contact information that
       appears after the financial-statement notes in some filings.
    2. A major Item heading (Item 9 or higher).  Used as the fallback when no
       exhibit boundary is found first.

    If neither end marker is found, the block is capped at
    ``_FS_MAX_BLOCK_CHARS`` chars from the start anchor so we never swallow
    the entire document tail.
    """
    # ── Collect all anchor hits and apply relative TOC-skip ──────────────────
    all_hits: list[int] = []
    for anchor_pattern in _FS_START_ANCHORS:
        for m in re.finditer(anchor_pattern, full_text, re.IGNORECASE):
            all_hits.append(m.start())
    all_hits.sort()

    if not all_hits:
        logger.debug("_extract_financial_statements_from_text: no start anchor found")
        return None

    # If there is more than one hit, skip the first (likely a TOC reference).
    # If only one hit exists, use it directly (small/early-F-page filing).
    fs_start = all_hits[1] if len(all_hits) > 1 else all_hits[0]
    logger.debug(
        "_extract_financial_statements_from_text: %d anchor hit(s); using offset %d",
        len(all_hits),
        fs_start,
    )

    # ── Find the earliest end boundary ───────────────────────────────────────
    exhibit_match = _FS_EXHIBIT_END_PATTERN.search(full_text, pos=fs_start)
    item_match = _FS_ITEM_END_PATTERN.search(full_text, pos=fs_start)

    candidates: list[int] = []
    if exhibit_match:
        candidates.append(exhibit_match.start())
    if item_match:
        candidates.append(item_match.start())

    if candidates:
        fs_end = min(candidates)
    else:
        # No end marker at all — cap at a safe maximum to avoid swallowing the
        # entire document tail (exhibits, signatures, etc.).
        fs_end = min(fs_start + _FS_MAX_BLOCK_CHARS, len(full_text))
        logger.debug(
            "_extract_financial_statements_from_text: no end marker; "
            "capping at offset %d (max block %d chars)",
            fs_end,
            _FS_MAX_BLOCK_CHARS,
        )

    fs_text = full_text[fs_start:fs_end]
    if len(fs_text.strip()) < _FS_MIN_CHARS:
        logger.debug(
            "_extract_financial_statements_from_text: extracted block too short (%d chars)",
            len(fs_text.strip()),
        )
        return None

    logger.info(
        "_extract_financial_statements_from_text: extracted %d chars (from offset %d to %d)",
        len(fs_text),
        fs_start,
        fs_end,
    )
    return fs_text


def extract_sections(filing: edgar.Filing) -> list[Section]:
    """Extract Items 1, 1A, 7, 8 from a 10-K *filing*.

    Tries edgartools native extraction first; falls back to regex on the
    filing's full-text document for items that are:

    * **missing** — edgartools returned nothing for that item, or
    * **too short** — the returned section is below ``MIN_SECTION_CHARS``
      characters, indicating a heading-only truncation.

    Args:
        filing: An :class:`edgar.Filing` instance (must be a 10-K).

    Returns:
        List of :class:`Section` objects for each found item.
        Order matches TARGET_ITEMS key order.
    """
    sections = _extract_via_edgartools(filing)

    # Identify items that need regex fallback: missing OR below min-length.
    needs_regex: list[str] = []
    for k in TARGET_ITEMS:
        if k not in sections:
            needs_regex.append(k)
        elif _needs_fallback(sections[k]):
            logger.warning(
                "Item %s from edgartools is too short (%d chars < %d); "
                "triggering per-item regex fallback",
                k,
                len(sections[k].text.strip()),
                MIN_SECTION_CHARS,
            )
            needs_regex.append(k)

    if needs_regex:
        logger.info(
            "Triggering regex fallback for items %s (missing or too short)",
            needs_regex,
        )
        raw = _get_raw_filing_text(filing)
        if raw is not None:
            # ── Special handling for Item 8 ───────────────────────────────
            # Some 10-K filings (e.g. NVDA) have Item 8 as a short
            # "incorporated by reference" stub.  The financial statements are
            # NOT between the ITEM 8 and ITEM 9 headings but in a separate
            # F-pages section (often after ITEM 15 in the document).
            # Plain regex heading-to-heading extraction would return the stub
            # or nothing useful.  Instead, use content-anchor extraction.
            if "8" in needs_regex:
                item8_original_text = sections["8"].text if "8" in sections else ""
                if _is_incorporated_by_reference(item8_original_text) or "8" not in sections:
                    logger.info(
                        "Item 8 appears to be 'incorporated by reference'; "
                        "attempting anchor-based financial-statements extraction"
                    )
                    fs_raw = _extract_financial_statements_from_text(raw)
                    if fs_raw is not None:
                        clean_fs = _html_to_text(fs_raw) if "<" in fs_raw else _clean_text(fs_raw)
                        old_len = len(item8_original_text.strip())
                        new_len = len(clean_fs.strip())
                        logger.info(
                            "anchor-based extraction improved Item 8: %d -> %d chars",
                            old_len,
                            new_len,
                        )
                        sections["8"] = Section(
                            item="8",
                            title=TARGET_ITEMS["8"],
                            text=clean_fs,
                            lineage="10-K.8",
                        )
                        needs_regex = [k for k in needs_regex if k != "8"]
                    else:
                        logger.warning(
                            "Anchor-based financial-statements extraction failed; "
                            "will try plain regex for Item 8"
                        )

            # ── Regular regex fallback for remaining items ─────────────────
            if needs_regex:
                fallback = _extract_via_regex(raw)
                for k in needs_regex:
                    if k in fallback:
                        fb_section = fallback[k]
                        old_len = len(sections[k].text.strip()) if k in sections else 0
                        new_len = len(fb_section.text.strip())
                        if new_len > old_len:
                            logger.info(
                                "regex fallback improved item %s: %d -> %d chars",
                                k,
                                old_len,
                                new_len,
                            )
                            sections[k] = fb_section
                        else:
                            logger.debug(
                                "regex fallback for item %s not better (%d vs %d chars); "
                                "keeping original",
                                k,
                                new_len,
                                old_len,
                            )
        else:
            logger.warning("Could not retrieve raw filing text for regex fallback")

    # Return in canonical order
    result = []
    for key in TARGET_ITEMS:
        if key in sections:
            result.append(sections[key])
        else:
            logger.warning("Item %s not found in filing", key)
    return result
