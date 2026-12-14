"""HTML table -> Markdown converter for SEC filing sections.

Uses *selectolax* for fast HTML parsing.  Falls back to a plain-text
extraction when selectolax is not available or a table is malformed.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


def _cell_text(node: object) -> str:
    """Extract and normalise whitespace from an HTML cell node."""
    try:
        text = node.text(separator=" ", strip=True)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        text = ""
    return re.sub(r"\s+", " ", text).strip()


def html_table_to_markdown(html_snippet: str) -> str:
    """Convert an HTML ``<table>`` snippet to a Markdown table string.

    If the HTML cannot be parsed or produces no rows, the raw text
    content of the snippet is returned instead.

    Args:
        html_snippet: A raw HTML string containing one ``<table>`` element.

    Returns:
        A Markdown table string, or the plain-text fallback.
    """
    try:
        from selectolax.parser import HTMLParser  # type: ignore[import-not-found]
    except ImportError:
        # selectolax not installed — return plain text
        return _strip_html_tags(html_snippet)

    try:
        tree = HTMLParser(html_snippet)
        table = tree.css_first("table")
        if table is None:
            return _strip_html_tags(html_snippet)

        rows: list[list[str]] = []
        for tr in table.css("tr"):
            cells = [_cell_text(td) for td in tr.css("td, th")]
            if any(cells):
                rows.append(cells)

        if not rows:
            return _strip_html_tags(html_snippet)

        # Normalise row widths
        max_cols = max(len(r) for r in rows)
        rows = [r + [""] * (max_cols - len(r)) for r in rows]

        # Build markdown
        lines: list[str] = []
        header = rows[0]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * max_cols) + " |")
        for row in rows[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)
    except Exception:  # noqa: BLE001
        return _strip_html_tags(html_snippet)


def _strip_html_tags(html: str) -> str:
    """Naively strip HTML tags and normalise whitespace."""
    text = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip()


def convert_tables_in_html(html: str) -> str:
    """Find all ``<table>`` elements in *html* and replace them with Markdown.

    Non-table content is passed through unchanged.

    Args:
        html: Raw HTML text (may contain many tables).

    Returns:
        Text with tables replaced by their Markdown equivalents.
    """
    # Use a simple regex to find table blocks then replace each.
    pattern = re.compile(r"(<table[^>]*>.*?</table>)", re.IGNORECASE | re.DOTALL)
    parts: list[str] = []
    last = 0
    for m in pattern.finditer(html):
        parts.append(html[last : m.start()])
        parts.append("\n\n" + html_table_to_markdown(m.group(1)) + "\n\n")
        last = m.end()
    parts.append(html[last:])
    return "".join(parts)
