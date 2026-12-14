"""Unit tests for HTML table -> Markdown conversion."""

from __future__ import annotations

from sec_rag.parse.tables import convert_tables_in_html, html_table_to_markdown

_SIMPLE_TABLE = """
<table>
  <tr><th>Company</th><th>Revenue</th></tr>
  <tr><td>Apple</td><td>$394B</td></tr>
  <tr><td>Microsoft</td><td>$212B</td></tr>
</table>
"""


def test_html_table_to_markdown_returns_string() -> None:
    result = html_table_to_markdown(_SIMPLE_TABLE)
    assert isinstance(result, str)
    assert len(result) > 0


def test_html_table_to_markdown_contains_pipe() -> None:
    result = html_table_to_markdown(_SIMPLE_TABLE)
    assert "|" in result, "Markdown table must contain pipe characters"


def test_html_table_to_markdown_contains_header_row() -> None:
    result = html_table_to_markdown(_SIMPLE_TABLE)
    assert "Company" in result
    assert "Revenue" in result


def test_html_table_to_markdown_contains_data() -> None:
    result = html_table_to_markdown(_SIMPLE_TABLE)
    assert "Apple" in result
    assert "$394B" in result


def test_html_table_to_markdown_has_separator() -> None:
    result = html_table_to_markdown(_SIMPLE_TABLE)
    assert "---" in result, "Markdown table must contain --- separator row"


def test_convert_tables_in_html_passes_through_non_table() -> None:
    html = "<p>Hello world</p>"
    result = convert_tables_in_html(html)
    assert "Hello world" in result


def test_convert_tables_in_html_replaces_table() -> None:
    html = f"<p>Before</p>{_SIMPLE_TABLE}<p>After</p>"
    result = convert_tables_in_html(html)
    assert "Before" in result
    assert "After" in result
    assert "|" in result
    assert "Apple" in result


def test_html_table_to_markdown_empty_table() -> None:
    result = html_table_to_markdown("<table></table>")
    # Should not raise; may return empty string or fallback
    assert isinstance(result, str)


def test_html_table_to_markdown_no_table_tag() -> None:
    result = html_table_to_markdown("<div>not a table</div>")
    # Fallback: returns plain text
    assert "not a table" in result
