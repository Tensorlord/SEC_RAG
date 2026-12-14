"""Template-driven Markdown rendering of a capacity report.

The template is JSON (``foreach_model`` / ``heading`` / ``paragraph`` / ``table``
blocks); every number in the output is resolved from the report JSON through a
dotted path with an optional ``:format`` spec, so the rendering contains no
hard-coded figures. A null value renders as the template's ``null_text``; an
unknown path is an error rather than a silent blank.
"""

from __future__ import annotations

import re

from sec_rag.bulk.capacity_report import CapacityReportError

PLACEHOLDER = re.compile(r"\{(?P<path>[A-Za-z_][\w.\[\]/\-]*)(?::(?P<spec>[^{}]*))?\}")
INDEXED = re.compile(r"^(?P<key>.+?)\[(?P<index>\d+)\]$")
LEFT, RIGHT = "\x00L", "\x00R"


def _lookup(document: object, path: str) -> object:
    """Resolve a dotted path; an empty path is the value itself, a null parent yields null."""
    if path == "":
        return document
    for token in path.split("."):
        if document is None:
            return None
        match = INDEXED.match(token)
        key, index = (match.group("key"), int(match.group("index"))) if match else (token, None)
        try:
            document = document[key]
            if index is not None:
                document = document[index]
        except (KeyError, IndexError, TypeError) as error:
            raise CapacityReportError(
                "template_path_missing", f"template path not found: {path}"
            ) from error
    return document


def _format(value: object, spec: str | None, null_text: str) -> str:
    if value is None:
        return null_text
    if spec:
        try:
            return format(value, spec)
        except (TypeError, ValueError) as error:
            raise CapacityReportError(
                "template_format_error", f"cannot format {value!r} with {spec!r}"
            ) from error
    return str(value)


def _text(template: str, context: dict, null_text: str) -> str:
    protected = template.replace("{{", LEFT).replace("}}", RIGHT)
    rendered = PLACEHOLDER.sub(
        lambda m: _format(_lookup(context, m.group("path")), m.group("spec"), null_text), protected
    )
    return rendered.replace(LEFT, "{").replace(RIGHT, "}")


def _rows(block: dict, context: dict) -> list[tuple[str, object]]:
    source = _lookup(context, block["source"])
    if isinstance(source, dict):
        keys = block.get("keys") or list(source)
        return [(key, _lookup(source, key)) for key in keys]
    if isinstance(source, list):
        return [(str(index), item) for index, item in enumerate(source)]
    raise CapacityReportError(
        "template_path_missing", f"table source is not a collection: {block['source']}"
    )


def _table(block: dict, context: dict, null_text: str) -> list[str]:
    columns = block["columns"]
    lines = [
        "| " + " | ".join([block["key_header"], *[c["header"] for c in columns]]) + " |",
        "| " + " | ".join(["---"] * (len(columns) + 1)) + " |",
    ]
    for key, row in _rows(block, context):
        cells = [
            key,
            *[_format(_lookup(row, c["path"]), c.get("format"), null_text) for c in columns],
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _blocks(blocks: list[dict], context: dict, null_text: str, models: dict | None) -> list[str]:
    out: list[str] = []
    for block in blocks:
        kind = block["type"]
        if kind == "heading":
            out.append("#" * int(block["level"]) + " " + _text(block["text"], context, null_text))
        elif kind == "paragraph":
            out.append(_text(block["text"], context, null_text))
        elif kind == "table":
            out.append("\n".join(_table(block, context, null_text)))
        elif kind == "foreach_model":
            for name, model in (models or {}).items():
                inner = {**context, "model": model, "model_name": name}
                out.extend(_blocks(block["blocks"], inner, null_text, None))
        else:
            raise CapacityReportError("template_invalid", f"unknown template block type: {kind}")
    return out


def render_markdown(template: dict, report: dict) -> str:
    if template.get("schema_version") != 1:
        raise CapacityReportError("template_invalid", "unsupported template schema")
    parts = _blocks(template["blocks"], report, template["null_text"], report["models"])
    return "\n\n".join(parts) + "\n"
