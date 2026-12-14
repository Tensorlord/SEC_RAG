"""Template-driven Markdown rendering of a replicate-aware capacity report (v2).

Same JSON template language as ``capacity_report_render`` (``heading`` / ``paragraph`` / ``table`` /
``foreach_model``; every number resolved from the report JSON through a dotted path, a null renders
as the template's ``null_text``, an unknown path is an error) plus two replicate blocks:

* ``foreach_replicate``: renders ``blocks`` once per replicate of the current model with the section
  bound to ``replicate`` (``replicate_role`` and ``replicate_label`` are also bound); a replicate
  whose status is not ``ok`` renders ``unavailable_blocks`` instead (it has no other fields).
* ``replicate_table``: side-by-side table, one column per replicate of the current model and one row
  per configured ``rows`` entry (``label``, ``path`` relative to the replicate section, ``format``);
  an unavailable replicate shows its status in the ``status`` row and the null text elsewhere.
"""

from __future__ import annotations

from sec_rag.bulk.capacity_report import CapacityReportError
from sec_rag.bulk.capacity_report_render import _format, _lookup, _table, _text


def _replicate_table(block: dict, context: dict, null_text: str) -> list[str]:
    replicates = context["model"]["replicates"]
    roles = list(replicates)
    lines = [
        "| " + " | ".join([block["key_header"], *roles]) + " |",
        "| " + " | ".join(["---"] * (len(roles) + 1)) + " |",
        "| status | " + " | ".join(str(replicates[role]["status"]) for role in roles) + " |",
    ]
    for row in block["rows"]:
        cells = []
        for role in roles:
            section = replicates[role]
            if section["status"] != "ok":
                cells.append(null_text)
            else:
                cells.append(_format(_lookup(section, row["path"]), row.get("format"), null_text))
        lines.append("| " + " | ".join([row["label"], *cells]) + " |")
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
        elif kind == "replicate_table":
            out.append("\n".join(_replicate_table(block, context, null_text)))
        elif kind == "foreach_model":
            for name, model in (models or {}).items():
                inner = {**context, "model": model, "model_name": name}
                out.extend(_blocks(block["blocks"], inner, null_text, None))
        elif kind == "foreach_replicate":
            for role, section in context["model"]["replicates"].items():
                inner = {
                    **context,
                    "replicate": section,
                    "replicate_role": role,
                    "replicate_label": section["label"],
                }
                chosen = (
                    block["blocks"] if section["status"] == "ok" else block["unavailable_blocks"]
                )
                out.extend(_blocks(chosen, inner, null_text, None))
        else:
            raise CapacityReportError("template_invalid", f"unknown template block type: {kind}")
    return out


def render_markdown(template: dict, report: dict) -> str:
    if template.get("schema_version") != 2:
        raise CapacityReportError("template_invalid", "unsupported template schema")
    parts = _blocks(template["blocks"], report, template["null_text"], report["models"])
    return "\n\n".join(parts) + "\n"
