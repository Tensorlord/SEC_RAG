"""Regenerate the reviewed sanitized parser/chunker golden sample."""

from __future__ import annotations

import json
from pathlib import Path

from sec_rag.bulk.parsing import ParsingConfig
from sec_rag.pipeline.chunker import CharacterChunker
from sec_rag.pipeline.parser import HtmlFilingParser

_FIXTURES = Path(__file__).parents[2] / "tests" / "fixtures" / "pipeline"
_PARSING_CONFIG = Path(__file__).parents[2] / "config" / "bulk" / "parsing.json"
_METADATA = {
    "accession": "0000000001-26-000001",
    "form_type": "10-K",
    "source_url": "https://example.invalid/sample.htm",
}


def main() -> None:
    source = (_FIXTURES / "unclosed_head.html").read_bytes()
    config = ParsingConfig.from_path(_PARSING_CONFIG)
    filing = HtmlFilingParser(config).parse(source, _METADATA)
    chunks = CharacterChunker(
        max_characters=200, overlap_characters=0, boundary="fixed", boundary_window_characters=1
    ).chunk(filing)
    golden = {
        "version": 1,
        "accession": filing.accession,
        "source_text": filing.source,
        "chunks": [
            {"start": chunk.start, "end": chunk.end, "label": chunk.label, "text": chunk.text}
            for chunk in chunks
        ],
    }
    (_FIXTURES / "unclosed_head.golden.json").write_text(
        json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
