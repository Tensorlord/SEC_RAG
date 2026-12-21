"""Pipeline parser port and adapter over the read-only bulk HTML parser."""

from __future__ import annotations

import codecs
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from sec_rag.bulk.parsing import ParsingConfig, parse_primary


@dataclass(frozen=True)
class FilingSection:
    label: str
    start: int
    end: int


@dataclass(frozen=True)
class ParsedFiling:
    accession: str
    source: str
    sections: tuple[FilingSection, ...]
    metadata: Mapping[str, Any]


class ParserPort(Protocol):
    def parse(self, raw: bytes, metadata: Mapping[str, Any]) -> ParsedFiling: ...


class HtmlFilingParser:
    """Parse HTML and SGML-wrapped filings into the pipeline's narrow parser contract."""

    _CONTENT_TAG = re.compile(r"<(?:h[1-6]|p|div|table|section|article|main|ul|ol)\b", re.I)
    _DOCUMENT_TAG = re.compile(br"<\s*DOCUMENT\b[^>]*>", re.I)
    _DOCUMENT_CLOSE = re.compile(br"</\s*DOCUMENT\s*>", re.I)
    _TEXT_BLOCK = re.compile(br"<\s*TEXT\b[^>]*>(.*?)</\s*TEXT\s*>", re.I | re.S)
    _UUENCODED = re.compile(br"\Abegin [0-7]{3} [^\r\n]+(?:\r?\n|\Z)")

    def __init__(self, config: ParsingConfig) -> None:
        self._config = config

    @property
    def index_parameters(self) -> dict[str, Any]:
        """The configured version of the parse, which decides the indexed text and labels."""
        return {"parser_version": self._config.parser_version}

    def parse(self, raw: bytes, metadata: Mapping[str, Any]) -> ParsedFiling:
        unwrapped = self._unwrap_document(raw)
        repaired = self._close_unterminated_head(unwrapped)
        document = parse_primary(repaired, metadata, config=self._config)
        sections = tuple(
            FilingSection(
                label=self._label(section.part, section.item),
                start=section.text_start,
                end=section.text_end,
            )
            for section in document.sections
        )
        return ParsedFiling(
            accession=document.metadata["accession"],
            source=document.text,
            sections=sections,
            metadata=document.metadata,
        )

    def _unwrap_document(self, raw: bytes) -> bytes:
        documents = list(self._DOCUMENT_TAG.finditer(raw))
        if not documents:
            return raw
        if len(documents) != 1:
            raise ValueError("Expected one primary document, not an SGML submission with attachments")
        closing = list(self._DOCUMENT_CLOSE.finditer(raw))
        if len(closing) != 1 or closing[0].start() < documents[0].end():
            raise ValueError("Expected one primary document, not an SGML submission with attachments")

        document_body = raw[documents[0].end():closing[0].start()]
        text_blocks = list(self._TEXT_BLOCK.finditer(document_body))
        if len(text_blocks) != 1:
            raise ValueError("Expected one primary document with one non-empty TEXT block")
        inner = text_blocks[0].group(1)
        if not inner.strip():
            raise ValueError("Expected one primary document with one non-empty TEXT block")
        if (
            b"\x00" in inner
            or inner.lstrip().startswith(b"%PDF-")
            or self._UUENCODED.match(inner.lstrip()) is not None
        ):
            raise ValueError("Unsupported binary primary document")
        return inner

    def _close_unterminated_head(self, raw: bytes) -> bytes:
        source, encoding = self._decode(raw)
        if not re.search(r"<\s*head\b", source, re.I):
            return raw
        if re.search(r"</\s*head\s*>|<\s*body\b", source, re.I):
            return raw
        content = self._CONTENT_TAG.search(source)
        if content is None:
            return raw
        repaired = source[:content.start()] + "</head>" + source[content.start():]
        return repaired.encode(encoding)

    def _decode(self, raw: bytes) -> tuple[str, str]:
        if raw.startswith(codecs.BOM_UTF8):
            encoding = "utf-8-sig"
        elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            encoding = "utf-16"
        else:
            declared = re.search(br"charset\s*=\s*['\"]?([a-zA-Z0-9_-]+)", raw, re.I)
            if declared:
                encoding = declared[1].decode("ascii")
            else:
                try:
                    return raw.decode("utf-8", errors="strict"), "utf-8"
                except UnicodeDecodeError:
                    encoding = self._config.fallback_encoding
        return raw.decode(encoding, errors="strict"), encoding

    @staticmethod
    def _label(part: str | None, item: str | None) -> str:
        labels = []
        if part:
            labels.append(f"Part {part}")
        if item:
            labels.append(f"Item {item}")
        return ", ".join(labels) if labels else "Preamble"
