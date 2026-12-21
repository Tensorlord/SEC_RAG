"""Complete rendered primary bodies, conservative source spans, and bounded chunks.

Offsets are half-open Python character offsets: ``text_*`` in normalized text,
``source_*`` in the original bytes decoded with ``document.encoding``. HTML tags
and collapsed whitespace make source spans conservative ranges, not byte offsets.
The raw SHA-256 identifies the archived input. No SEC calls or attachment discovery
occur here. Section detection annotates text; it never selects or discards sections.
"""

from __future__ import annotations

import codecs
import hashlib
import html
import json
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


def _positive_integer(value: object) -> bool:
    return type(value) is int and value > 0


@dataclass(frozen=True)
class ParsingConfig:
    schema_version: int
    parser_version: str
    allowed_forms: tuple[str, ...]
    fallback_encoding: str

    def __post_init__(self) -> None:
        if self.schema_version != 1 or not self.parser_version or not self.allowed_forms:
            raise ValueError("Invalid parsing configuration")
        codecs.lookup(self.fallback_encoding)

    @classmethod
    def from_path(cls, path: str | Path) -> ParsingConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data["allowed_forms"] = tuple(data["allowed_forms"])
        return cls(**data)


@dataclass(frozen=True)
class ChunkingConfig:
    schema_version: int
    chunker_version: str
    max_characters: int
    token_limits: dict[str, int]

    def __post_init__(self) -> None:
        if (
            self.schema_version != 1
            or not self.chunker_version
            or not _positive_integer(self.max_characters)
            or not self.token_limits
            or any(not name or not _positive_integer(limit) for name, limit in self.token_limits.items())
        ):
            raise ValueError("Invalid chunking configuration")

    @classmethod
    def from_path(cls, path: str | Path) -> ChunkingConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class SourceSpan:
    text_start: int
    text_end: int
    source_start: int
    source_end: int


@dataclass(frozen=True)
class PrimarySection:
    section_id: str
    title: str
    item: str | None
    part: str | None
    text_start: int
    text_end: int


@dataclass(frozen=True)
class PrimaryDocument:
    text: str
    sections: tuple[PrimarySection, ...]
    source_spans: tuple[SourceSpan, ...]
    metadata: dict[str, Any]
    source_sha256: str
    parser_version: str
    encoding: str


@dataclass(frozen=True)
class PrimaryChunk:
    chunk_id: str
    text: str
    text_start: int
    text_end: int
    section_id: str
    section_title: str
    item: str | None
    part: str | None
    accession: str
    source_url: str
    source_sha256: str
    source_spans: tuple[SourceSpan, ...]
    metadata: dict[str, Any]
    token_counts: dict[str, int]
    parser_version: str
    chunker_version: str
    chunking_fingerprint: str


@dataclass
class _Piece:
    text: str
    source_start: int | None
    source_end: int | None


class _BodyParser(HTMLParser):
    # HTML element semantics are protocol constants, not configurable selection.
    _BLOCKS = frozenset({
        "address", "article", "aside", "blockquote", "br", "caption", "dd", "div",
        "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2",
        "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p",
        "pre", "section", "table", "tr", "ul",
    })
    _HIDDEN = frozenset({"head", "script", "style", "ix:hidden", "ix:header"})
    _VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})

    def __init__(self, source: str) -> None:
        super().__init__(convert_charrefs=False)
        self.source = source
        self.lines = [0]
        for match in re.finditer("\n", source):
            self.lines.append(match.end())
        self.pieces: list[_Piece] = []
        self.hidden: list[str] = []
        self.headings: set[str] = set()
        self.heading_start: int | None = None
        self.preformatted = False

    def _position(self) -> int:
        line, column = self.getpos()
        return self.lines[line - 1] + column

    def _trim(self, characters: str) -> None:
        while self.pieces:
            piece = self.pieces[-1]
            piece.text = piece.text.rstrip(characters)
            if piece.text:
                return
            self.pieces.pop()

    def _boundary(self, separator: str = "\n") -> None:
        self._trim(" \t")
        if self.pieces and not self.pieces[-1].text.endswith("\n"):
            self.pieces.append(_Piece(separator, None, None))

    def _data(self, data: str, start: int, end: int) -> None:
        if self.hidden:
            return
        normalized = re.sub(r"\s+", " ", data)
        if not self.pieces or self.pieces[-1].text[-1:].isspace():
            normalized = normalized.lstrip()
        if normalized:
            self.pieces.append(_Piece(normalized, start, end))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "body" and self.hidden and self.hidden[0] == "head":
            self.hidden.clear()
        attributes = dict(attrs)
        style = re.sub(r"\s+", "", attributes.get("style") or "").lower()
        hidden = (
            tag in self._HIDDEN or "hidden" in attributes
            or "display:none" in style or "visibility:hidden" in style
        )
        if self.hidden or hidden:
            if tag not in self._VOID:
                self.hidden.append(tag)
            return
        if tag in self._BLOCKS:
            self._boundary()
        elif tag in {"td", "th"}:
            # HTML permits omitted cell closing tags.
            self._boundary("\t")
        if tag == "pre":
            self.preformatted = True
        if re.fullmatch(r"h[1-6]", tag):
            self.heading_start = len(self.pieces)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in self._VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.hidden:
            if tag in self.hidden:
                # Recover mismatched closures without hiding the rest of a report.
                index = len(self.hidden) - 1 - self.hidden[::-1].index(tag)
                del self.hidden[index:]
            return
        if re.fullmatch(r"h[1-6]", tag) and self.heading_start is not None:
            title = "".join(piece.text for piece in self.pieces[self.heading_start:]).strip()
            if title:
                self.headings.add(title)
            self.heading_start = None
        if tag in {"td", "th"}:
            self._boundary("\t")
        elif tag in self._BLOCKS:
            self._boundary()
        if tag == "pre":
            self.preformatted = False

    def handle_data(self, data: str) -> None:
        start = self._position()
        if self.preformatted:
            cursor = start
            for line in data.splitlines(keepends=True):
                self._data(line, cursor, cursor + len(line))
                if line.endswith(("\n", "\r")):
                    self._boundary()
                cursor += len(line)
        else:
            self._data(data, start, start + len(data))

    def handle_entityref(self, name: str) -> None:
        start = self._position()
        token = "&" + name
        if self.source[start + len(token):].startswith(";"):
            token += ";"
        self._data(html.unescape(token), start, start + len(token))

    def handle_charref(self, name: str) -> None:
        start = self._position()
        token = "&#" + name
        if self.source[start + len(token):].startswith(";"):
            token += ";"
        self._data(html.unescape(token), start, start + len(token))

    def render(self) -> tuple[str, tuple[SourceSpan, ...]]:
        self._trim(" \t\n")
        text: list[str] = []
        spans: list[SourceSpan] = []
        cursor = 0
        for piece in self.pieces:
            text.append(piece.text)
            end = cursor + len(piece.text)
            if piece.source_start is not None and piece.source_end is not None:
                spans.append(SourceSpan(cursor, end, piece.source_start, piece.source_end))
            cursor = end
        return "".join(text), tuple(spans)


def _decode(raw: bytes, config: ParsingConfig) -> tuple[str, str]:
    if raw.startswith(codecs.BOM_UTF8):
        encoding = "utf-8-sig"
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encoding = "utf-16"
    else:
        declared = re.search(br"charset\s*=\s*['\"]?([a-zA-Z0-9_-]+)", raw, re.IGNORECASE)
        if declared:
            encoding = declared[1].decode("ascii")
        else:
            try:
                return raw.decode("utf-8", errors="strict"), "utf-8"
            except UnicodeDecodeError:
                encoding = config.fallback_encoding
    return raw.decode(encoding, errors="strict"), encoding


def _starts_a_sentence(line: str, numbered: re.Match[str]) -> bool:
    """Whether a line that opens like a Part or Item heading is running text.

    A heading goes on after its number with punctuation or a capitalised title, or not at
    all. A lowercase word there continues a sentence, as in "Part III incorporates certain
    information by reference" on a cover page.
    """
    return line[numbered.end(1):].lstrip()[:1].islower()


def _sections(text: str, accession: str, headings: set[str]) -> tuple[PrimarySection, ...]:
    boundaries: list[tuple[int, str, str | None, str | None]] = []
    cursor = 0
    part: str | None = None
    for line in text.splitlines(keepends=True):
        title = line.strip()
        item_match = re.match(r"^item\s+(\d+[a-z]?)\b[.\s:–—-]*(.*)$", title, re.IGNORECASE)
        part_match = re.fullmatch(r"part\s+([ivxlcdm]+)(?:[.\s:–—-]+.*)?", title, re.IGNORECASE)
        numbered = item_match or part_match
        if numbered and _starts_a_sentence(title, numbered):
            item_match = part_match = None
        if part_match:
            part = part_match[1].upper()
        if title in headings or item_match or part_match:
            boundaries.append((cursor, title, item_match[1].lower() if item_match else None, part))
        cursor += len(line)
    if not boundaries or boundaries[0][0] != 0:
        boundaries.insert(0, (0, "Preamble", None, None))
    return tuple(
        PrimarySection(
            f"{accession}/section/{index}", title, item, section_part, start,
            boundaries[index + 1][0] if index + 1 < len(boundaries) else len(text),
        )
        for index, (start, title, item, section_part) in enumerate(boundaries)
    )


def parse_primary(
    raw: bytes, metadata: Mapping[str, Any], *, config: ParsingConfig,
) -> PrimaryDocument:
    """Parse the complete primary document; reject empty/binary/submission inputs.

    Metadata must identify ``accession``, ``source_url`` and ``form_type`` (or
    ``form``). Additional provenance, including amendment relationships, survives.
    The raw bytes must be a primary document, never an entire SGML submission.
    """
    values = dict(metadata)
    if "form_type" not in values and "form" in values:
        values["form_type"] = values["form"]
    for required in ("accession", "source_url", "form_type"):
        if not isinstance(values.get(required), str) or not values[required].strip():
            raise ValueError(f"Required primary-document metadata: {required}")
    if values["form_type"] not in config.allowed_forms:
        raise ValueError("Unsupported primary-document form")
    if "form" in values and values["form"] != values["form_type"]:
        raise ValueError("Conflicting form and form_type metadata")
    source, encoding = _decode(raw, config)
    if "\x00" in source or source.lstrip().startswith("%PDF-"):
        raise ValueError("Unsupported binary primary document")
    if re.search(r"<\s*(?:SEC-DOCUMENT|DOCUMENT)\b", source, re.IGNORECASE):
        raise ValueError("Expected one primary document, not an SGML submission with attachments")
    parser = _BodyParser(source)
    if re.search(r"<!doctype\b|</?[a-z][a-z0-9:-]*(?:\s[^<>]*|/?)>", source, re.IGNORECASE):
        parser.feed(source)
        parser.close()
    else:
        cursor = 0
        for line in source.splitlines(keepends=True):
            parser._data(line, cursor, cursor + len(line))
            parser._boundary()
            cursor += len(line)
    text, spans = parser.render()
    if not text.strip():
        raise ValueError("Primary document contains no rendered text")
    return PrimaryDocument(
        text, _sections(text, values["accession"], parser.headings), spans, values,
        hashlib.sha256(raw).hexdigest(), config.parser_version, encoding,
    )


def chunk_primary(
    document: PrimaryDocument, *, config: ChunkingConfig,
    token_counters: Mapping[str, Callable[[str], int]],
) -> list[PrimaryChunk]:
    """Return contiguous, section-bound chunks fitting *every* actual tokenizer.

    Counters include model-specific document prefixes and special tokens. Their
    names must exactly match the configured token limits. No token estimation,
    silent truncation, or implicit fallback tokenizer is permitted. Halving does
    not assume that tokenizer lengths are monotonic with character length.
    """
    if set(token_counters) != set(config.token_limits):
        raise ValueError("Token counters must match every configured model limit")
    fingerprint = hashlib.sha256(
        json.dumps(asdict(config), sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    chunks: list[PrimaryChunk] = []
    span_starts = [span.text_start for span in document.source_spans]
    span_ends = [span.text_end for span in document.source_spans]

    def measure(start: int, end: int) -> tuple[dict[str, int], bool]:
        text = document.text[start:end]
        counts = {name: counter(text) for name, counter in token_counters.items()}
        if any(type(count) is not int or count < 0 for count in counts.values()):
            raise ValueError("Tokenizer returned an invalid token count")
        return counts, all(counts[name] <= limit for name, limit in config.token_limits.items())

    def absorb(windows: list[tuple[int, int, dict[str, int]]], start: int, end: int) -> None:
        """Merge a whitespace-only window into the preceding window of its section.

        A tokenizer rejects whitespace-only text, so such a window must never become a
        chunk. If the merged window no longer fits, the boundary moves back to the last
        rendered character, so the following chunk starts with text and every chunk is
        re-measured.
        """
        if not windows:
            raise ValueError(f"Section has no rendered text at {start}")
        previous_start = windows[-1][0]
        counts, fits = measure(previous_start, end)
        if fits:
            windows[-1] = (previous_start, end, counts)
            return
        text = document.text[previous_start:end]
        cut = previous_start + len(text.rstrip()) - 1
        if cut <= previous_start + len(text) - len(text.lstrip()):
            raise ValueError(f"Rendered text with surrounding whitespace cannot fit limits at {previous_start}")
        head_counts, head_fits = measure(previous_start, cut)
        tail_counts, tail_fits = measure(cut, end)
        if not (head_fits and tail_fits):
            raise ValueError(f"Whitespace remainder cannot be placed within limits at {start}")
        windows[-1:] = [(previous_start, cut, head_counts), (cut, end, tail_counts)]

    for section in document.sections:
        windows: list[tuple[int, int, dict[str, int]]] = []
        start = section.text_start
        while start < section.text_end:
            end = min(start + config.max_characters, section.text_end)
            while True:
                if not document.text[start:end].strip():
                    # Never measured or emitted: tokenizers reject whitespace-only text.
                    absorb(windows, start, end)
                    break
                counts, fits = measure(start, end)
                if fits:
                    windows.append((start, end, counts))
                    break
                if end - start == 1:
                    raise ValueError(f"Single character cannot fit configured model limits at {start}")
                end = start + (end - start) // 2
            start = end
        for start, end, counts in windows:
            text = document.text[start:end]
            first = bisect_right(span_ends, start)
            last = bisect_left(span_starts, end)
            spans = tuple(
                SourceSpan(max(start, span.text_start), min(end, span.text_end), span.source_start, span.source_end)
                for span in document.source_spans[first:last]
            )
            # A separator-only fragment may occur at a small token boundary. Its
            # neighboring source span still gives a conservative source location.
            if not spans:
                neighbor = document.source_spans[min(first, len(document.source_spans) - 1)]
                spans = (SourceSpan(start, end, neighbor.source_start, neighbor.source_end),)
            identity = "/".join((
                document.metadata["accession"], document.parser_version, config.chunker_version,
                document.source_sha256, fingerprint, f"{start}-{end}",
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
            ))
            chunks.append(PrimaryChunk(
                hashlib.sha256(identity.encode("utf-8")).hexdigest(), text, start, end,
                section.section_id, section.title, section.item, section.part,
                document.metadata["accession"], document.metadata["source_url"], document.source_sha256,
                spans, dict(document.metadata), counts, document.parser_version,
                config.chunker_version, fingerprint,
            ))
    return chunks
