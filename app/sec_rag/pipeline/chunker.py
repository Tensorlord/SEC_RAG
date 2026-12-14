"""Section-aware chunks with exact parsed-text spans, sized by configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline.parser import ParsedFiling

FIXED_BOUNDARY = "fixed"
BLOCK_BOUNDARY = "block"
_BOUNDARIES = (FIXED_BOUNDARY, BLOCK_BOUNDARY)


@dataclass(frozen=True)
class FilingChunk:
    accession: str
    start: int
    end: int
    label: str
    text: str


def _is_int(value: object) -> bool:
    return type(value) is int


class CharacterChunker:
    """Split each parsed section into chunks of at most ``max_characters``.

    ``boundary`` ``fixed`` cuts at the limit. ``block`` cuts just after the last line break
    inside the final ``boundary_window_characters`` before the limit, else just after the last
    whitespace character there, else at the limit. A section's last chunk always ends at the
    section's end. Each chunk after the first starts ``overlap_characters`` before the end of
    the previous one, so with overlap 0 the chunks of a section tile it exactly. No parameter
    has a default: the caller states all four.
    """

    def __init__(
        self,
        *,
        max_characters: int,
        overlap_characters: int,
        boundary: str,
        boundary_window_characters: int,
    ) -> None:
        if not _is_int(max_characters) or max_characters < 1:
            raise ValueError("max_characters must be a positive integer")
        if not _is_int(overlap_characters) or not 0 <= overlap_characters < max_characters:
            raise ValueError("overlap_characters must be an integer from 0 to below max_characters")
        if boundary not in _BOUNDARIES:
            raise ValueError("boundary must be 'fixed' or 'block'")
        if not _is_int(boundary_window_characters) or not 1 <= boundary_window_characters <= max_characters:
            raise ValueError("boundary_window_characters must be an integer from 1 to max_characters")
        if boundary == BLOCK_BOUNDARY and overlap_characters + boundary_window_characters > max_characters:
            # A chunk is then at least max - window + 1 long, longer than the overlap, so each
            # chunk starts after the previous one.
            raise ValueError("overlap_characters plus boundary_window_characters exceeds max_characters")
        self._max_characters = max_characters
        self._overlap_characters = overlap_characters
        self._boundary = boundary
        self._window = boundary_window_characters

    @property
    def max_characters(self) -> int:
        return self._max_characters

    @property
    def index_parameters(self) -> dict[str, Any]:
        """Everything that decides which chunks a filing yields."""
        return {
            "max_characters": self._max_characters,
            "overlap_characters": self._overlap_characters,
            "boundary": self._boundary,
            "boundary_window_characters": self._window,
        }

    def chunk(self, filing: ParsedFiling) -> list[FilingChunk]:
        chunks: list[FilingChunk] = []
        for section in filing.sections:
            start = section.start
            while start < section.end:
                limit = start + self._max_characters
                if limit >= section.end:
                    end = section.end
                elif self._boundary == BLOCK_BOUNDARY:
                    end = self._block_end(filing.source, limit)
                else:
                    end = limit
                chunks.append(
                    FilingChunk(
                        accession=filing.accession,
                        start=start,
                        end=end,
                        label=section.label,
                        text=filing.source[start:end],
                    )
                )
                if end >= section.end:
                    break
                start = end - self._overlap_characters
        return chunks

    def _block_end(self, source: str, limit: int) -> int:
        window_start = limit - self._window
        line_break = source.rfind("\n", window_start, limit)
        if line_break >= 0:
            return line_break + 1
        for index in range(limit - 1, window_start - 1, -1):
            if source[index].isspace():
                return index + 1
        return limit


@dataclass(frozen=True)
class ChunkingOptions:
    """The ``retrieval.chunking`` section: exactly these keys, no default of its own.

    ``max_characters`` is not here: it stays in ``config/bulk/chunking.json``, which frozen
    pilot evidence pins byte for byte.
    """

    overlap_characters: int
    boundary: str
    boundary_window_characters: int

    def __post_init__(self) -> None:
        if not _is_int(self.overlap_characters) or self.overlap_characters < 0:
            raise ConfigurationError("retrieval.chunking.overlap_characters must be a non-negative integer")
        if self.boundary not in _BOUNDARIES:
            raise ConfigurationError("retrieval.chunking.boundary must be 'fixed' or 'block'")
        if not _is_int(self.boundary_window_characters) or self.boundary_window_characters < 1:
            raise ConfigurationError(
                "retrieval.chunking.boundary_window_characters must be a positive integer")

    @classmethod
    def from_mapping(cls, values: Any) -> ChunkingOptions:
        names = ("overlap_characters", "boundary", "boundary_window_characters")
        if not isinstance(values, dict):
            raise ConfigurationError("retrieval.chunking must be an object")
        for name in names:
            if name not in values:
                raise ConfigurationError(f"retrieval.chunking.{name} is missing")
        extra = sorted(set(values) - set(names))
        if extra:
            raise ConfigurationError(f"retrieval.chunking.{extra[0]} is not a known key")
        return cls(**{name: values[name] for name in names})


def build_chunker(max_characters: int, options: ChunkingOptions) -> CharacterChunker:
    """The production chunker; a value the chunker refuses is a configuration error naming its key."""
    try:
        return CharacterChunker(
            max_characters=max_characters,
            overlap_characters=options.overlap_characters,
            boundary=options.boundary,
            boundary_window_characters=options.boundary_window_characters,
        )
    except ValueError as exc:
        # Each constructor message begins with the parameter it refuses.
        key = str(exc).split()[0]
        scope = "chunking" if key == "max_characters" else "retrieval.chunking"
        raise ConfigurationError(f"{scope}.{key} is invalid") from exc
