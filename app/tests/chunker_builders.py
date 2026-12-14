"""Builders for chunkers in tests; every parameter is stated, none has a code default."""

from __future__ import annotations

from sec_rag.pipeline.chunker import CharacterChunker


def fixed_chunker(max_characters: int) -> CharacterChunker:
    """Contiguous fixed-size chunks without overlap, the shape the pipeline produced first."""
    return CharacterChunker(
        max_characters=max_characters, overlap_characters=0, boundary="fixed",
        boundary_window_characters=1,
    )
