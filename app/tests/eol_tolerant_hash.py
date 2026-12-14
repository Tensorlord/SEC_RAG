"""Line-ending tolerant comparison of live-file sha256 pins (test support).

Manifests, run profiles and fixtures pin files by the sha256 of their bytes, but a git checkout may
hold a text file with LF or CRLF line endings depending on core.autocrlf. A pinned value therefore
matches a file when it is the sha256 of

* the file bytes as they are,
* the bytes with every CRLF replaced by LF, or
* that LF form with every LF replaced by CRLF.

Only a carriage return directly before a line feed may differ; any other change of the content
(including a carriage return elsewhere) gives other digests and fails. Content that contains a NUL
byte is treated as binary and compared by its exact bytes only. A file whose pinned bytes mix both
endings matches only its exact bytes, because the mixed arrangement cannot be rebuilt from a
converted copy. Frozen records of earlier file states and byte-prefix checks are not live-file
pins and stay exact byte comparisons at their call sites.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

_CRLF, _LF = b"\r\n", b"\n"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def hash_forms(data: bytes) -> set[str]:
    """Upper-case sha256 digests that a live-file pin of these bytes may hold."""
    if b"\x00" in data:
        return {_sha256(data)}
    lf = data.replace(_CRLF, _LF)
    return {_sha256(data), _sha256(lf), _sha256(lf.replace(_LF, _CRLF))}


def matches_pin(source: Path | bytes, pinned_sha256: str) -> bool:
    """Whether the pinned hex digest (any case) is one of the line-ending forms of the source."""
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    return pinned_sha256.upper() in hash_forms(data)
