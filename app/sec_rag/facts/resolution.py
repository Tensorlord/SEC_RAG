"""Resolve the period of a facts query.

The company is not resolved here (the application resolves it to a CIK), and neither is the XBRL
concept: the caller names the element (``concept`` of a facts search).
"""
from __future__ import annotations

import re

_FY_YEAR_RE = re.compile(
    r"\bfy\s*(\d{4})\b"
    r"|\bfiscal\s+(?:year\s+)?(\d{4})\b"
    r"|\bfor\s+fiscal\s+year\s+(\d{4})\b"  # "for fiscal year YYYY" → g3 (tier 1c)
    r"|\bfor\s+(\d{4})\b"  # "for YYYY" only → g4 (tier 2)
    r"|\bin\s+(\d{4})\b"  # "in YYYY" → g5 (tier 2)
    r"|\b(\d{4})\b",  # bare year → g6 (tier 3)
    re.IGNORECASE,
)

_QUARTER_RE = re.compile(
    r"\bq([1-4])\b"
    r"|\b(?:first|second|third|fourth)\s+quarter\b"
    r"|\bquarter\s+([1-4])\b",
    re.IGNORECASE,
)

_QUARTER_WORD_MAP = {
    "first": "Q1",
    "second": "Q2",
    "third": "Q3",
    "fourth": "Q4",
}

def _extract_period(text: str) -> tuple[int | None, str]:
    """Extract (fiscal_year, fiscal_period) from *text*.

    Year extraction uses a three-tier priority scheme that scans all regex
    matches before choosing:

    1. **FY/fiscal-prefix** (regex groups 1-3): ``FY2023``, ``FY 2023``,
       ``fiscal year 2023``, ``fiscal 2023``, ``for fiscal year 2023``.
       These are the most explicit and win over any positionally-earlier year
       with a weaker prefix.
       Example: ``"in 2020 and FY2023"`` → 2023.
       Example: ``"for fiscal year 2018"`` → 2018 (tier 1, not tier 2).

    2. **Positional prepositions** (regex groups 4-5): ``for 2023``,
       ``in 2023``.  Used only when no FY/fiscal-prefix year is present.

    3. **Bare year** (regex group 6): plain ``2023``.  Last resort, used when
       no higher-priority match exists anywhere in the text.

    Returns:
        A ``(fiscal_year, fiscal_period)`` tuple where:
        - ``fiscal_year`` is an int (e.g. 2023) or ``None`` if not found.
        - ``fiscal_period`` is ``"Q1"``/``"Q2"``/``"Q3"``/``"Q4"`` or ``"FY"``.
    """
    # Determine quarter first (before year so we can distinguish Q1 2023 vs FY)
    fiscal_period = "FY"
    qm = _QUARTER_RE.search(text)
    if qm:
        if qm.group(1):
            fiscal_period = f"Q{qm.group(1)}"
        elif qm.group(2):
            fiscal_period = f"Q{qm.group(2)}"
        else:
            # word form
            matched_word = qm.group(0).lower()
            for word, qcode in _QUARTER_WORD_MAP.items():
                if word in matched_word:
                    fiscal_period = qcode
                    break

    # Scan ALL matches across the text, bucketing into three priority tiers.
    # groups layout (6 groups):
    #   g1 — tier 1a: FY*/fy* prefix
    #   g2 — tier 1b: fiscal*/fiscal year* prefix
    #   g3 — tier 1c: "for fiscal year YYYY" (explicit fiscal intent)
    #   g4 — tier 2a: "for YYYY" (bare "for" only)
    #   g5 — tier 2b: "in YYYY"
    #   g6 — tier 3:  bare year
    fy_prefix_year: int | None = None  # tier 1: FY*/fiscal* (groups 1-3)
    positional_year: int | None = None  # tier 2: for/in prefix (groups 4-5)
    bare_year: int | None = None  # tier 3: bare year (group 6)

    for m in _FY_YEAR_RE.finditer(text):
        g1, g2, g3, g4, g5, g6 = m.groups()
        if (g1 or g2 or g3) and fy_prefix_year is None:
            raw = g1 or g2 or g3
            year = int(raw)
            if 1993 <= year <= 2030:
                fy_prefix_year = year
        elif (g4 or g5) and positional_year is None:
            raw = g4 or g5
            year = int(raw)
            if 1993 <= year <= 2030:
                positional_year = year
        elif g6 and bare_year is None:
            year = int(g6)
            if 1993 <= year <= 2030:
                bare_year = year

    fiscal_year = (
        fy_prefix_year
        if fy_prefix_year is not None
        else (positional_year if positional_year is not None else bare_year)
    )
    return fiscal_year, fiscal_period
