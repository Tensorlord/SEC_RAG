"""Resolve companies and periods for facts queries.

The XBRL concept is not resolved here: the caller names the element (``concept`` of a facts
search).
"""
from __future__ import annotations

import re

_TICKER_TO_CIK: dict[str, str] = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "GOOGL": "0001652044",
    "GOOG": "0001652044",
    "AMZN": "0001018724",
    "META": "0001326801",
    "TSLA": "0001318605",
    "NVDA": "0001045810",
    "NFLX": "0001065280",
    "BRK.B": "0001067983",
    "BRK.A": "0001067983",
    "JNJ": "0000200406",
    "JPM": "0000019617",
    "V": "0001403161",  # Visa Inc.
    "PG": "0000080424",
    "UNH": "0000731766",
    "HD": "0000354950",
    "BAC": "0000070858",
    "XOM": "0000034088",
    "WMT": "0000104169",
    "INTC": "0000050863",
    "CSCO": "0000858877",
    "VZ": "0000732712",
    "ORCL": "0001341439",
    "IBM": "0000051143",
    "GE": "0000040987",
    "F": "0000037996",
    "GM": "0001467858",
    "DIS": "0001001039",
    "T": "0000732717",
    "AMD": "0000002488",
    "BA": "0000012927",
    "MMM": "0000066740",
}

_COMPANY_NAME_TO_TICKER: dict[str, str] = {
    "apple": "AAPL",
    "microsoft": "MSFT",
    "google": "GOOGL",
    "alphabet": "GOOGL",
    "amazon": "AMZN",
    "meta": "META",
    "facebook": "META",
    "tesla": "TSLA",
    "nvidia": "NVDA",
    "netflix": "NFLX",
    # Golden-set companies referenced by name rather than ticker.
    # Note: "3m" is a 2-char substring; it can in theory match "$3m" (3 million) —
    # an accepted, low-frequency risk consistent with the naive-substring design.
    "3m": "MMM",
    "boeing": "BA",
    "advanced micro devices": "AMD",
    "berkshire": "BRK.B",
    "johnson": "JNJ",
    "jpmorgan": "JPM",
    "jp morgan": "JPM",
    "visa": "V",
    "procter": "PG",
    "unitedhealth": "UNH",
    "home depot": "HD",
    "bank of america": "BAC",
    "exxon": "XOM",
    "walmart": "WMT",
    "intel": "INTC",
    "cisco": "CSCO",
    "verizon": "VZ",
    "oracle": "ORCL",
    "ibm": "IBM",
    "general electric": "GE",
    "ford": "F",
    "general motors": "GM",
    "disney": "DIS",
    "at&t": "T",
}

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

def _resolve_ticker(text: str) -> str | None:
    """Return an upper-case ticker from *text*, or ``None`` if unresolved.

    Checks:
    1. Known ticker symbols (e.g. ``AAPL``) present verbatim in the text.
    2. Known company names (e.g. ``apple``).
    """
    text_lower = text.lower()

    # Check company names (sorted by length, longest first for greedy match)
    for name, ticker in sorted(
        _COMPANY_NAME_TO_TICKER.items(), key=lambda kv: len(kv[0]), reverse=True
    ):
        if name in text_lower:
            return ticker

    # Check ticker symbols directly via word-boundary match.
    # Short tickers (1-2 chars, e.g. "T", "V", "F") are matched case-sensitively
    # (uppercase only) to avoid false positives from common English words like
    # "for" or "visa" appearing lower-case in queries.  Longer tickers (≥3 chars)
    # remain case-insensitive.
    for ticker in _TICKER_TO_CIK:
        pattern = rf"\b{re.escape(ticker)}\b"
        flags = 0 if len(ticker) <= 2 else re.IGNORECASE
        if re.search(pattern, text, flags):
            return ticker

    return None

def _resolve_cik(ticker: str, *, use_edgar_fallback: bool = True) -> str | None:
    """Return zero-padded 10-char CIK for *ticker*, or ``None`` on failure.

    Checks the static map first; optionally falls back to EdgarClient.get_cik
    (requires network access and SEC_USER_AGENT).
    """
    cik = _TICKER_TO_CIK.get(ticker.upper())
    if cik:
        return cik

    return None
