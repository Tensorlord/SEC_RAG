"""Company and period resolution of facts search (sec_rag.facts.resolution).

These functions read the ``company`` and ``period`` fields of ``facts search``.
"""

from __future__ import annotations

from sec_rag.facts.resolution import (
    _TICKER_TO_CIK,
    _extract_period,
    _resolve_cik,
    _resolve_ticker,
)

# ── FY-prefix year priority tests ─────────────────────────


class TestExtractPeriodFyPriority:
    """_extract_period must prefer an FY-prefixed year over an earlier bare year."""

    def test_fy_prefix_wins_over_earlier_bare_year(self) -> None:
        """'in 2020 and FY2023' → fiscal_year=2023 (FY-prefix beats bare year)."""
        fy, fp = _extract_period("in 2020 and FY2023")
        assert fy == 2023, f"Expected FY-prefix year 2023, got {fy}"

    def test_bare_year_used_when_no_fy_prefix(self) -> None:
        """Without FY prefix, the bare year should still be found."""
        fy, fp = _extract_period("Apple's 2022 revenue")
        assert fy == 2022

    def test_fy_prefix_wins_over_later_bare_year(self) -> None:
        """'FY2021 results through 2023' → 2021 (FY-prefix is explicit)."""
        fy, fp = _extract_period("FY2021 results through 2023")
        assert fy == 2021

    def test_fiscal_year_keyword_wins(self) -> None:
        """'fiscal year 2022' must be preferred over a bare year."""
        fy, fp = _extract_period("2019 comparison to fiscal year 2022")
        assert fy == 2022

    def test_no_year_still_returns_none(self) -> None:
        """No year in text → fiscal_year is None."""
        fy, _ = _extract_period("What is Apple's net income?")
        assert fy is None

    def test_for_fiscal_year_is_tier_1(self) -> None:
        """'for fiscal year 2018' must be tier-1 (fiscal-prefix), not tier-2 (for-prefix).

        'for fiscal year YYYY' is an explicit tier-1 pattern, so it is not read as
        a 'for YYYY' tier-2 match (whose optional '(fiscal year)?' group would
        consume the whole phrase) and it wins over any earlier bare year.
        """
        # Verify tier-1 wins over an earlier bare year
        fy, fp = _extract_period("results in 2015 and for fiscal year 2018")
        assert fy == 2018, f"'for fiscal year YYYY' must be tier-1 fiscal-prefix; got fy={fy}"
        # Also verify the standalone case
        fy2, fp2 = _extract_period("for fiscal year 2018")
        assert fy2 == 2018
        assert fp2 == "FY"


# ── Single-letter ticker guard tests ──────────────────────


class TestShortTickerGuard:
    """Single/double-char tickers must only match when written in UPPERCASE."""

    def test_uppercase_T_resolves_ticker(self) -> None:
        """'AT&T T FY2023' — uppercase 'T' in isolation resolves to a ticker."""
        # The text contains standalone uppercase T
        result = _resolve_ticker("T FY2023 net income")
        assert result == "T"

    def test_lowercase_t_in_sentence_no_false_positive(self) -> None:
        """'the net income' — lowercase 't' must NOT resolve ticker T."""
        result = _resolve_ticker("What is the net income of Apple?")
        # Should resolve 'apple' → AAPL, NOT 'T' for lowercase 't'
        assert result == "AAPL"

    def test_uppercase_V_resolves_ticker(self) -> None:
        """Uppercase 'V' in isolation resolves to the Visa ticker."""
        result = _resolve_ticker("V FY2023 revenue")
        assert result == "V"

    def test_lowercase_v_no_false_positive(self) -> None:
        """'revenues' — lowercase 'v' must not match ticker V."""
        result = _resolve_ticker("What are the revenues of Apple?")
        # Resolves via company name → AAPL; 'v' in 'revenues' must not trigger V
        assert result == "AAPL"

    def test_uppercase_F_resolves_ticker(self) -> None:
        """Uppercase 'F' in isolation resolves to the Ford ticker."""
        result = _resolve_ticker("F Q2 2022 operating income")
        assert result == "F"

    def test_lowercase_f_no_false_positive(self) -> None:
        """'for' — lowercase 'f' in 'for' must not match ticker F."""
        result = _resolve_ticker("What was the net income for Apple?")
        assert result == "AAPL"

    def test_long_ticker_still_case_insensitive(self) -> None:
        """3+ char tickers remain case-insensitive (existing behaviour)."""
        result = _resolve_ticker("aapl net income 2023")
        assert result == "AAPL"


# ── Entity extraction tests ───────────────────────────────────────────────────


class TestEntityExtraction:
    """_resolve_ticker must map company names and ticker symbols correctly."""

    def test_apple_name(self) -> None:
        assert _resolve_ticker("What was Apple's FY2023 net income?") == "AAPL"

    def test_apple_name_case_insensitive(self) -> None:
        assert _resolve_ticker("what was apple's net income") == "AAPL"

    def test_microsoft_name(self) -> None:
        assert _resolve_ticker("How much revenue did Microsoft report?") == "MSFT"

    def test_amazon_name(self) -> None:
        assert _resolve_ticker("What is Amazon's revenue?") == "AMZN"

    def test_ticker_symbol_aapl(self) -> None:
        assert _resolve_ticker("AAPL net income 2023") == "AAPL"

    def test_ticker_symbol_msft(self) -> None:
        assert _resolve_ticker("MSFT revenue FY2022") == "MSFT"

    def test_unknown_entity_returns_none(self) -> None:
        assert _resolve_ticker("What is the weather today?") is None

    def test_cik_from_static_map(self) -> None:
        cik = _resolve_cik("AAPL", use_edgar_fallback=False)
        assert cik == "0000320193"

    def test_cik_unknown_ticker_no_fallback(self) -> None:
        cik = _resolve_cik("XYZUNKNOWN99", use_edgar_fallback=False)
        assert cik is None

    def test_meta_facebook_maps_to_same_cik(self) -> None:
        cik_meta = _resolve_cik(_resolve_ticker("Meta earnings"), use_edgar_fallback=False)
        cik_fb = _resolve_cik(_resolve_ticker("Facebook revenue"), use_edgar_fallback=False)
        assert cik_meta == cik_fb == "0001326801"


# ── Period extraction tests ───────────────────────────────────────────────────


class TestPeriodExtraction:
    """_extract_period must correctly identify fiscal year and period."""

    def test_fy_prefix(self) -> None:
        fy, fp = _extract_period("Apple FY2023 net income")
        assert fy == 2023
        assert fp == "FY"

    def test_fy_with_space(self) -> None:
        fy, fp = _extract_period("Apple FY 2023 revenue")
        assert fy == 2023
        assert fp == "FY"

    def test_fiscal_year_full(self) -> None:
        fy, fp = _extract_period("fiscal year 2022 results")
        assert fy == 2022
        assert fp == "FY"

    def test_bare_year(self) -> None:
        fy, fp = _extract_period("Apple's 2023 net income")
        assert fy == 2023
        assert fp == "FY"

    def test_quarter_q1(self) -> None:
        fy, fp = _extract_period("Apple Q1 2023 revenue")
        assert fy == 2023
        assert fp == "Q1"

    def test_quarter_q4(self) -> None:
        fy, fp = _extract_period("revenue for Q4 2022")
        assert fy == 2022
        assert fp == "Q4"

    def test_quarter_word_first(self) -> None:
        fy, fp = _extract_period("first quarter 2022 results")
        assert fp == "Q1"

    def test_quarter_word_fourth(self) -> None:
        fy, fp = _extract_period("fourth quarter results")
        assert fp == "Q4"

    def test_no_year_returns_none(self) -> None:
        fy, fp = _extract_period("What was Apple's net income?")
        assert fy is None

    def test_fiscal_year_prefix_query(self) -> None:
        """A net income query names the period FY2023."""
        fy, fp = _extract_period("What was Apple's FY2023 net income?")
        assert fy == 2023
        assert fp == "FY"


# ── Visa CIK regression tests ────────────────────────────────────


class TestVisaCik:
    """Visa (V) maps to Visa Inc.'s CIK (0001403161), not to AT&T's (0000732717).

    Note: GOOGL/GOOG and BRK.A/BRK.B intentionally share CIKs (same company,
    different share classes).  No universal no-collision assertion is added
    because of those legitimate duplicates.
    """

    _VISA_CIK = "0001403161"
    _ATT_CIK = "0000732717"

    def test_visa_maps_to_correct_cik(self) -> None:
        """V must map to Visa Inc.'s SEC CIK 0001403161."""
        assert _TICKER_TO_CIK["V"] == self._VISA_CIK, (
            f"V must map to Visa CIK {self._VISA_CIK!r}; got {_TICKER_TO_CIK['V']!r}"
        )

    def test_att_cik_unchanged(self) -> None:
        """T (AT&T) must still map to 0000732717 — no regression on AT&T."""
        assert _TICKER_TO_CIK["T"] == self._ATT_CIK, (
            f"T must still map to AT&T CIK {self._ATT_CIK!r}; got {_TICKER_TO_CIK['T']!r}"
        )

    def test_visa_and_att_do_not_share_cik(self) -> None:
        """V and T must map to distinct CIKs."""
        assert _TICKER_TO_CIK["V"] != _TICKER_TO_CIK["T"], (
            f"V and T must have different CIKs; "
            f"both map to {_TICKER_TO_CIK['V']!r}"
        )

    def test_resolve_cik_visa_ticker(self) -> None:
        """_resolve_cik('V') must return Visa's CIK, not AT&T's."""
        cik = _resolve_cik("V", use_edgar_fallback=False)
        assert cik == self._VISA_CIK, f"_resolve_cik('V') must be {self._VISA_CIK!r}; got {cik!r}"
        assert cik != self._ATT_CIK, "_resolve_cik('V') must not return AT&T's CIK"

    def test_resolve_cik_att_ticker(self) -> None:
        """_resolve_cik('T') must still return AT&T's CIK (no regression)."""
        cik = _resolve_cik("T", use_edgar_fallback=False)
        assert cik == self._ATT_CIK, f"_resolve_cik('T') must be {self._ATT_CIK!r}; got {cik!r}"

    def test_visa_name_routes_to_visa_cik(self) -> None:
        """Resolving 'visa' by company name must also produce the correct CIK."""
        ticker = _resolve_ticker("What was Visa's revenue in FY2023?")
        assert ticker == "V", f"Expected ticker 'V' for Visa query; got {ticker!r}"
        cik = _resolve_cik(ticker, use_edgar_fallback=False) if ticker else None
        assert cik == self._VISA_CIK, (
            f"End-to-end: Visa query must resolve to CIK {self._VISA_CIK!r}; got {cik!r}"
        )


class TestCompanyNameResolution:
    """Company-name → ticker resolution for companies named in questions.

    A question usually names the company ("3M"), not the ticker (MMM), so
    ``_resolve_ticker`` must resolve the name for ``facts search`` to find the company.
    """

    def test_3m_name_resolves_to_mmm(self) -> None:
        assert _resolve_ticker("3M's operating income in FY2021") == "MMM"

    def test_boeing_name_resolves_to_ba(self) -> None:
        assert _resolve_ticker("Boeing's FY2022 revenue") == "BA"

    def test_amd_full_name_resolves_to_amd(self) -> None:
        assert _resolve_ticker("Advanced Micro Devices net income") == "AMD"

    def test_amd_ticker_still_resolves(self) -> None:
        # "AMD" was already resolvable via the ticker word-boundary loop.
        assert _resolve_ticker("What was AMD's FY2022 revenue?") == "AMD"

    def test_netflix_unaffected(self) -> None:
        assert _resolve_ticker("Netflix current liabilities") == "NFLX"
