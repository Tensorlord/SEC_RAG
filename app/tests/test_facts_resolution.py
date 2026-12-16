"""Period resolution of facts search (sec_rag.facts.resolution).

These functions read the ``period`` field of ``facts search``.
"""

from __future__ import annotations

from sec_rag.facts.resolution import _extract_period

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
