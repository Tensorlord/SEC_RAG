"""Idempotency test for load_facts.

Verifies that calling load_facts twice with the same companyfacts payload
does NOT increase the row count in the facts table.

Design choices:
- Uses a real Postgres DB (requires DATABASE_URL) with an isolated CIK
  so it never clashes with production data or other workers.
- Cleans up after itself (deletes the test rows on teardown).
- Skips gracefully when DATABASE_URL is unset or the DB is unreachable.
- Does NOT call any live SEC APIs — the facts fixture is synthetic.
- Hermetic unit tests (no DB required) mock the engine and session to
  verify the return-value logic for all-new, all-conflict, and
  partial-conflict batches.
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine, text

from sec_rag.index.facts_store import load_facts

# ---------------------------------------------------------------------------
# Synthetic companyfacts fixture
# ---------------------------------------------------------------------------


def _make_companyfacts(cik: str, ticker: str) -> dict:
    """Return a minimal synthetic companyfacts payload for testing."""
    return {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "end": "2023-09-30",
                                "val": 96995000000,
                                "accn": "TEST-ACCESSION-001",
                                "fy": 2023,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2023-11-03",
                                "frame": "CY2023",
                            },
                            {
                                "end": "2022-09-24",
                                "val": 99803000000,
                                "accn": "TEST-ACCESSION-002",
                                "fy": 2022,
                                "fp": "FY",
                                "form": "10-K",
                                "filed": "2022-10-28",
                                "frame": "CY2022",
                            },
                        ]
                    }
                }
            }
        }
    }


# ---------------------------------------------------------------------------
# Hermetic unit tests — no live DB required
# ---------------------------------------------------------------------------
# These tests mock _make_engine and Session so load_facts can be exercised
# purely in-process.  The RETURNING-based counting logic is tested here:
# - all-new batch        → positive count equal to rows submitted
# - all-conflict batch   → 0 (RETURNING emits no rows)
# - partial-conflict     → count of actually-inserted rows only
# ---------------------------------------------------------------------------


def _make_mock_session(returning_rows_per_batch: list[list]) -> MagicMock:
    """Build a mock Session context manager whose execute() yields controlled results.

    ``returning_rows_per_batch`` is a list of lists; each inner list represents
    the rows returned by RETURNING for one successive execute() call.  The mock
    session is returned as a context-manager-compatible object so it works with
    ``with Session(engine) as session:``.
    """
    call_count = [0]

    mock_execute_results = []
    for rows in returning_rows_per_batch:
        mock_result = MagicMock()
        mock_result.fetchall.return_value = rows
        mock_execute_results.append(mock_result)

    def _execute(_stmt):
        idx = call_count[0]
        call_count[0] += 1
        return mock_execute_results[idx]

    mock_session = MagicMock()
    mock_session.execute.side_effect = _execute
    mock_session.commit.return_value = None

    # Make the session usable as a context manager: ``with Session(engine) as session:``
    mock_session_instance = MagicMock()
    mock_session_instance.__enter__ = MagicMock(return_value=mock_session)
    mock_session_instance.__exit__ = MagicMock(return_value=False)

    return mock_session_instance


def _patch_load_facts(returning_rows_per_batch: list[list]):
    """Return a context manager that patches _make_engine and Session."""
    import sec_rag.index.facts_store as facts_store_mod

    mock_engine = MagicMock()
    mock_session_ctx = _make_mock_session(returning_rows_per_batch)

    engine_patch = patch.object(facts_store_mod, "_make_engine", return_value=mock_engine)
    session_patch = patch("sec_rag.index.facts_store.Session", return_value=mock_session_ctx)
    return engine_patch, session_patch


def test_load_facts_reingest_returns_zero() -> None:
    """Re-ingesting a fully-duplicate payload must return 0, not a negative number.

    Simulates an all-conflict batch where RETURNING emits no rows (every row
    already existed); a count taken from the driver's rowcount would be -1 here.
    """
    # 2 rows in fixture, all conflict → RETURNING returns [] for the single batch
    engine_patch, session_patch = _patch_load_facts(returning_rows_per_batch=[[]])
    with engine_patch, session_patch:
        result = load_facts(
            cik="TEST000001",
            ticker="TSTIDM",
            facts_dict=_make_companyfacts("TEST000001", "TSTIDM"),
        )
    assert result == 0, f"Expected 0 on re-ingest, got {result}"


def test_load_facts_first_ingest_returns_positive_count() -> None:
    """First ingest of a 2-row payload must return 2.

    Simulates an all-new batch where RETURNING emits one row per inserted fact.
    Uses sentinel tuples to represent the two returned id values.
    """
    # 2 rows in fixture, all new → RETURNING returns 2 sentinel rows.
    # Row shape is irrelevant — load_facts only counts rows via len(fetchall()),
    # never indexes them.
    engine_patch, session_patch = _patch_load_facts(returning_rows_per_batch=[[(1,), (2,)]])
    with engine_patch, session_patch:
        result = load_facts(
            cik="TEST000002",
            ticker="TSTNEW",
            facts_dict=_make_companyfacts("TEST000002", "TSTNEW"),
        )
    assert result == 2, f"Expected 2 on first ingest, got {result}"


def test_load_facts_partial_conflict_returns_correct_count() -> None:
    """Partial-conflict batch (1 new, 1 duplicate) must return 1.

    Simulates a batch where only one of two rows survives the ON CONFLICT DO
    NOTHING check.  Verifies the RETURNING approach counts only actual inserts.
    """
    # 2 rows in fixture, 1 conflict → RETURNING returns only the 1 inserted row
    engine_patch, session_patch = _patch_load_facts(returning_rows_per_batch=[[(42,)]])
    with engine_patch, session_patch:
        result = load_facts(
            cik="TEST000003",
            ticker="TSTPRT",
            facts_dict=_make_companyfacts("TEST000003", "TSTPRT"),
        )
    assert result == 1, f"Expected 1 on partial-conflict ingest, got {result}"


def _make_large_companyfacts(cik: str, ticker: str, n_entries: int) -> dict:
    """Return a synthetic companyfacts payload with ``n_entries`` fact rows.

    Generates entries with distinct end_date values so each produces a unique
    row.  Used to exercise multi-batch code paths (batch_size=1000).
    """
    entries = [
        {
            "end": f"2020-{(i % 12) + 1:02d}-{(i % 28) + 1:02d}",
            "val": float(i),
            "accn": f"TEST-ACCN-{i:07d}",
            "fy": 2020 + (i // 365),
            "fp": "FY",
            "form": "10-K",
            "filed": f"2021-01-{(i % 28) + 1:02d}",
            "frame": f"CY{2020 + (i // 365)}",
        }
        for i in range(n_entries)
    ]
    return {
        "facts": {
            "us-gaap": {
                "NetIncomeLoss": {
                    "units": {
                        "USD": entries,
                    }
                }
            }
        }
    }


def test_load_facts_multi_batch_accumulates_correctly() -> None:
    """Cross-batch accumulation: inserted counts from each batch must be summed.

    Drives load_facts with 1500 rows (> batch_size=1000) so two execute() calls
    are made.  The mock returns 1000 inserted rows for batch-1 and 500 for
    batch-2.  Asserts that the total returned is 1500, proving the
    ``inserted += len(result.fetchall())`` loop accumulates across batches.

    A loop that kept only the last batch would return 500.
    """
    batch1_rows = 1000
    batch2_rows = 500
    total_rows = batch1_rows + batch2_rows  # 1500

    # Row shape is irrelevant — load_facts only counts rows via len(fetchall()),
    # never indexes them.
    returning_per_batch = [
        [(i,) for i in range(batch1_rows)],  # batch 1: 1000 inserted
        [(i,) for i in range(batch2_rows)],  # batch 2: 500 inserted
    ]

    engine_patch, session_patch = _patch_load_facts(returning_rows_per_batch=returning_per_batch)
    with engine_patch, session_patch:
        result = load_facts(
            cik="TEST000004",
            ticker="TSTMBT",
            facts_dict=_make_large_companyfacts("TEST000004", "TSTMBT", total_rows),
        )

    assert result == total_rows, (
        f"Expected {total_rows} total inserted across 2 batches, got {result}. "
        "Cross-batch accumulation may be broken."
    )


# ---------------------------------------------------------------------------
# Idempotency test
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_load_facts_is_idempotent(facts_database_url: str) -> None:
    """Calling load_facts twice with the same payload must not increase row count.

    Skips when DATABASE_URL is unset and fails clearly unless the DB is at head.
    """
    pg_database_url = facts_database_url
    # Use a unique synthetic CIK so we never collide with real ingest data.
    # Prefix "TEST" ensures it cannot match real 10-digit CIKs.
    test_cik = f"TEST{uuid.uuid4().hex[:6].upper()}"
    test_ticker = "TESTIDM"
    facts_dict = _make_companyfacts(test_cik, test_ticker)

    engine = create_engine(pg_database_url, pool_pre_ping=True)

    def _count_rows() -> int:
        """Return the row count for our synthetic CIK (bounded query)."""
        with engine.connect() as conn:
            return (
                conn.execute(
                    text("SELECT COUNT(*) FROM facts WHERE cik = :cik LIMIT 1"),
                    {"cik": test_cik},
                ).scalar()
                or 0
            )

    try:
        # First ingest — should write 2 rows (one per entry in the fixture).
        # RETURNING-based counting: load_facts returns the accurate insert count
        # (psycopg3's rowcount is -1 for bulk inserts).
        inserted_first = load_facts(test_cik, test_ticker, facts_dict, database_url=pg_database_url)
        count_after_first = _count_rows()

        assert count_after_first == 2, (
            f"Expected 2 rows in DB after first call, got {count_after_first}"
        )
        assert inserted_first == 2, (
            f"Expected load_facts to return 2 on first ingest, got {inserted_first}"
        )

        # Second ingest with identical payload — must be a no-op.
        # load_facts must return 0 (not negative) when all rows already exist.
        inserted_second = load_facts(
            test_cik, test_ticker, facts_dict, database_url=pg_database_url
        )
        count_after_second = _count_rows()

        assert count_after_second == count_after_first, (
            f"Row count changed after duplicate ingest (idempotency violated): "
            f"{count_after_first} -> {count_after_second}"
        )
        assert inserted_second == 0, (
            f"Expected load_facts to return 0 on re-ingest, got {inserted_second}"
        )

    finally:
        # Clean up test rows so the table stays tidy
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM facts WHERE cik = :cik"),
                {"cik": test_cik},
            )


@pytest.mark.integration
def test_load_facts_keeps_quarter_and_year_to_date_and_updates_changes(
    facts_database_url: str,
) -> None:
    """A 10-Q's durations coexist; unchanged data is a no-op and corrections update."""
    pg_database_url = facts_database_url
    test_cik = f"TEST{uuid.uuid4().hex[:6].upper()}"
    test_ticker = "TESTPER"
    accession = "TEST-10Q-ACCESSION"

    def payload(quarter_frame: str, duplicate_quarter: bool = False) -> dict:
        quarter = {
            "start": "2023-07-01",
            "end": "2023-09-30",
            "val": 25,
            "accn": accession,
            "fy": 2023,
            "fp": "Q3",
            "form": "10-Q",
            "filed": "2023-11-03",
            "frame": quarter_frame,
        }
        entries = [
            quarter,
            {
                **quarter,
                "start": "2023-01-01",
                "val": 75,
                "frame": "CY2023YTD",
            },
        ]
        if duplicate_quarter:
            entries.append({**quarter, "frame": "CY2023Q3-CORRECTED"})
        return {
            "facts": {
                "us-gaap": {
                    "NetIncomeLoss": {"units": {"USD": entries}}
                }
            }
        }

    engine = create_engine(pg_database_url, pool_pre_ping=True)
    try:
        inserted = load_facts(
            test_cik, test_ticker, payload("CY2023Q3", duplicate_quarter=True),
            database_url=pg_database_url,
        )
        assert inserted == 2

        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT start_date, frame FROM facts "
                    "WHERE cik = :cik ORDER BY start_date"
                ),
                {"cik": test_cik},
            ).all()
        assert rows == [("2023-01-01", "CY2023YTD"), ("2023-07-01", "CY2023Q3-CORRECTED")]

        unchanged = load_facts(
            test_cik, test_ticker, payload("CY2023Q3-CORRECTED"),
            database_url=pg_database_url,
        )
        assert unchanged == 0

        changed = load_facts(
            test_cik, test_ticker, payload("CY2023Q3-RESTATED"),
            database_url=pg_database_url,
        )
        assert changed == 1
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT start_date, frame FROM facts "
                    "WHERE cik = :cik ORDER BY start_date"
                ),
                {"cik": test_cik},
            ).all()
        assert rows == [("2023-01-01", "CY2023YTD"), ("2023-07-01", "CY2023Q3-RESTATED")]
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM facts WHERE cik = :cik"), {"cik": test_cik})
        engine.dispose()
