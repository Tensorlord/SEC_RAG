from __future__ import annotations

import asyncio

import pytest

from sec_rag.pipeline.operation_lifecycle import (
    ExpiredOperation,
    InvalidOperationRequest,
    OperationLifecycle,
)
from sec_rag.pipeline.state_stores import MemoryStateStores


def test_operation_deadline_pauses_only_for_choice_and_resumes_with_injected_clock():
    async def exercise():
        now = [100.0]
        stores = MemoryStateStores()
        lifecycle = OperationLifecycle(stores, stores, 30, clock=lambda: now[0])
        operation_id, deadline = await lifecycle.begin(
            {"company": "ALPHA", "period": "FY2025", "form": "10-K"},
            {"status": "ok", "bundles": [{"accessions": ["0000000001-25-000001"]}]},
        )
        assert deadline == 130.0
        operation, state, _ = await lifecycle.validate("catalog refresh", {
            "operation_id": operation_id, "company": "ALPHA",
        })
        paused_deadline = await lifecycle.finish(
            operation, state, {"status": "needs_user_choice", "candidates": []},
            operation_id=operation_id, command="catalog refresh", request={"company": "ALPHA"},
        )
        now[0] = 160.0
        operation, state, resumed_deadline = await lifecycle.validate("filings search", {
            "operation_id": operation_id, "company": "ALPHA", "period": "FY2025", "form": "10-K",
        })
        assert paused_deadline == 130.0
        assert resumed_deadline == 190.0
        assert operation["paused_at"] is None
        return stores, lifecycle, operation_id, operation, state

    stores, lifecycle, operation_id, operation, state = asyncio.run(exercise())
    assert stores.operations[operation_id]["deadline_at"] == 190.0


def test_invalid_operation_request_leaves_persisted_state_unchanged():
    async def exercise():
        now = [10.0]
        stores = MemoryStateStores()
        lifecycle = OperationLifecycle(stores, stores, 20, clock=lambda: now[0])
        operation_id, _ = await lifecycle.begin(
            {"company": "ALPHA", "period": "FY2025", "form": "10-K"},
            {"status": "ok", "bundles": [{"accessions": ["0000000001-25-000001"]}]},
        )
        before_operation = await stores.get_operation(operation_id)
        before_selection = await stores.get(operation_id)
        with pytest.raises(InvalidOperationRequest):
            await lifecycle.validate("filings search", {
                "operation_id": operation_id, "company": "ALPHA", "period": "FY2024", "form": "10-K",
            })
        assert await stores.get_operation(operation_id) == before_operation
        assert await stores.get(operation_id) == before_selection
        with pytest.raises(InvalidOperationRequest):
            await lifecycle.validate("filings index", {
                "operation_id": operation_id, "accessions": ["0000000002-25-000001"],
            })
        with pytest.raises(InvalidOperationRequest):
            await lifecycle.validate("jobs status", {
                "operation_id": operation_id, "job_id": "00000000-0000-0000-0000-000000000001",
            })
        assert await stores.get_operation(operation_id) == before_operation
        assert await stores.get(operation_id) == before_selection
        with pytest.raises(InvalidOperationRequest):
            await lifecycle.validate("jobs status", {"operation_id": "unknown"})

    asyncio.run(exercise())


def test_expired_operation_returns_timeout_without_mutating_the_record():
    async def exercise():
        now = [1.0]
        stores = MemoryStateStores()
        lifecycle = OperationLifecycle(stores, stores, 2, clock=lambda: now[0])
        operation_id, _ = await lifecycle.begin(
            {"company": "ALPHA", "period": "FY2025"}, {"status": "ok"}
        )
        before = await stores.get_operation(operation_id)
        now[0] = 3.0
        with pytest.raises(ExpiredOperation):
            await lifecycle.validate("filings index", {
                "operation_id": operation_id, "accessions": ["0000000001-25-000001"],
            })
        assert await stores.get_operation(operation_id) == before

    asyncio.run(exercise())


def test_company_choice_requires_returned_zero_padded_candidate_and_rejects_original_afterward():
    async def exercise():
        now = [50.0]
        stores = MemoryStateStores()
        lifecycle = OperationLifecycle(stores, stores, 20, clock=lambda: now[0])
        operation_id, _ = await lifecycle.begin(
            {"company": "ALPHA SYSTEMS", "period": "FY2025", "form": None},
            {"status": "needs_user_choice", "candidates": [{"cik": "0000000001"}]},
        )
        op, state, _ = await lifecycle.validate("filings search", {
            "operation_id": operation_id, "company": "0000000001", "period": "FY2025",
        })
        await lifecycle.finish(op, state, {"status": "ok", "bundles": []},
                               operation_id=operation_id, command="filings search",
                               request={"company": "0000000001", "period": "FY2025"})
        with pytest.raises(InvalidOperationRequest):
            await lifecycle.validate("filings search", {
                "operation_id": operation_id, "company": "ALPHA SYSTEMS", "period": "FY2025",
            })
        with pytest.raises(InvalidOperationRequest):
            await lifecycle.validate("filings search", {
                "operation_id": operation_id, "company": "1", "period": "FY2025",
            })

    asyncio.run(exercise())


def test_refresh_company_choice_pauses_then_resumes_the_same_operation():
    async def exercise():
        now = [200.0]
        stores = MemoryStateStores()
        lifecycle = OperationLifecycle(stores, stores, 25, clock=lambda: now[0])
        operation_id, deadline = await lifecycle.begin(
            {"company": "ALPHA SYSTEMS", "period": "FY2025", "form": None},
            {"status": "refresh_required"},
        )
        op, state, _ = await lifecycle.validate("catalog refresh", {
            "operation_id": operation_id, "company": "ALPHA SYSTEMS",
        })
        await lifecycle.finish(
            op, state, {"status": "needs_user_choice", "reason": "ambiguous_company",
                        "candidates": [{"cik": "0000000001"}]},
            operation_id=operation_id, command="catalog refresh",
            request={"company": "ALPHA SYSTEMS"},
        )
        now[0] = 240.0
        op, state, resumed_deadline = await lifecycle.validate("filings search", {
            "operation_id": operation_id, "company": "0000000001", "period": "FY2025",
        })
        assert resumed_deadline == deadline + 40
        await lifecycle.finish(
            op, state, {"status": "refresh_required", "bundles": []},
            operation_id=operation_id, command="filings search",
            request={"company": "0000000001", "period": "FY2025"},
        )
        before = await stores.get_operation(operation_id)
        with pytest.raises(InvalidOperationRequest):
            await lifecycle.validate("catalog refresh", {
                "operation_id": operation_id, "company": "ALPHA SYSTEMS",
            })
        assert await stores.get_operation(operation_id) == before

    asyncio.run(exercise())
