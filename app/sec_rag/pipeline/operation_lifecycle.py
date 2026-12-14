"""Persist and validate the selectors and deadline shared by one filing operation."""

from __future__ import annotations

import time
from typing import Any


class InvalidOperationRequest(ValueError):
    """A request is inconsistent with its persisted operation."""


class ExpiredOperation(TimeoutError):
    """The persisted operation budget is exhausted."""


class OperationLifecycle:
    """Coordinate operation and selection stores without keeping process-local state."""

    def __init__(self, operations, selections, timeout_seconds: float, *, clock=time.time):
        self.operations = operations
        self.selections = selections
        self.timeout_seconds = timeout_seconds
        # Epoch seconds: created_at, deadline_at and paused_at outlive the process.
        self.clock = clock

    async def begin(self, request: dict[str, Any], result: dict[str, Any]) -> tuple[str, float]:
        now = self.clock()
        operation_id = str(__import__("uuid").uuid4())
        deadline = now + self.timeout_seconds
        paused = result.get("status") == "needs_user_choice"
        await self.operations.create({
            "operation_id": operation_id, "created_at": now, "deadline_at": deadline,
            "status": "paused" if paused else "active", "paused_at": now if paused else None,
            "completed_at": None,
        })
        await self._save(operation_id, {
            "company": request["company"], "period": request.get("period"),
            "form": request.get("form"), "chosen_cik": None,
            "candidates": result.get("candidates", []),
            "bundles": [list(bundle.get("accessions", [])) for bundle in result.get("bundles", [])],
        })
        return operation_id, deadline

    async def is_paused(self, operation_id: str) -> bool:
        """Whether the operation waits for a user choice (validate resumes it)."""
        operation = await self.operations.get_operation(operation_id)
        return operation is not None and operation.get("paused_at") is not None

    async def validate(self, command: str, request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], float]:
        operation_id = request.get("operation_id")
        operation = await self.operations.get_operation(operation_id) if operation_id else None
        if operation is None:
            raise InvalidOperationRequest("Unknown or missing operation_id")
        metadata = await self.selections.get(operation_id)
        if metadata is None:
            raise InvalidOperationRequest("Operation state is inconsistent")
        state = metadata.get("operation")
        if state is None:
            bundles = metadata.get("bundles", [])
            state = bundles[0].get("operation") if bundles and isinstance(bundles[0], dict) else None
        if not isinstance(state, dict):
            raise InvalidOperationRequest("Operation state is inconsistent")
        now = self.clock()
        recorded_job_status = (command == "jobs status"
                               and request.get("job_id") in state.get("job_ids", []))
        if (operation["paused_at"] is None and operation["deadline_at"] <= now
                and not recorded_job_status):
            raise ExpiredOperation

        chosen = state.get("chosen_cik")
        if command in {"filings search", "catalog refresh"}:
            company = request["company"]
            candidates = state.get("candidates", [])
            if candidates and company != state.get("company"):
                if not (company.isdigit() and len(company) == 10
                        and company in {item.get("cik") for item in candidates}):
                    raise InvalidOperationRequest("Company is not a returned candidate")
                chosen = company
                state["chosen_cik"] = company
            if chosen:
                if company != chosen:
                    raise InvalidOperationRequest("Company must be the selected CIK")
            elif company != state.get("company"):
                raise InvalidOperationRequest("Company cannot change during an operation")
            if command == "catalog refresh":
                for selector in ("period", "form"):
                    if selector in request and request[selector] != state.get(selector):
                        raise InvalidOperationRequest(f"{selector} cannot change during an operation")
            if command == "filings search" and (
                    request.get("period") != state.get("period")
                    or request.get("form") != state.get("form")):
                raise InvalidOperationRequest("Period and form cannot change during an operation")
        if command in {"filings index", "evidence search"}:
            # A returned bundle, or the original filing of a multi-filing bundle alone: the
            # application decides whether the host may narrow the bundle to its original.
            accessions = request["accessions"]
            if not any(accessions == bundle or (len(bundle) > 1 and accessions == bundle[:1])
                       for bundle in state.get("bundles", [])):
                raise InvalidOperationRequest("Accessions do not match a returned bundle")
        if command == "jobs status" and request["job_id"] not in state.get("job_ids", []):
            raise InvalidOperationRequest("job_id does not belong to this operation")
        if operation.get("paused_at") is not None:
            elapsed = max(0, now - operation["paused_at"])
            operation["deadline_at"] += elapsed
            operation["paused_at"] = None
            operation["status"] = "active"
            await self.operations.update_operation(operation)
        return operation, state, operation["deadline_at"]

    async def finish(self, operation: dict[str, Any], state: dict[str, Any], result: dict[str, Any], *,
                     operation_id: str, command: str, request: dict[str, Any]) -> float:
        now = self.clock()
        status = result.get("status")
        if status == "needs_user_choice":
            operation["paused_at"] = now
            operation["status"] = "paused"
        elif status in {"ready", "failed", "evidence_absent", "ok"} and command in {
                "evidence search", "filings index", "jobs status"}:
            operation["completed_at"] = now
            operation["status"] = "complete"
        if command == "filings search":
            if state.get("chosen_cik"):
                state["company"] = state["chosen_cik"]
            state["candidates"] = result.get("candidates", state.get("candidates", []))
            state["bundles"] = [list(bundle.get("accessions", [])) for bundle in result.get("bundles", [])]
            # Offers and confirmations belong to the bundles they were made for.
            state.pop("original_offer", None)
            state.pop("original_scope", None)
        if command == "catalog refresh" and result.get("status") == "needs_user_choice":
            state["candidates"] = result.get("candidates", [])
        if command == "filings index":
            state["accessions"] = request["accessions"]
            state["job_ids"] = [job["job_id"] for job in result.get("jobs", [])]
        await self.operations.update_operation(operation)
        await self._save(operation_id, state)
        return operation["deadline_at"]

    async def _save(self, operation_id: str, state: dict[str, Any]) -> None:
        await self.selections.save({
            "id": operation_id, "cik": state.get("chosen_cik") or "0000000000",
            "revision": "operation", "created": self.clock(), "recency": False,
            "selectable": False, "bundles": [{"operation": state}], "operation": state,
        })
