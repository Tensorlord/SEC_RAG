from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sec_rag.pipeline import facts_refresh_service, http_service, runtime, worker_service
from sec_rag.pipeline.service_runtime import loop_factory_for, run_service


class AcloseOnlyHttp:
    """Matches the shared SEC client, which exposes aclose() and no close()."""

    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class Engine:
    def __init__(self) -> None:
        self.disposed = False

    async def dispose(self) -> None:
        self.disposed = True


def _application(http: AcloseOnlyHttp, engine: Engine) -> SimpleNamespace:
    return SimpleNamespace(
        _runtime_resources=(engine, http, object(), object(), object()),
        pipeline=object(),
    )


def _sec_access(http: AcloseOnlyHttp, engine: Engine) -> runtime.SecAccess:
    return runtime.SecAccess(
        http=http, database_url="postgresql://example/db", resources=(engine, http, object()),
    )


def test_facts_refresh_entry_point_exits_cleanly_and_closes_resources(monkeypatch) -> None:
    http, engine, calls = AcloseOnlyHttp(), Engine(), []

    async def fake_refresh(client, **kwargs):
        calls.append((client, kwargs))
        return {}

    monkeypatch.setattr(runtime, "create_sec_access", lambda config: _sec_access(http, engine))
    monkeypatch.setattr(facts_refresh_service, "run_refresh", fake_refresh)

    facts_refresh_service.main()

    assert calls == [(http, {"database_url": "postgresql://example/db"})]
    assert http.closed and engine.disposed


def test_facts_refresh_entry_point_closes_resources_when_refresh_fails(monkeypatch) -> None:
    http, engine = AcloseOnlyHttp(), Engine()

    async def failing_refresh(client, **kwargs):
        raise RuntimeError("refresh failed")

    monkeypatch.setattr(runtime, "create_sec_access", lambda config: _sec_access(http, engine))
    monkeypatch.setattr(facts_refresh_service, "run_refresh", failing_refresh)

    with pytest.raises(RuntimeError, match="refresh failed"):
        facts_refresh_service.main()
    assert http.closed and engine.disposed


def test_facts_of_named_companies_are_loaded_and_their_row_counts_printed(
    monkeypatch, capsys
) -> None:
    http, engine, calls = AcloseOnlyHttp(), Engine(), []

    async def fake_load(client, ciks, **kwargs):
        calls.append((client, list(ciks), kwargs))
        return {"0000000001": 12, "0000000002": 0}

    monkeypatch.setattr(runtime, "create_sec_access", lambda config: _sec_access(http, engine))
    monkeypatch.setattr(facts_refresh_service, "run_load", fake_load)

    facts_refresh_service.load_companies(["0000000001", "0000000002"])

    assert calls == [
        (http, ["0000000001", "0000000002"], {"database_url": "postgresql://example/db"})
    ]
    assert json.loads(capsys.readouterr().out) == {"0000000001": 12, "0000000002": 0}
    assert http.closed and engine.disposed


def test_worker_entry_point_closes_http_client_with_its_own_method(monkeypatch) -> None:
    http, engine = AcloseOnlyHttp(), Engine()

    async def stop_immediately(pipeline, stop, **kwargs):
        return None

    monkeypatch.setattr(runtime, "create_application", lambda config: _application(http, engine))
    monkeypatch.setattr(worker_service, "run_worker", stop_immediately)

    worker_service.main()

    assert http.closed and engine.disposed


def _stub_http_service(monkeypatch, http, engine, serve):
    application = _application(http, engine)
    application.index = SimpleNamespace()
    application.embedder = SimpleNamespace(dimensions=2)
    monkeypatch.setattr(runtime, "create_application", lambda config: application)
    monkeypatch.setattr(
        http_service, "load_http_config",
        lambda path: SimpleNamespace(listen_host="127.0.0.1", listen_port=1),
    )
    monkeypatch.setattr(http_service, "HttpTransport", lambda app, config: object())
    monkeypatch.setattr(http_service, "serve_http", serve)


def test_http_entry_point_serves_on_the_platform_loop_and_closes_resources(monkeypatch) -> None:
    http, engine, seen = AcloseOnlyHttp(), Engine(), []

    async def serve(transport, host, port):
        seen.append((asyncio.get_running_loop(), host, port))

    _stub_http_service(monkeypatch, http, engine, serve)

    assert http_service.main() == 0

    assert [(host, port) for _, host, port in seen] == [("127.0.0.1", 1)]
    if sys.platform == "win32":
        assert isinstance(seen[0][0], asyncio.SelectorEventLoop)
    assert http.closed and engine.disposed


def test_http_entry_point_closes_resources_when_serving_fails(monkeypatch) -> None:
    http, engine = AcloseOnlyHttp(), Engine()

    async def serve(transport, host, port):
        raise RuntimeError("listener failed")

    _stub_http_service(monkeypatch, http, engine, serve)

    assert http_service.main() == 4
    assert http.closed and engine.disposed


def test_loop_factory_is_selector_loop_on_windows_only() -> None:
    assert loop_factory_for("win32") is asyncio.SelectorEventLoop
    assert loop_factory_for("linux") is None
    assert loop_factory_for("darwin") is None


@pytest.mark.parametrize("entry", [facts_refresh_service, worker_service])
def test_entry_points_run_on_the_platform_loop(monkeypatch, entry) -> None:
    seen = []

    async def probe(*args, **kwargs):
        seen.append(asyncio.get_running_loop())

    monkeypatch.setattr(entry, "_run" if entry is facts_refresh_service else "_serve", probe)

    entry.main()

    assert len(seen) == 1
    if sys.platform == "win32":
        assert isinstance(seen[0], asyncio.SelectorEventLoop)
    assert run_service(asyncio.sleep(0, "done")) == "done"


class FailingPipeline:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    async def run_once(self, worker_id: str):
        outcome = self.outcomes[min(self.calls, len(self.outcomes) - 1)]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_worker_backs_off_between_failures_and_resets_after_success(monkeypatch) -> None:
    delays: list[float] = []
    outcomes = [RuntimeError("db down")] * 3 + [object()] + [RuntimeError("db down")]
    pipeline = FailingPipeline(outcomes)

    async def fake_wait(stop: asyncio.Event, seconds: float) -> None:
        delays.append(seconds)
        if pipeline.calls >= len(outcomes):
            stop.set()

    monkeypatch.setattr(worker_service, "_wait_or_stop", fake_wait)

    asyncio.run(worker_service.run_worker(pipeline, asyncio.Event()))

    # Three failures grow the delay, a success resets it, the next failure starts over.
    assert delays == [1.0, 2.0, 4.0, 1.0]


def test_worker_backoff_is_bounded(monkeypatch) -> None:
    delays: list[float] = []
    pipeline = FailingPipeline([RuntimeError("db down")])

    async def fake_wait(stop: asyncio.Event, seconds: float) -> None:
        delays.append(seconds)
        if len(delays) >= 12:
            stop.set()

    monkeypatch.setattr(worker_service, "_wait_or_stop", fake_wait)

    asyncio.run(worker_service.run_worker(pipeline, asyncio.Event()))

    assert max(delays) == 60.0
    assert delays[:7] == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0]


def test_worker_stops_promptly_while_waiting_after_a_failure(monkeypatch) -> None:
    monkeypatch.setattr(worker_service, "_FAILURE_BACKOFF_INITIAL_SECONDS", 3600.0)
    pipeline = FailingPipeline([RuntimeError("db down")])

    async def exercise() -> int:
        stop = asyncio.Event()
        service = asyncio.create_task(worker_service.run_worker(pipeline, stop))
        for _ in range(100):
            if pipeline.calls:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # the worker is now inside its backoff wait
        stop.set()
        await asyncio.wait_for(service, timeout=1)
        return pipeline.calls

    assert asyncio.run(exercise()) == 1


def test_service_entrypoints_import_without_local_model_packages() -> None:
    """Optional local model dependencies stay out of hosted service startup."""
    app_dir = Path(__file__).parents[1]
    probe = """
import importlib.abc
import sys

class BlockLocalModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ModuleNotFoundError('torch unavailable')
        if fullname == 'sentence_transformers' or fullname.startswith('sentence_transformers.'):
            raise ModuleNotFoundError('sentence_transformers unavailable')

sys.meta_path.insert(0, BlockLocalModels())
for module in (
    'sec_rag.pipeline.transports',
    'sec_rag.pipeline.worker_service',
    'sec_rag.pipeline.facts_refresh_service',
):
    __import__(module)
"""
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=app_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
