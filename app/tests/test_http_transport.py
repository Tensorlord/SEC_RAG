from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import os
import re
import secrets
import stat
import time
from dataclasses import fields
from pathlib import Path

import httpx
import pytest

from sec_rag.pipeline.application import ConfigurationError
from sec_rag.pipeline.caller_admin import main as caller_admin_main
from sec_rag.pipeline.http_transport import (
    CallerRegistry,
    HttpConfig,
    HttpTransport,
    load_http_config,
    serve_http,
)

CONFIG_PATH = Path(__file__).parents[1] / "config" / "on_demand.v1.json"


class Clock:
    def __init__(self, now=1_800_000_000):
        self.now = now

    def __call__(self):
        return self.now


class Application:
    async def execute(self, command, request, context):
        return {
            "version": 1,
            "status": "ok",
            "body": {"command": command, "caller": context.caller},
            "error_class": None,
        }


class ContextRecordingApplication(Application):
    """Answers like ``Application`` and keeps the context of every request."""

    def __init__(self):
        self.contexts = []

    async def execute(self, command, request, context):
        self.contexts.append(context)
        return await super().execute(command, request, context)


# The request id the service gives every request: 32 lowercase hex digits.
REQUEST_ID_GRAMMAR = re.compile(r"[0-9a-f]{32}")


class LeakingApplication:
    async def execute(self, *_args):
        raise RuntimeError("secret-token X:\\private\\path stack trace")


def limits(*, read_minute=100, read_day=1000, index_minute=20, index_day=200):
    return {
        "read": {"per_minute": read_minute, "per_day": read_day},
        "filings_index": {"per_minute": index_minute, "per_day": index_day},
    }


def global_limits(*, read_minute=1000, read_day=10000, index_minute=200, index_day=2000):
    return limits(read_minute=read_minute, read_day=read_day,
                  index_minute=index_minute, index_day=index_day)


def write_registry(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "callers": entries}), encoding="utf-8")


def registry_entry(token, caller="caller-a", caller_limits=None):
    return {
        "token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
        "caller": caller,
        "limits": caller_limits or limits(),
    }


def make_config(registry_path, *, max_bytes=65536, deadline=1, global_rate_limits=None):
    return HttpConfig(
        8080, max_bytes, deadline, registry_path,
        global_rate_limits or global_limits(),
    )


def make_transport(tmp_path, *, app=None, token=None, caller_limits=None,
                   global_rate_limits=None, clock=time.time, max_bytes=65536, deadline=1):
    token = token or secrets.token_urlsafe(32)
    registry_path = tmp_path / "callers.json"
    write_registry(registry_path, [registry_entry(token, caller_limits=caller_limits)])
    transport = HttpTransport(
        app or Application(),
        make_config(registry_path, max_bytes=max_bytes, deadline=deadline,
                    global_rate_limits=global_rate_limits),
        clock=clock,
    )
    return transport, token, registry_path


async def request(transport, method="POST", path="/v2/facts/search", *, token=None,
                  content=b'{"company":"X","concept":"Revenues"}'):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=transport), base_url="http://pipeline.test"
    ) as client:
        headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
        return await client.request(method, path, content=content, headers=headers)


def config_file(tmp_path, mutate=None):
    document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    document["http"]["caller_registry_path"] = str(tmp_path / "registry.json")
    if mutate:
        mutate(document)
    path = tmp_path / "operator-config.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_health_endpoint_is_unauthenticated_and_exposes_only_liveness(tmp_path):
    transport, _token, _path = make_transport(tmp_path)
    response = asyncio.run(request(transport, "GET", "/healthz"))

    assert response.status_code == 200
    assert response.json() == {
        "version": 1, "status": "ok", "body": {"live": True}, "error_class": None,
    }


LISTEN_WAIT_SECONDS = 10.0


async def wait_until_listening(host, port, server_task):
    """Return once ``host:port`` accepts a connection; the server task binds asynchronously."""
    deadline = time.monotonic() + LISTEN_WAIT_SECONDS
    while True:
        if server_task.done():
            server_task.result()
            raise AssertionError("server task ended before listening")
        try:
            _reader, writer = await asyncio.open_connection(host, port)
        except OSError:
            if time.monotonic() > deadline:
                raise
            await asyncio.sleep(0.01)
            continue
        writer.close()
        with contextlib.suppress(OSError):
            await writer.wait_closed()
        return


def test_configured_asyncio_listener_serves_httpx_requests(tmp_path):
    async def exercise():
        probe = await asyncio.start_server(lambda _reader, _writer: None, "127.0.0.1", 0)
        port = probe.sockets[0].getsockname()[1]
        probe.close()
        await probe.wait_closed()
        transport, token, _path = make_transport(tmp_path)
        server = asyncio.create_task(serve_http(transport, "127.0.0.1", port))
        try:
            await wait_until_listening("127.0.0.1", port, server)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                response = await client.post(
                    "/v2/facts/search",
                    json={"company": "X", "concept": "Revenues"},
                    headers={"Authorization": f"Bearer {token}"},
                )
            assert response.status_code == 200
            assert response.json()["body"]["caller"] == "caller-a"
        finally:
            server.cancel()
            with pytest.raises(asyncio.CancelledError):
                await server

    asyncio.run(exercise())


COMMAND_ROUTES = {
    "filings search": "filings/search",
    "catalog refresh": "catalog/refresh",
    "filings index": "filings/index",
    "jobs status": "jobs/status",
    "evidence search": "evidence/search",
    "facts search": "facts/search",
    "companies search": "companies/search",
}
# Request contract version 2: the answer to a request declared for any other version.
VERSION_REFUSAL = {
    "version": 1,
    "status": "invalid_request",
    "body": {"message": "This service accepts request contract version 2 only. "
                        "Update the sec-rag client to 0.3.0 or later."},
    "error_class": "invalid_request",
}


@pytest.mark.parametrize(("command", "route"), COMMAND_ROUTES.items())
def test_each_command_is_served_at_its_route_of_contract_version_2(tmp_path, command, route):
    transport, token, _path = make_transport(tmp_path)
    response = asyncio.run(request(transport, path=f"/v2/{route}", token=token))

    assert response.status_code == 200
    assert response.json()["body"] == {"command": command, "caller": "caller-a"}


class RecordingApplication(Application):
    def __init__(self):
        self.calls = []

    async def execute(self, command, request, context):
        self.calls.append(command)
        return await super().execute(command, request, context)


@pytest.mark.parametrize("route", COMMAND_ROUTES.values())
@pytest.mark.parametrize("version", ["1", "3", "10"])
@pytest.mark.parametrize("token", [None, "valid"], ids=["no token", "valid token"])
def test_a_request_for_another_contract_version_is_refused_with_the_supported_one(
    tmp_path, route, version, token
):
    application = RecordingApplication()
    transport, valid_token, _path = make_transport(tmp_path, app=application)
    response = asyncio.run(request(
        transport, path=f"/v{version}/{route}", token=valid_token if token else None,
        content=b'{"company":"X","period":"FY2024","question":"revenue"}',
    ))

    assert response.status_code == 400
    assert response.json() == VERSION_REFUSAL
    assert application.calls == []


@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/v1/facts/unknown"), ("POST", "/v1/facts"), ("POST", "/facts/search"),
     ("POST", "/vx/facts/search"), ("GET", "/v1/facts/search"), ("GET", "/v2/facts/search")],
)
def test_a_path_that_names_no_command_is_still_an_unknown_route(tmp_path, method, path):
    transport, token, _path = make_transport(tmp_path)
    response = asyncio.run(request(transport, method, path, token=token))

    assert response.status_code == 400
    assert response.json()["body"] == {
        "message": "Only configured HTTP command routes are supported."
    }


@pytest.mark.parametrize("token", [None, "wrong-token"])
def test_missing_and_wrong_bearer_tokens_are_rejected(tmp_path, token):
    transport, _good_token, _path = make_transport(tmp_path)
    response = asyncio.run(request(transport, token=token))

    assert response.status_code == 401
    assert response.json()["error_class"] == "authentication_error"


def test_registry_revocation_takes_effect_without_restarting_transport(tmp_path):
    transport, token, registry_path = make_transport(tmp_path)
    first = asyncio.run(request(transport, token=token))
    assert first.status_code == 200

    write_registry(registry_path, [])
    revoked = asyncio.run(request(transport, token=token))
    assert revoked.status_code == 401


def test_request_size_limit_returns_safe_invalid_request(tmp_path):
    transport, token, _path = make_transport(tmp_path, max_bytes=8)
    response = asyncio.run(request(transport, token=token, content=b"x" * 9))

    assert response.status_code == 400
    assert response.json()["error_class"] == "invalid_request"


@pytest.mark.parametrize("period,limit,advance", [
    ("minute", 1, 60),
    ("day", 1, 86400),
])
def test_caller_minute_and_day_limits_use_injected_clock(tmp_path, period, limit, advance):
    clock = Clock()
    caller_limits = limits(
        read_minute=limit if period == "minute" else 100,
        read_day=limit if period == "day" else 100,
    )
    transport, token, _path = make_transport(
        tmp_path, caller_limits=caller_limits, clock=clock
    )

    first = asyncio.run(request(transport, token=token))
    blocked = asyncio.run(request(transport, token=token))
    clock.now += advance
    next_window = asyncio.run(request(transport, token=token))

    assert first.status_code == 200
    assert blocked.status_code == 429
    assert blocked.json()["error_class"] == "rate_limited"
    assert next_window.status_code == 200


def test_global_ceiling_and_command_classes_are_independent(tmp_path):
    token = secrets.token_urlsafe(32)
    index_limits = limits(index_minute=1)
    registry_path = tmp_path / "callers.json"
    write_registry(registry_path, [
        registry_entry(token, "caller-a", index_limits),
        registry_entry(secrets.token_urlsafe(32), "caller-b", index_limits),
    ])
    blocked_global = secrets.token_urlsafe(32)
    write_registry(registry_path, [
        registry_entry(token, "caller-a", index_limits),
        registry_entry(blocked_global, "caller-b", index_limits),
    ])
    # Recreate after the registry edit so the global test starts from one valid cache.
    clock = Clock()
    transport = HttpTransport(
        Application(),
        make_config(registry_path, global_rate_limits=global_limits(read_minute=1)),
        clock=clock,
    )
    first_read = asyncio.run(request(transport, token=token))
    second_read = asyncio.run(request(transport, token=blocked_global))
    index = asyncio.run(request(
        transport, path="/v2/filings/index", token=token, content=b'{"accessions":[]}'))
    index_again = asyncio.run(request(
        transport, path="/v2/filings/index", token=token, content=b'{"accessions":[]}'))

    assert first_read.status_code == 200
    assert second_read.status_code == 429
    assert index.status_code == 200
    assert index_again.status_code == 429


def test_request_deadline_is_enforced_and_business_timeout_keeps_http_200(tmp_path):
    class SlowApplication:
        async def execute(self, *_args):
            await asyncio.sleep(0.05)
            return Application

    transport, token, _path = make_transport(tmp_path, app=SlowApplication(), deadline=0.01)
    response = asyncio.run(request(transport, token=token))

    assert response.status_code == 200
    assert response.json()["status"] == "timeout"


def test_error_response_does_not_include_exception_secrets_paths_or_traceback(tmp_path):
    transport, token, _path = make_transport(tmp_path, app=LeakingApplication())
    response = asyncio.run(request(transport, token=token))
    body = response.text

    assert response.status_code == 500
    assert "secret-token" not in body
    assert "X:\\private" not in body
    assert "RuntimeError" not in body
    assert "Traceback" not in body


def test_each_answer_names_the_request_id_the_application_saw_in_its_context(tmp_path):
    application = ContextRecordingApplication()
    transport, token, _path = make_transport(tmp_path, app=application)

    async def two_requests():
        return [await request(transport, token=token) for _ in range(2)]

    first, second = asyncio.run(two_requests())

    ids = [first.headers["X-Request-Id"], second.headers["X-Request-Id"]]
    assert all(REQUEST_ID_GRAMMAR.fullmatch(value) for value in ids)
    assert ids[0] != ids[1]
    assert [context.request_id for context in application.contexts] == ids


def test_a_refused_request_still_names_its_request_id(tmp_path):
    transport, _token, _path = make_transport(tmp_path)

    response = asyncio.run(request(transport, token="wrong"))

    assert response.status_code == 401
    assert REQUEST_ID_GRAMMAR.fullmatch(response.headers["X-Request-Id"])


def test_the_listener_returns_the_request_id_it_gave_the_application(tmp_path):
    async def exercise():
        probe = await asyncio.start_server(lambda _reader, _writer: None, "127.0.0.1", 0)
        port = probe.sockets[0].getsockname()[1]
        probe.close()
        await probe.wait_closed()
        application = ContextRecordingApplication()
        transport, token, _path = make_transport(tmp_path, app=application)
        server = asyncio.create_task(serve_http(transport, "127.0.0.1", port))
        try:
            await wait_until_listening("127.0.0.1", port, server)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                response = await client.post(
                    "/v2/facts/search", json={"company": "X", "concept": "Revenues"},
                    headers={"Authorization": f"Bearer {token}"})
        finally:
            server.cancel()
            with pytest.raises(asyncio.CancelledError):
                await server
        return response, application.contexts

    response, contexts = asyncio.run(exercise())

    assert response.status_code == 200
    assert REQUEST_ID_GRAMMAR.fullmatch(response.headers["X-Request-Id"])
    assert [context.request_id for context in contexts] == [response.headers["X-Request-Id"]]


@pytest.mark.parametrize("key", [field.name for field in fields(HttpConfig)])
def test_http_configuration_requires_every_field(tmp_path, key):
    path = config_file(tmp_path, lambda document: document["http"].pop(key))

    with pytest.raises(ConfigurationError, match="HTTP transport configuration"):
        load_http_config(path)


@pytest.mark.parametrize("mutate", [
    lambda document: document["http"].update(listen_port=0),
    lambda document: document["http"].update(listen_port=True),
    lambda document: document["http"].update(listen_host="127.0.0.1"),
    lambda document: document["http"].update(unread_key=1),
])
def test_http_configuration_rejects_invalid_port_and_unread_keys(tmp_path, mutate):
    path = config_file(tmp_path, mutate)

    with pytest.raises(ConfigurationError, match="HTTP transport configuration"):
        load_http_config(path)


def test_http_configuration_requires_the_configuration_path():
    with pytest.raises(ConfigurationError, match="HTTP transport configuration"):
        load_http_config(None)


def test_bad_registry_is_rejected_without_exposing_its_path(tmp_path):
    config_path = config_file(tmp_path)
    config = load_http_config(config_path)
    config.caller_registry_path.write_text('{"schema_version":1,"callers":[{}]}', encoding="utf-8")

    with pytest.raises(ConfigurationError) as error:
        HttpTransport(Application(), config)

    assert str(config.caller_registry_path) not in str(error.value)


def test_admin_prints_token_once_and_stores_only_hash_then_can_revoke(tmp_path):
    config_path = config_file(tmp_path)
    stdout, stderr = io.StringIO(), io.StringIO()
    create_args = [
        "--config", str(config_path), "create", "--name", "demo",
        "--read-per-minute", "20", "--read-per-day", "300",
        "--filings-index-per-minute", "2", "--filings-index-per-day", "10",
    ]

    assert caller_admin_main(create_args, stdout=stdout, stderr=stderr) == 0
    token = stdout.getvalue().strip()
    registry_path = load_http_config(config_path).caller_registry_path
    raw = registry_path.read_text(encoding="utf-8")
    parsed = CallerRegistry(registry_path)

    assert token
    assert stdout.getvalue().count("\n") == 1
    if os.name == "posix":
        assert stat.S_IMODE(registry_path.stat().st_mode) == 0o600
    assert token not in raw
    assert hashlib.sha256(token.encode("ascii")).hexdigest() in raw
    assert parsed.authenticate(token).name == "demo"
    assert stderr.getvalue() == ""

    assert caller_admin_main(
        ["--config", str(config_path), "revoke", "--name", "demo"],
        stdout=stdout, stderr=stderr,
    ) == 0
    assert CallerRegistry(registry_path).authenticate(token) is None
