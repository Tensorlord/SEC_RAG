"""The local stack controller against a fake machine.

The fake records every command the controller issues. Only ``sec-rag-caller`` really runs (in
process), so the token and the registry are the ones the service's own code accepts.
"""

from __future__ import annotations

import http.server
import io
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from sec_rag import local_stack
from sec_rag.local_stack import (
    CommandResult,
    FilingToIndex,
    LocalHost,
    LocalStackSettings,
    StackError,
    running_local_stack,
)
from sec_rag.pipeline import caller_admin
from sec_rag.pipeline.http_transport import CallerRegistry, load_http_config
from sec_rag.secrets import load_secret_config

COMPOSE_PROJECT = "secrag-eval"
CALLER_NAME = "agent-eval"
REPOSITORY = Path(__file__).resolve().parents[2]
SECRETS = {
    "OPENAI_API_KEY": "openai-secret-value",
    "VOYAGE_API_KEY": "voyage-secret-value",
    "SEC_USER_AGENT": "Test Operator operator@example.test",
}
SETTINGS = LocalStackSettings.model_validate({
    "postgres_port": 41001, "qdrant_http_port": 41002, "qdrant_grpc_port": 41003,
    "http_port": 41004,
    "caller_limits": {
        "read": {"per_minute": 31, "per_day": 3100},
        "filings_index": {"per_minute": 7, "per_day": 700},
    },
})
CIK = "0000000001"
ACCESSION = "0000000001-24-000001"
AMENDMENT = "0000000001-24-000002"
FILING = FilingToIndex(company="0000000001", period="FY2024", form="10-K", accession=ACCESSION)
STARTUP = [
    "compose down", "compose up", "migrations", "start service", "start worker", "caller",
]
INDEXING = ["filings search", "filings index"]
FACTS = "load facts"  # once, after the filings of all companies are indexed
SHUTDOWN = ["stop worker", "stop service", "compose down"]


def envelope(status: str, **body) -> dict:
    return {"version": 1, "status": status, "body": body, "error_class": None}


def search_answer(status: str = "ok", accessions=(ACCESSION, AMENDMENT), cik: str = CIK) -> dict:
    bundles = [{"accessions": list(accessions)}]
    return envelope(status, operation_id="operation-1", cik=cik, bundles=bundles)


class FakeProcess:
    def __init__(self, host: FakeHost, name: str) -> None:
        self.host, self.name, self.exit_code, self.stopped = host, name, None, False

    def poll(self):
        return self.exit_code

    def stop(self) -> None:
        self.host.steps.append(f"stop {self.name}")
        self.stopped = True
        self.exit_code = 1
        self.host.fail_if_asked(f"stop {self.name}")


class FakeHost:
    """Answers every command; ``failures`` maps a step to what happens instead."""

    def __init__(self, failures: dict | None = None) -> None:
        self.failures = failures or {}
        self.steps: list[str] = []
        self.calls: list[dict] = []  # argv, env, stdin of every run and start
        self.processes: dict[str, FakeProcess] = {}
        self.busy_ports: set[int] = set()
        self.live = True
        self.now = 0.0
        # Envelopes by command; the last one of a list is repeated.
        self.answers = {
            "filings search": [search_answer()],
            "catalog refresh": [envelope("ok")],
            "filings index": [envelope("ready", jobs=[])],
            "jobs status": [envelope("ready")],
        }
        self.fact_rows = 25  # reported for every company whose facts are loaded
        self.on_step = lambda step: None

    @staticmethod
    def step_of(argv) -> str:
        if argv[:2] == ["docker", "compose"]:
            return "compose down" if "down" in argv else "compose up"
        if argv[1:3] == ["-m", "alembic"]:
            return "migrations"
        if argv[1:3] == ["-m", "sec_rag.pipeline.caller_admin"]:
            return "caller"
        if "cli_main" in argv[2]:
            return f"{argv[3]} {argv[4]}"
        if "facts_refresh_service" in argv[2]:
            return FACTS
        return "start service" if "http_service" in argv[2] else "start worker"

    def fail_if_asked(self, step: str):
        failure = self.failures.get(step)
        if isinstance(failure, BaseException):
            raise failure
        return failure

    def run(self, argv, *, env, cwd, timeout, stdin=None) -> CommandResult:
        step = self.step_of(argv)
        self.steps.append(step)
        self.calls.append({"step": step, "argv": argv, "env": dict(env), "stdin": stdin,
                           "cwd": cwd})
        self.on_step(step)
        failure = self.failures.get(step)
        if step == "compose down" and self.steps.count("compose down") == 1:
            failure = self.failures.get("pre-clean")
        if isinstance(failure, BaseException):
            raise failure
        if isinstance(failure, CommandResult):
            return failure
        if step == "caller":
            output, errors = io.StringIO(), io.StringIO()
            code = caller_admin.main(argv[3:], stdout=output, stderr=errors)
            return CommandResult(code, output.getvalue(), errors.getvalue())
        if step == FACTS:
            counts = {cik: self.fact_rows for cik in argv[3:]}
            return CommandResult(0, json.dumps(counts) + "\n", "")
        if step in self.answers:
            queue = self.answers[step]
            answer = queue.pop(0) if len(queue) > 1 else queue[0]
            return CommandResult(0, json.dumps(answer) + "\n", "")
        return CommandResult(0, f"{step} done\n", "")

    def start(self, argv, *, env, cwd, log_path):
        step = self.step_of(argv)
        self.steps.append(step)
        self.calls.append({"step": step, "argv": argv, "env": dict(env), "stdin": None, "cwd": cwd})
        self.on_step(step)
        self.fail_if_asked(step)
        name = step.removeprefix("start ")
        Path(log_path).write_text(f"{name} log\n", encoding="utf-8")
        process = self.processes[name] = FakeProcess(self, name)
        return process

    def port_is_free(self, port: int) -> bool:
        return port not in self.busy_ports

    def service_is_live(self, port: int) -> bool:
        assert port == SETTINGS.http_port
        return self.live

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def run_stack(host: FakeHost, work_dir: Path, *, filings=(FILING,), secrets=None, body=None,
              compose_project=COMPOSE_PROJECT, caller_name=CALLER_NAME, facts_companies=()):
    with running_local_stack(
        SETTINGS, compose_project=compose_project, caller_name=caller_name,
        secret_values=SECRETS if secrets is None else secrets, filings=filings,
        work_dir=work_dir, host=host, facts_companies=facts_companies,
    ) as stack:
        host.steps.append("sessions")
        if body is not None:
            body(stack)
    return stack


def leftover_files(work_dir: Path) -> set[str]:
    """Everything in the work directory outside ``logs``."""
    return {path.relative_to(work_dir).as_posix() for path in work_dir.rglob("*")
            if path.relative_to(work_dir).parts[0] != "logs"}


def assert_torn_down(host: FakeHost, work_dir: Path) -> None:
    assert all(process.stopped for process in host.processes.values())
    assert host.steps[-1] == "compose down"
    assert leftover_files(work_dir) == set()


# ---------------------------------------------------------------- order and results


def test_stack_is_started_provisioned_used_and_removed_in_order(tmp_path) -> None:
    host = FakeHost()

    run_stack(host, tmp_path / "stack")

    assert host.steps == [*STARTUP, *INDEXING, FACTS, "sessions", *SHUTDOWN]
    assert_torn_down(host, tmp_path / "stack")


def test_stack_gives_the_base_url_and_a_token_the_service_accepts(tmp_path) -> None:
    seen = {}

    def body(stack) -> None:
        seen["base_url"] = stack.base_url
        text = stack.token_file.read_text(encoding="utf-8")
        assert text.endswith("\n") and text.count("\n") == 1
        config = load_http_config(tmp_path / "stack" / "config" / "on_demand.v1.json")
        seen["caller"] = CallerRegistry(config.caller_registry_path).authenticate(text.strip())

    stack = run_stack(FakeHost(), tmp_path / "stack", body=body)

    assert seen["base_url"] == "http://127.0.0.1:41004"
    assert seen["caller"].name == CALLER_NAME
    assert seen["caller"].limits == {
        "read": {"per_minute": 31, "per_day": 3100},
        "filings_index": {"per_minute": 7, "per_day": 700},
    }
    assert not stack.token_file.exists()


def test_service_configuration_copy_is_outside_the_repository_and_holds_the_limits(
    tmp_path,
) -> None:
    host, work_dir = FakeHost(), tmp_path / "stack"

    def body(stack) -> None:
        copy = Path(host.calls[-1]["env"]["SEC_RAG_CONFIG"])
        assert copy.is_relative_to(work_dir) and not copy.is_relative_to(REPOSITORY)
        config = load_http_config(copy)
        assert config.listen_port == 41004
        assert config.global_limits == {
            "read": {"per_minute": 31, "per_day": 3100},
            "filings_index": {"per_minute": 7, "per_day": 700},
        }
        assert config.caller_registry_path == (work_dir / "data" / "callers.json").resolve()
        # The files the runtime reads next to the configuration are there.
        assert (copy.parent / "bulk" / "parsing.json").is_file()
        assert (copy.parent / "bulk" / "chunking.json").is_file()

    run_stack(host, work_dir, body=body)


def test_checked_in_service_configuration_is_not_changed(tmp_path) -> None:
    source = REPOSITORY / "app" / "config" / "on_demand.v1.json"
    before = source.read_bytes()

    run_stack(FakeHost(), tmp_path / "stack")

    assert source.read_bytes() == before


def test_a_secret_store_source_is_not_carried_into_the_copy(tmp_path, monkeypatch) -> None:
    """A store would replace the local DATABASE_URL of the processes with the stored one."""
    source = tmp_path / "service-config"
    (source / "bulk").mkdir(parents=True)
    checked_in = REPOSITORY / "app" / "config"
    for name in ("on_demand.v1.json", "bulk/parsing.json", "bulk/chunking.json"):
        (source / name).write_bytes((checked_in / name).read_bytes())
    secrets_config = json.loads((checked_in / "secrets.json").read_text(encoding="utf-8"))
    secrets_config.update(source="bitwarden", bitwarden_project_id="project-id",
                          bitwarden_access_token_file="C:/tokens/store-token.txt")
    (source / "secrets.json").write_text(json.dumps(secrets_config), encoding="utf-8")
    (source / "operator-notes.txt").write_text("not for the copy", encoding="utf-8")
    monkeypatch.setattr(local_stack, "_SERVICE_CONFIG_DIR", source)
    copied = {}

    def body(stack) -> None:
        config_dir = tmp_path / "stack" / "config"
        copied["secrets"] = load_secret_config(config_dir / "secrets.json")
        copied["files"] = {path.relative_to(config_dir).as_posix()
                           for path in config_dir.rglob("*") if path.is_file()}

    run_stack(FakeHost(), tmp_path / "stack", body=body)

    assert copied["secrets"]["source"] == "environment"
    assert copied["secrets"]["bitwarden_project_id"] == ""
    assert copied["secrets"]["bitwarden_access_token_file"] == ""
    assert copied["files"] == {
        "on_demand.v1.json", "secrets.json", "bulk/parsing.json", "bulk/chunking.json",
    }


def test_processes_reach_the_local_services_with_the_given_secrets(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://someone@db.invalid/production")
    monkeypatch.setenv("QDRANT_URL", "http://qdrant.invalid:6333")
    host = FakeHost()

    run_stack(host, tmp_path / "stack")

    compose = [call for call in host.calls if call["step"].startswith("compose")]
    password = compose[0]["env"]["SECRAG_DB_PASSWORD"]
    assert password and {call["env"]["SECRAG_DB_PASSWORD"] for call in compose} == {password}
    services = [call for call in host.calls if not call["step"].startswith("compose")]
    assert [call["step"] for call in services] == [*STARTUP[2:], *INDEXING, FACTS]
    for call in services:
        env = call["env"]
        assert env["DATABASE_URL"] == (
            f"postgresql+psycopg://sec_user:{password}@127.0.0.1:41001/sec_rag"
        )
        assert env["QDRANT_URL"] == "http://127.0.0.1:41002"
        assert {name: env[name] for name in SECRETS} == SECRETS
        assert call["cwd"] == REPOSITORY / "app"
        assert env["PYTHONPATH"] == str(REPOSITORY / "app")
    arguments = " ".join(part for call in host.calls for part in call["argv"])
    assert not any(value in arguments for value in (password, *SECRETS.values()))


def test_each_run_uses_a_new_database_password(tmp_path) -> None:
    first, second = FakeHost(), FakeHost()

    run_stack(first, tmp_path / "first")
    run_stack(second, tmp_path / "second")

    assert first.calls[0]["env"]["SECRAG_DB_PASSWORD"] != second.calls[0]["env"]["SECRAG_DB_PASSWORD"]


def test_only_the_evaluation_project_is_named_in_docker_commands(tmp_path) -> None:
    host, work_dir = FakeHost(), tmp_path / "stack"
    override = {}

    def body(stack) -> None:
        override["text"] = (work_dir / "compose.override.yml").read_text(encoding="utf-8")

    run_stack(host, work_dir, body=body)

    docker = [call["argv"] for call in host.calls if call["argv"][0] == "docker"]
    prefix = [
        "docker", "compose", "-p", COMPOSE_PROJECT, "-f", str(REPOSITORY / "docker-compose.yml"),
        "-f", str(work_dir.resolve() / "compose.override.yml"),
    ]
    assert docker == [
        [*prefix, "down", "-v", "--remove-orphans"],
        [*prefix, "up", "-d", "--wait"],
        [*prefix, "down", "-v", "--remove-orphans"],
    ]
    lines = [line.strip() for line in override["text"].splitlines()]
    assert [line for line in lines if line.startswith("container_name:")] == [
        f"container_name: {COMPOSE_PROJECT}-postgres", f"container_name: {COMPOSE_PROJECT}-qdrant",
    ]
    assert [line for line in lines if line.startswith("ports:")] == [
        'ports: !override ["127.0.0.1:41001:5432"]',
        'ports: !override ["127.0.0.1:41002:6333", "127.0.0.1:41003:6334"]',
    ]


def test_the_compose_project_and_the_caller_name_given_reach_the_commands_it_runs(tmp_path) -> None:
    host, work_dir = FakeHost(), tmp_path / "stack"
    seen = {}

    def body(stack) -> None:
        seen["override"] = (work_dir / "compose.override.yml").read_text(encoding="utf-8")
        config = load_http_config(work_dir / "config" / "on_demand.v1.json")
        token = stack.token_file.read_text(encoding="utf-8").strip()
        seen["caller"] = CallerRegistry(config.caller_registry_path).authenticate(token)

    run_stack(host, work_dir, body=body, compose_project="secrag-other", caller_name="other-caller")

    docker = [call["argv"] for call in host.calls if call["argv"][0] == "docker"]
    assert [argv[argv.index("-p") + 1] for argv in docker] == ["secrag-other"] * 3
    creation = next(call["argv"] for call in host.calls if call["step"] == "caller")
    assert creation[creation.index("--name") + 1] == "other-caller"
    assert seen["caller"].name == "other-caller"
    containers = [line.strip() for line in seen["override"].splitlines()
                  if "container_name:" in line]
    assert containers == ["container_name: secrag-other-postgres",
                          "container_name: secrag-other-qdrant"]
    # Nothing of the names that the other evaluations use remains in a command.
    commands = " ".join(" ".join(call["argv"]) for call in host.calls)
    assert COMPOSE_PROJECT not in commands and CALLER_NAME not in commands


# ---------------------------------------------------------------- teardown on every path


FAILED = CommandResult(1, "", "boom")


@pytest.mark.parametrize(
    ("failures", "reached"),
    [
        ({"compose up": FAILED}, STARTUP[:2]),
        ({"compose up": subprocess.TimeoutExpired("docker", 1)}, STARTUP[:2]),
        ({"migrations": FAILED}, STARTUP[:3]),
        ({"start service": OSError("no")}, STARTUP[:4]),
        ({"start worker": OSError("no")}, STARTUP[:5]),
        ({"caller": CommandResult(3, "", "sec-rag-caller: configuration_error")}, STARTUP),
        ({"caller": CommandResult(0, "", "")}, STARTUP),
        ({"filings search": FAILED}, [*STARTUP, "filings search"]),
        ({"filings index": FAILED}, [*STARTUP, *INDEXING]),
        ({"filings index": CommandResult(0, "not json", "")}, [*STARTUP, *INDEXING]),
        ({"filings index": OSError("no")}, [*STARTUP, *INDEXING]),
        ({FACTS: FAILED}, [*STARTUP, *INDEXING, FACTS]),
        ({FACTS: subprocess.TimeoutExpired("python", 1)}, [*STARTUP, *INDEXING, FACTS]),
        ({FACTS: CommandResult(0, "not json", "")}, [*STARTUP, *INDEXING, FACTS]),
        ({FACTS: CommandResult(0, "{}", "")}, [*STARTUP, *INDEXING, FACTS]),
    ],
)
def test_a_failed_step_ends_the_run_and_removes_what_was_started(
    tmp_path, failures, reached
) -> None:
    host = FakeHost(failures)

    with pytest.raises(StackError):
        run_stack(host, tmp_path / "stack")

    started = [f"stop {name}" for name in ("worker", "service") if name in host.processes]
    assert host.steps == [*reached, *started, "compose down"]
    assert_torn_down(host, tmp_path / "stack")


def test_leftovers_that_cannot_be_removed_stop_the_run_before_the_containers_start(
    tmp_path,
) -> None:
    host = FakeHost({"pre-clean": FAILED})

    with pytest.raises(StackError, match="removing leftover containers"):
        run_stack(host, tmp_path / "stack")

    assert host.steps == ["compose down"]
    assert leftover_files(tmp_path / "stack") == set()


@pytest.mark.parametrize("name", ["service", "worker"])
def test_a_process_that_exits_during_start_up_ends_the_run(tmp_path, name) -> None:
    host = FakeHost()
    host.live = False
    wait = host.sleep

    def exit_while_waiting(seconds: float) -> None:
        host.processes[name].exit_code = 3
        wait(seconds)

    host.sleep = exit_while_waiting

    with pytest.raises(StackError, match=rf"The {name} exited \(exit 3\)"):
        run_stack(host, tmp_path / "stack")

    assert_torn_down(host, tmp_path / "stack")
    assert "caller" not in host.steps


def test_a_service_that_never_answers_ends_the_run(tmp_path) -> None:
    host = FakeHost()
    host.live = False

    with pytest.raises(StackError, match="not ready"):
        run_stack(host, tmp_path / "stack")

    assert 120 <= host.now < 130
    assert_torn_down(host, tmp_path / "stack")


def test_a_stack_whose_worker_died_during_indexing_is_not_handed_out(tmp_path) -> None:
    host = FakeHost()

    def exit_during_indexing(step: str) -> None:
        if step == "filings index":
            host.processes["worker"].exit_code = 4

    host.on_step = exit_during_indexing

    with pytest.raises(StackError, match="The worker exited"):
        run_stack(host, tmp_path / "stack")

    assert "sessions" not in host.steps
    assert_torn_down(host, tmp_path / "stack")


@pytest.mark.parametrize("error", [RuntimeError("session failed"), KeyboardInterrupt()])
def test_a_failure_while_the_stack_is_in_use_removes_it_and_propagates(tmp_path, error) -> None:
    host = FakeHost()

    def body(stack) -> None:
        raise error

    with pytest.raises(type(error)) as raised:
        run_stack(host, tmp_path / "stack", body=body)

    assert raised.value is error
    assert_torn_down(host, tmp_path / "stack")


def test_an_interrupt_during_pre_indexing_removes_the_stack(tmp_path) -> None:
    host = FakeHost({"filings index": KeyboardInterrupt()})

    with pytest.raises(KeyboardInterrupt):
        run_stack(host, tmp_path / "stack")

    assert host.steps[-3:] == SHUTDOWN
    assert_torn_down(host, tmp_path / "stack")


def test_a_failed_teardown_step_does_not_skip_the_others_and_is_reported(tmp_path) -> None:
    host = FakeHost({"stop worker": OSError("access denied")})

    with pytest.raises(StackError, match="stopping the worker: OSError"):
        run_stack(host, tmp_path / "stack")

    assert host.steps[-3:] == SHUTDOWN
    assert leftover_files(tmp_path / "stack") == set()


def test_a_second_interrupt_does_not_skip_the_remaining_teardown_steps(tmp_path) -> None:
    host = FakeHost({"stop worker": KeyboardInterrupt()})

    with pytest.raises(KeyboardInterrupt):
        run_stack(host, tmp_path / "stack")

    assert host.steps[-3:] == SHUTDOWN
    assert leftover_files(tmp_path / "stack") == set()


def test_containers_that_cannot_be_removed_keep_the_file_that_removes_them(tmp_path) -> None:
    host, work_dir = FakeHost(), tmp_path / "stack"

    def body(stack) -> None:
        host.failures["compose down"] = FAILED

    with pytest.raises(StackError, match="removing the containers and volumes"):
        run_stack(host, work_dir, body=body)

    assert leftover_files(work_dir) == {"compose.override.yml"}


def test_a_failed_teardown_does_not_hide_the_original_failure(tmp_path) -> None:
    host = FakeHost({"stop service": OSError("access denied")})

    def body(stack) -> None:
        raise RuntimeError("session failed")

    with pytest.raises(RuntimeError, match="session failed") as raised:
        run_stack(host, tmp_path / "stack", body=body)

    assert any("stopping the service" in note for note in raised.value.__notes__)
    assert host.steps[-1] == "compose down"


# ---------------------------------------------------------------- refusals before anything


@pytest.mark.parametrize("name", sorted(SECRETS))
@pytest.mark.parametrize("value", [None, "  "])
def test_a_missing_secret_is_named_and_nothing_runs(tmp_path, name, value) -> None:
    secrets = {key: item for key, item in SECRETS.items() if key != name}
    if value is not None:
        secrets[name] = value
    host = FakeHost()

    with pytest.raises(StackError) as raised:
        run_stack(host, tmp_path / "stack", secrets=secrets)

    assert str(raised.value) == f"Missing secret: {name}"
    assert host.steps == [] and not (tmp_path / "stack").exists()


def test_a_busy_service_port_leaves_docker_untouched(tmp_path) -> None:
    """The port may belong to another evaluation, whose containers must survive."""
    host = FakeHost()
    host.busy_ports = {41004}

    with pytest.raises(StackError, match=r"Port 41004 \(local_stack\.http_port\)"):
        run_stack(host, tmp_path / "stack")

    assert host.steps == [] and not (tmp_path / "stack").exists()


@pytest.mark.parametrize(
    ("port", "setting"),
    [(41001, "postgres_port"), (41002, "qdrant_http_port"), (41003, "qdrant_grpc_port")],
)
def test_a_busy_container_port_is_named_and_no_container_starts(tmp_path, port, setting) -> None:
    host = FakeHost()
    host.busy_ports = {port}

    with pytest.raises(StackError, match=rf"Port {port} \(local_stack\.{setting}\)"):
        run_stack(host, tmp_path / "stack")

    assert host.steps == ["compose down"]
    assert leftover_files(tmp_path / "stack") == set()


def test_a_work_directory_inside_a_repository_is_refused(tmp_path) -> None:
    (tmp_path / "checkout" / ".git").mkdir(parents=True)
    host = FakeHost()

    with pytest.raises(StackError, match="inside a repository"):
        run_stack(host, tmp_path / "checkout" / "reports" / "stack")

    assert host.steps == [] and not (tmp_path / "checkout" / "reports").exists()


@pytest.mark.parametrize("existing", ["config", "data", "compose.override.yml", "caller-token"])
def test_a_used_work_directory_is_refused_and_left_as_it_is(tmp_path, existing) -> None:
    work_dir = tmp_path / "stack"
    work_dir.mkdir()
    (work_dir / existing).write_text("kept", encoding="utf-8")
    host = FakeHost()

    with pytest.raises(StackError, match="already holds a stack"):
        run_stack(host, work_dir)

    assert host.steps == []
    assert (work_dir / existing).read_text(encoding="utf-8") == "kept"


# ---------------------------------------------------------------- pre-indexing


def requests(host: FakeHost) -> list[tuple[str, dict]]:
    return [(call["step"], json.loads(call["stdin"])) for call in host.calls if call["stdin"]]


def test_a_filing_is_searched_and_its_whole_bundle_indexed(tmp_path) -> None:
    host = FakeHost()

    run_stack(host, tmp_path / "stack")

    assert requests(host) == [
        ("filings search", {"company": "0000000001", "period": "FY2024", "form": "10-K"}),
        ("filings index", {"operation_id": "operation-1", "accessions": [ACCESSION, AMENDMENT]}),
    ]
    command = next(call["argv"] for call in host.calls if call["step"] == "filings index")
    assert command[3:] == ["filings", "index", "--output", "json", "--request-json", "-"]


def test_an_unknown_company_is_refreshed_in_the_same_operation(tmp_path) -> None:
    host = FakeHost()
    host.answers["filings search"] = [
        search_answer("refresh_required", accessions=()), search_answer(),
    ]

    run_stack(host, tmp_path / "stack")

    selectors = {"company": "0000000001", "period": "FY2024", "form": "10-K"}
    assert requests(host)[:3] == [
        ("filings search", selectors),
        ("catalog refresh", {"company": "0000000001", "operation_id": "operation-1"}),
        ("filings search", {**selectors, "operation_id": "operation-1"}),
    ]
    assert requests(host)[3][0] == "filings index"


def test_every_filing_is_indexed_before_the_stack_is_handed_out(tmp_path) -> None:
    other = FilingToIndex("0000000002", "Q1 FY2024", "10-Q", "0000000002-24-000009")
    host = FakeHost()
    host.answers["filings search"] = [search_answer(), search_answer(accessions=[other.accession])]

    run_stack(host, tmp_path / "stack", filings=(FILING, other))

    assert host.steps == [*STARTUP, *INDEXING, *INDEXING, FACTS, "sessions", *SHUTDOWN]


def test_a_running_index_is_followed_until_every_job_is_ready(tmp_path) -> None:
    host = FakeHost()
    host.answers["filings index"] = [envelope("running", jobs=[
        {"job_id": "job-ready", "status": "ready", "accession": ACCESSION},
        {"job_id": "job-slow", "status": "running", "accession": AMENDMENT},
    ])]
    host.answers["jobs status"] = [envelope("queued"), envelope("running"), envelope("ready")]

    run_stack(host, tmp_path / "stack")

    polls = [request for step, request in requests(host) if step == "jobs status"]
    assert polls == [{"operation_id": "operation-1", "job_id": "job-slow"}] * 3
    assert host.steps.index("sessions") > host.steps.index("jobs status")


RUNNING = envelope("running", jobs=[{"job_id": "job-1", "status": "queued", "accession": ACCESSION}])


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        ({"filings search": [search_answer("not_found", accessions=())]},
         "`filings search` answered not_found"),
        ({"filings search": [search_answer(accessions=[AMENDMENT])]},
         "`filings search` answered ok"),
        ({"filings search": [search_answer("refresh_required", accessions=())],
          "catalog refresh": [envelope("not_found", reason="company_not_found")]},
         r"`catalog refresh` answered not_found \(company_not_found\)"),
        ({"filings index": [envelope("failed", jobs=[])]}, "`filings index` answered failed"),
        ({"filings index": [envelope("needs_user_choice", reason="bundle_incomplete")]},
         r"needs_user_choice \(bundle_incomplete\)"),
        ({"filings index": [RUNNING], "jobs status": [envelope("failed")]},
         "`jobs status` answered failed"),
        ({"filings index": [RUNNING], "jobs status": [envelope("timeout")]},
         "`jobs status` answered timeout"),
    ],
)
def test_a_filing_that_cannot_be_indexed_ends_the_run(tmp_path, answers, message) -> None:
    host = FakeHost()
    host.answers.update(answers)

    with pytest.raises(StackError, match=message) as raised:
        run_stack(host, tmp_path / "stack")

    assert ACCESSION in str(raised.value)
    assert "sessions" not in host.steps
    assert_torn_down(host, tmp_path / "stack")


def test_indexing_that_never_finishes_ends_the_run(tmp_path) -> None:
    host = FakeHost()
    host.answers["filings index"] = [RUNNING]
    host.answers["jobs status"] = [envelope("running")]

    with pytest.raises(StackError, match="was not indexed after 600 s"):
        run_stack(host, tmp_path / "stack")

    assert_torn_down(host, tmp_path / "stack")


def test_a_command_that_exits_with_an_error_ends_the_run_with_its_status(tmp_path) -> None:
    answer = {"version": 1, "status": "configuration_error", "body": {},
              "error_class": "configuration_error"}
    host = FakeHost({"filings search": CommandResult(3, json.dumps(answer), "")})

    with pytest.raises(StackError, match=r"exit 3, status configuration_error"):
        run_stack(host, tmp_path / "stack")

    assert_torn_down(host, tmp_path / "stack")


def test_a_stack_without_filings_indexes_nothing_and_loads_no_facts(tmp_path) -> None:
    host = FakeHost()

    run_stack(host, tmp_path / "stack", filings=())

    assert host.steps == [*STARTUP, "sessions", *SHUTDOWN]


# ---------------------------------------------------------------- XBRL facts


def test_facts_are_loaded_once_for_each_company_of_the_filings(tmp_path) -> None:
    # The company is whatever the server resolved for the request, here also from a ticker.
    by_ticker = FilingToIndex("ONE", "FY2024", "10-K", ACCESSION)
    same_company = FilingToIndex("0000000001", "Q1 FY2024", "10-Q", "0000000001-24-000005")
    other = FilingToIndex("0000000002", "FY2024", "10-K", "0000000002-24-000009")
    host = FakeHost()
    host.answers["filings search"] = [
        search_answer(),
        search_answer(accessions=[same_company.accession]),
        search_answer(accessions=[other.accession], cik="0000000002"),
    ]

    run_stack(host, tmp_path / "stack", filings=(by_ticker, same_company, other))

    calls = [call for call in host.calls if call["step"] == FACTS]
    assert [call["argv"][3:] for call in calls] == [["0000000001", "0000000002"]]
    log = (tmp_path / "stack" / "logs" / "facts.log").read_text(encoding="utf-8")
    assert '"0000000002": 25' in log


def test_the_facts_of_the_companies_given_are_loaded_without_indexing_their_filings(tmp_path) -> None:
    host = FakeHost()

    run_stack(host, tmp_path / "stack", filings=(), facts_companies=("0000000003", "0000000004"))

    calls = [call for call in host.calls if call["step"] == FACTS]
    assert [call["argv"][3:] for call in calls] == [["0000000003", "0000000004"]]
    # A CIK needs no command: no search, catalog refresh or index runs.
    assert host.steps == [*STARTUP, FACTS, "sessions", *SHUTDOWN]


def company_matches(*matches) -> dict:
    """A ``companies search`` answer with matches of CIK, name and tickers."""
    return envelope("ok", matches=[{"cik": cik, "name": name, "tickers": list(tickers)}
                                   for cik, name, tickers in matches])


def test_a_company_given_by_ticker_or_name_gets_its_facts_without_a_catalog_or_an_index(
    tmp_path,
) -> None:
    host = FakeHost()
    host.answers["companies search"] = [
        company_matches(("0000000008", "Kosmos Holdings", ["KOSSH"]),
                        ("0000000007", "Koss Corp", ["KOSS"])),
        company_matches(("0000000009", "Example Inc.", ["EXM"])),
    ]

    run_stack(host, tmp_path / "stack", filings=(), facts_companies=("koss", "Example Inc."))

    searches = [call for call in host.calls if call["step"] == "companies search"]
    assert [json.loads(call["stdin"]) for call in searches] == [
        {"query": "koss"}, {"query": "Example Inc."},
    ]
    calls = [call for call in host.calls if call["step"] == FACTS]
    assert [call["argv"][3:] for call in calls] == [["0000000007", "0000000009"]]
    # Nothing that writes the catalog or the index runs.
    assert host.steps == [*STARTUP, "companies search", "companies search", FACTS,
                          "sessions", *SHUTDOWN]


@pytest.mark.parametrize(
    "matches",
    [
        (),
        (("0000000008", "Kosmos Holdings", ["KOSSH"]),),
        (("0000000007", "Koss", []), ("0000000008", "Other", ["KOSS"])),
    ],
    ids=["no match", "part of a ticker only", "two companies"],
)
def test_a_company_that_names_no_single_company_ends_the_run(tmp_path, matches) -> None:
    host = FakeHost()
    host.answers["companies search"] = [company_matches(*matches)]

    with pytest.raises(StackError, match=r"`companies search` names no single company for 'KOSS'"):
        run_stack(host, tmp_path / "stack", filings=(), facts_companies=("KOSS",))

    assert FACTS not in host.steps and "sessions" not in host.steps
    assert_torn_down(host, tmp_path / "stack")


def test_a_company_given_for_its_facts_is_loaded_once_with_the_companies_of_the_filings(
    tmp_path,
) -> None:
    host = FakeHost()

    run_stack(host, tmp_path / "stack", facts_companies=("0000000001", "0000000005"))

    calls = [call for call in host.calls if call["step"] == FACTS]
    assert [call["argv"][3:] for call in calls] == [["0000000001", "0000000005"]]


def test_a_company_without_loaded_facts_ends_the_run(tmp_path) -> None:
    host = FakeHost()
    host.fact_rows = 0

    with pytest.raises(StackError, match=r"No XBRL facts were loaded for CIK 0000000001"):
        run_stack(host, tmp_path / "stack")

    assert "sessions" not in host.steps
    assert_torn_down(host, tmp_path / "stack")


def test_a_search_answer_without_a_cik_ends_the_run(tmp_path) -> None:
    host = FakeHost()
    answer = search_answer()
    del answer["body"]["cik"]
    host.answers["filings search"] = [answer]

    with pytest.raises(StackError, match="a server answer has no `cik`"):
        run_stack(host, tmp_path / "stack")

    assert_torn_down(host, tmp_path / "stack")


# ---------------------------------------------------------------- secrets and logs


def test_no_secret_remains_in_the_work_directory(tmp_path) -> None:
    host, work_dir = FakeHost(), tmp_path / "stack"
    values: list[str] = []

    def body(stack) -> None:
        env = host.calls[-1]["env"]
        values.extend([*SECRETS.values(), env["DATABASE_URL"].split(":")[2].split("@")[0],
                       stack.token_file.read_text(encoding="utf-8").strip()])
        # Only the token file holds a secret while the stack runs.
        for path in work_dir.rglob("*"):
            if path.is_file() and path != stack.token_file:
                content = path.read_bytes()
                assert not any(value.encode() in content for value in values), path.name
        # The processes write their own logs, which may repeat anything they were given.
        for name in ("service", "worker"):
            (stack.log_dir / f"{name}.log").write_text(" | ".join(values), encoding="utf-8")

    host.failures["migrations"] = CommandResult(0, SECRETS["OPENAI_API_KEY"],
                                                SECRETS["VOYAGE_API_KEY"])
    run_stack(host, work_dir, body=body)

    files = [path for path in work_dir.rglob("*") if path.is_file()]
    assert files and all(path.parent == work_dir / "logs" for path in files)
    for path in files:
        content = path.read_bytes()
        assert not any(value.encode() in content for value in values), path.name
    assert (work_dir / "logs" / "service.log").read_text(encoding="utf-8") == (
        "<OPENAI_API_KEY> | <VOYAGE_API_KEY> | <SEC_USER_AGENT> | <SECRAG_DB_PASSWORD> | "
        "<CALLER_TOKEN>"
    )
    migrations = (work_dir / "logs" / "migrations.log").read_text(encoding="utf-8")
    assert "<OPENAI_API_KEY><VOYAGE_API_KEY>" in migrations


def test_a_failure_message_holds_no_secret_and_names_the_log(tmp_path) -> None:
    host = FakeHost({"migrations": CommandResult(1, "", SECRETS["OPENAI_API_KEY"])})

    with pytest.raises(StackError) as raised:
        run_stack(host, tmp_path / "stack")

    assert "migrations.log" in str(raised.value)
    assert SECRETS["OPENAI_API_KEY"] not in str(raised.value)


# ---------------------------------------------------------------- the real machine operations


def listening_socket(address: str) -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind((address, 0))
    listener.listen()
    return listener


@pytest.mark.parametrize("address", ["127.0.0.1", "0.0.0.0"])
def test_a_port_with_a_listener_is_not_free(address) -> None:
    host = LocalHost()
    listener = listening_socket(address)
    port = listener.getsockname()[1]
    try:
        assert not host.port_is_free(port)
    finally:
        listener.close()
    assert host.port_is_free(port)


def test_service_is_live_only_when_the_health_route_answers_200() -> None:
    answers = [200, 500]

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - the name the server calls
            assert self.path == "/healthz"
            self.send_response(answers.pop(0))
            self.end_headers()

        def log_message(self, *arguments) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    port = server.server_address[1]
    try:
        assert LocalHost().service_is_live(port)
        assert not LocalHost().service_is_live(port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert not LocalHost().service_is_live(port)


def test_a_command_gets_its_standard_input_and_environment(tmp_path) -> None:
    code = "import os, sys; print(sys.stdin.read() + os.environ['MARK']); sys.exit(5)"
    environment = {"MARK": "-marked", "PYTHONUTF8": "1", "SYSTEMROOT": _system_root()}

    result = LocalHost().run([sys.executable, "-c", code], env=environment, cwd=tmp_path,
                             timeout=60, stdin="zażółć")

    assert (result.exit_code, result.stdout) == (5, "zażółć-marked\n")


def test_a_started_process_logs_and_is_ended_by_stop(tmp_path) -> None:
    code = "import time; print('up', flush=True); time.sleep(120)"
    process = LocalHost().start(
        [sys.executable, "-c", code], env={"SYSTEMROOT": _system_root()}, cwd=tmp_path,
        log_path=tmp_path / "process.log",
    )
    try:
        deadline = LocalHost().clock() + 60
        while not (tmp_path / "process.log").read_bytes() and LocalHost().clock() < deadline:
            LocalHost().sleep(0.05)
        assert process.poll() is None
    finally:
        process.stop()

    assert process.poll() is not None
    assert (tmp_path / "process.log").read_text(encoding="utf-8").strip() == "up"
    process.stop()  # stopping an ended process is not an error


def _system_root() -> str:
    """Windows needs it to start Python; other systems ignore it."""
    return os.environ.get("SYSTEMROOT", "")
