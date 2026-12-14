"""Run the disposable local stack: Postgres, Qdrant, the HTTP service and the indexing worker.

``running_local_stack`` starts the compose project it is given, applies the migrations, starts
the service and the worker from this checkout, creates a caller token under the caller name it is
given, indexes the given filings through the server command line and loads the XBRL facts of their
companies and of the other companies named for their facts. When its block ends, also after any failure, it stops those processes and removes that
project's containers and volumes. Every evaluation that needs a stack names a project and a caller
of its own, so that two of them never remove each other's containers.

Everything the stack writes goes into a work directory outside every repository: a copy of the
service configuration, the caller registry, the token file and the logs. The secrets reach the
processes through their environment only; they are replaced by their names in the logs.
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sec_rag.catalog import _company

STACK_SECRET_NAMES = ("OPENAI_API_KEY", "VOYAGE_API_KEY", "SEC_USER_AGENT")
LOOPBACK = "127.0.0.1"

_APP_DIR = Path(__file__).resolve().parents[1]
_COMPOSE_FILE = _APP_DIR.parent / "docker-compose.yml"
_SERVICE_CONFIG_DIR = _APP_DIR / "config"
_SERVICE_CONFIG_NAME = "on_demand.v1.json"
_SECRETS_CONFIG_NAME = "secrets.json"
# What the runtime reads next to the operator configuration. Nothing else is copied, so no
# other file of the source directory can end up in the work directory.
_COPIED_CONFIG_FILES = (_SERVICE_CONFIG_NAME, "bulk/parsing.json", "bulk/chunking.json")
# The service configuration that the stack runs with (its listening port and caller limits
# aside), and the logs in which its service and worker write their stage events.
SERVICE_CONFIGURATION_PATH = _SERVICE_CONFIG_DIR / _SERVICE_CONFIG_NAME
PROCESS_LOG_NAMES = ("service.log", "worker.log")

_SERVICE_CODE = "from sec_rag.pipeline.http_service import main; raise SystemExit(main())"
_WORKER_CODE = "from sec_rag.pipeline.worker_service import main; main()"
_SERVER_CLI_CODE = (
    "from sec_rag.pipeline.transports import cli_main; raise SystemExit(cli_main())"
)
_FACTS_CODE = (
    "import sys; from sec_rag.pipeline.facts_refresh_service import load_companies; "
    "load_companies(sys.argv[1:])"
)

# User and database of docker-compose.yml.
_DATABASE_USER = "sec_user"
_DATABASE_NAME = "sec_rag"
_DATABASE_PASSWORD_VARIABLE = "SECRAG_DB_PASSWORD"
_TOKEN_SECRET_NAME = "CALLER_TOKEN"

_COMPOSE_UP_TIMEOUT_SECONDS = 600  # a first run may pull the images
_COMPOSE_DOWN_TIMEOUT_SECONDS = 180
_MIGRATION_TIMEOUT_SECONDS = 180
_CALLER_TIMEOUT_SECONDS = 60
# Above the service's foreground timeout (105 s) plus the imports of one command.
_COMMAND_TIMEOUT_SECONDS = 180
_READY_TIMEOUT_SECONDS = 120
_INDEXING_TIMEOUT_SECONDS = 600  # per filing, after `filings index` answered `running`
_FACTS_TIMEOUT_SECONDS = 180  # per company: two SEC requests and the rows of its whole history
_READY_POLL_SECONDS = 0.5
_JOB_POLL_SECONDS = 2.0
_PROCESS_STOP_TIMEOUT_SECONDS = 15
_PROBE_TIMEOUT_SECONDS = 2.0
_PORT_CONNECT_TIMEOUT_SECONDS = 0.5


class StackError(Exception):
    """The local stack could not be started, provisioned or removed; the text holds no secret."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


_Count = Annotated[int, Field(ge=1)]
_Port = Annotated[int, Field(ge=1, le=65535)]


class RateLimit(_Section):
    per_minute: _Count
    per_day: _Count


class CallerLimits(_Section):
    """The request limits of the evaluation's caller, per request class of the service."""

    read: RateLimit
    filings_index: RateLimit


class LocalStackSettings(_Section):
    """The ports of the local stack, published on the loopback address, and the caller's limits."""

    postgres_port: _Port
    qdrant_http_port: _Port
    qdrant_grpc_port: _Port
    http_port: _Port
    caller_limits: CallerLimits

    @model_validator(mode="after")
    def _distinct_ports(self) -> LocalStackSettings:
        ports = (self.postgres_port, self.qdrant_http_port, self.qdrant_grpc_port,
                 self.http_port)
        if len(set(ports)) != len(ports):
            raise ValueError("the ports must differ from each other")
        return self


@dataclass(frozen=True)
class FilingToIndex:
    """One filing to index before the stack is handed out.

    ``company`` and ``period`` are the values of a ``filings search`` request that returns the
    bundle holding ``accession``; the whole bundle is indexed. The XBRL facts of that company
    are loaded too.
    """

    company: str
    period: str
    form: str
    accession: str


@dataclass(frozen=True)
class LocalStack:
    """What a client needs to reach the running stack."""

    base_url: str
    token_file: Path
    log_dir: Path


@dataclass(frozen=True)
class CommandResult:
    exit_code: int
    stdout: str
    stderr: str


class RunningProcess(Protocol):
    def poll(self) -> int | None:
        """The exit code, or None while the process runs."""

    def stop(self) -> None:
        """End the process and wait until it has ended."""


class Host(Protocol):
    """The machine operations the controller needs."""

    def run(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: Path, timeout: float,
            stdin: str | None = None) -> CommandResult: ...

    def start(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: Path,
              log_path: Path) -> RunningProcess: ...

    def port_is_free(self, port: int) -> bool: ...

    def service_is_live(self, port: int) -> bool: ...

    def clock(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


# Child processes get their own process group, so Ctrl+C in the console reaches only the
# controller, which then stops them itself and can still run the teardown commands.
_CREATION_FLAGS = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)


class _LocalProcess:
    def __init__(self, process: subprocess.Popen, log) -> None:
        self._process, self._log = process, log

    def poll(self) -> int | None:
        return self._process.poll()

    def stop(self) -> None:
        try:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(_PROCESS_STOP_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait(_PROCESS_STOP_TIMEOUT_SECONDS)
        finally:
            self._log.close()


class LocalHost:
    """The real machine."""

    def run(self, argv, *, env, cwd, timeout, stdin=None) -> CommandResult:
        completed = subprocess.run(
            list(argv), env=dict(env), cwd=cwd, timeout=timeout, input=stdin or "",
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=_CREATION_FLAGS,
        )
        return CommandResult(completed.returncode, completed.stdout, completed.stderr)

    def start(self, argv, *, env, cwd, log_path) -> RunningProcess:
        log = open(log_path, "ab")  # noqa: SIM115 - closed by _LocalProcess.stop
        try:
            process = subprocess.Popen(
                list(argv), env=dict(env), cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, creationflags=_CREATION_FLAGS,
            )
        except BaseException:
            log.close()
            raise
        return _LocalProcess(process, log)

    def port_is_free(self, port: int) -> bool:
        # A connection finds a listener on any address; the bind finds a port the system
        # refuses (on Windows, an excluded port range).
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(_PORT_CONNECT_TIMEOUT_SECONDS)
            if probe.connect_ex((LOOPBACK, port)) == 0:
                return False
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((LOOPBACK, port))
            except OSError:
                return False
        return True

    def service_is_live(self, port: int) -> bool:
        connection = http.client.HTTPConnection(LOOPBACK, port, timeout=_PROBE_TIMEOUT_SECONDS)
        try:
            connection.request("GET", "/healthz")
            return connection.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            connection.close()

    def clock(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


@contextmanager
def running_local_stack(
    settings: LocalStackSettings,
    *,
    compose_project: str,
    caller_name: str,
    secret_values: Mapping[str, str],
    filings: Sequence[FilingToIndex],
    work_dir: Path,
    host: Host | None = None,
    facts_companies: Sequence[str] = (),
) -> Iterator[LocalStack]:
    """Yield a provisioned stack and remove it when the block ends, however it ends.

    ``compose_project`` names the Docker compose project whose containers and volumes the stack
    creates and removes, and ``caller_name`` the caller whose token the stack hands out.
    ``secret_values`` holds a value for every name of ``STACK_SECRET_NAMES``. ``work_dir`` is
    an absolute or relative directory outside every repository, not used by an earlier run;
    only its ``logs`` directory remains afterwards. ``facts_companies`` are companies whose XBRL
    facts are loaded although none of their filings is indexed here (an evaluation that indexes
    through the service itself still needs facts to search), each a CIK, a ticker or the
    registered name; naming them leaves the filing catalog and the index untouched.

    Raises ``StackError`` when the stack cannot be started or provisioned, and when the block
    succeeded but the stack could not be removed completely.
    """
    controller = _Controller(
        settings, compose_project, caller_name, secret_values, Path(work_dir).resolve(),
        host or LocalHost(),
    )
    controller.check_preconditions()
    try:
        with _step("starting the local stack"):
            controller.start(filings, facts_companies)
        yield controller.stack
    except BaseException as error:
        for failure in controller.tear_down():
            error.add_note(f"The teardown of the local stack also failed: {failure}")
        raise
    failures = controller.tear_down()
    if failures:
        raise StackError("The local stack was not removed completely: " + "; ".join(failures))


class _Controller:
    def __init__(self, settings: LocalStackSettings, compose_project: str, caller_name: str,
                 secret_values: Mapping[str, str], work_dir: Path, host: Host) -> None:
        self.settings, self.host, self.work_dir = settings, host, work_dir
        self.compose_project, self.caller_name = compose_project, caller_name
        self.config_dir = work_dir / "config"
        self.data_dir = work_dir / "data"
        self.log_dir = work_dir / "logs"
        self.override_file = work_dir / "compose.override.yml"
        self.token_file = work_dir / "caller-token"
        self.stack = LocalStack(
            f"http://{LOOPBACK}:{settings.http_port}", self.token_file, self.log_dir
        )
        self._given_secrets = dict(secret_values)
        self._database_password = secrets.token_hex(24)
        # Every value that must not stay in a log, by the name that replaces it.
        self._redactions = {_DATABASE_PASSWORD_VARIABLE: self._database_password}
        self._created: list[Path] = []
        self._processes: dict[str, RunningProcess] = {}
        self._containers_started = False

    # ------------------------------------------------------------------ start

    def check_preconditions(self) -> None:
        """Refuse to start, before anything is created or removed."""
        missing = [name for name in STACK_SECRET_NAMES
                   if not self._given_secrets.get(name, "").strip()]
        if missing:
            raise StackError(f"Missing secret: {', '.join(missing)}")
        self._redactions.update({name: self._given_secrets[name] for name in STACK_SECRET_NAMES})
        if any((directory / ".git").exists()
               for directory in (self.work_dir, *self.work_dir.parents)):
            raise StackError(f"The work directory is inside a repository: {self.work_dir}")
        used = [path for path in (self.config_dir, self.data_dir, self.override_file,
                                  self.token_file) if path.exists()]
        if used:
            raise StackError(f"The work directory already holds a stack: {used[0]}")
        # Checked before any Docker command: a running service on this port may belong to
        # another evaluation, whose containers the removal of leftovers below would destroy.
        self._require_free_port("http_port", self.settings.http_port)

    def start(self, filings: Sequence[FilingToIndex], facts_companies: Sequence[str]) -> None:
        with _step("preparing the work directory"):
            self._prepare_work_directory()
        # Leftovers of a run that was killed: every run starts from empty volumes.
        self._compose("removing leftover containers", ["down", "-v", "--remove-orphans"],
                      _COMPOSE_DOWN_TIMEOUT_SECONDS)
        for name in ("postgres_port", "qdrant_http_port", "qdrant_grpc_port"):
            self._require_free_port(name, getattr(self.settings, name))
        self._containers_started = True
        self._compose("starting the containers", ["up", "-d", "--wait"],
                      _COMPOSE_UP_TIMEOUT_SECONDS)
        self._run("applying the migrations", "migrations.log",
                  [sys.executable, "-m", "alembic", "upgrade", "head"],
                  env=self._service_environment(), timeout=_MIGRATION_TIMEOUT_SECONDS)
        self._start_process("service", _SERVICE_CODE)
        self._start_process("worker", _WORKER_CODE)
        self._wait_until_ready()
        self._create_caller()
        ciks = [self._index(filing) for filing in filings]
        ciks += [self._company_cik(company) for company in facts_companies]
        if ciks:
            self._load_facts(list(dict.fromkeys(ciks)))
        self._require_running_processes()

    def _require_free_port(self, setting: str, port: int) -> None:
        if not self.host.port_is_free(port):
            raise StackError(
                f"Port {port} (local_stack.{setting}) is in use or excluded by the system"
            )

    def _prepare_work_directory(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        for directory in (self.config_dir, self.data_dir):
            directory.mkdir()
            self._created.append(directory)
        self._write_service_configuration()
        # The service reads the registry when it starts; sec-rag-caller adds the caller later
        # and the service notices the changed file.
        _write_json(self.data_dir / "callers.json", {"schema_version": 1, "callers": []})
        self._created.append(self.override_file)
        self.override_file.write_text(self._compose_override(), encoding="utf-8")

    def _write_service_configuration(self) -> None:
        for name in _COPIED_CONFIG_FILES:
            target = self.config_dir / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(_SERVICE_CONFIG_DIR / name, target)
        path = self.config_dir / _SERVICE_CONFIG_NAME
        document = json.loads(path.read_text(encoding="utf-8"))
        limits = self.settings.caller_limits
        document["http"].update({
            "listen_port": self.settings.http_port,
            "caller_registry_path": "../data/callers.json",
            # The evaluation's caller is the only one, so its limits are also the ceilings.
            "global_limits": {
                name: {"per_minute": limit.per_minute, "per_day": limit.per_day}
                for name, limit in (("read", limits.read),
                                    ("filings_index", limits.filings_index))
            },
        })
        _write_json(path, document)
        # The processes take their secrets from the environment built here. A secret store
        # would replace the local DATABASE_URL with the stored one.
        source = _SERVICE_CONFIG_DIR / _SECRETS_CONFIG_NAME
        secrets_config = json.loads(source.read_text(encoding="utf-8"))
        secrets_config.update({
            "source": "environment",
            "bitwarden_project_id": "",
            "bitwarden_access_token_file": "",
        })
        _write_json(self.config_dir / _SECRETS_CONFIG_NAME, secrets_config)

    def _compose_override(self) -> str:
        ports = self.settings
        return (
            "services:\n"
            "  postgres:\n"
            f"    container_name: {self.compose_project}-postgres\n"
            '    restart: "no"\n'
            f'    ports: !override ["{LOOPBACK}:{ports.postgres_port}:5432"]\n'
            "  qdrant:\n"
            f"    container_name: {self.compose_project}-qdrant\n"
            '    restart: "no"\n'
            f'    ports: !override ["{LOOPBACK}:{ports.qdrant_http_port}:6333", '
            f'"{LOOPBACK}:{ports.qdrant_grpc_port}:6334"]\n'
        )

    def _compose(self, step: str, arguments: list[str], timeout: float) -> None:
        argv = ["docker", "compose", "-p", self.compose_project, "-f", str(_COMPOSE_FILE),
                "-f", str(self.override_file), *arguments]
        environment = {**os.environ, _DATABASE_PASSWORD_VARIABLE: self._database_password}
        self._run(step, "compose.log", argv, env=environment, timeout=timeout)

    def _service_environment(self) -> dict[str, str]:
        return {
            **os.environ,
            **{name: self._given_secrets[name] for name in STACK_SECRET_NAMES},
            "SEC_RAG_CONFIG": str(self.config_dir / _SERVICE_CONFIG_NAME),
            "DATABASE_URL": (
                f"postgresql+psycopg://{_DATABASE_USER}:{self._database_password}"
                f"@{LOOPBACK}:{self.settings.postgres_port}/{_DATABASE_NAME}"
            ),
            "QDRANT_URL": f"http://{LOOPBACK}:{self.settings.qdrant_http_port}",
            "PYTHONPATH": str(_APP_DIR),  # the code of this checkout, not an installed copy
            "PYTHONUTF8": "1",
            "PYTHONUNBUFFERED": "1",  # a stopped process must not lose its last log lines
        }

    def _run(self, step: str, log_name: str, argv: list[str], *, env: Mapping[str, str],
             timeout: float) -> CommandResult:
        with _step(step):
            result = self.host.run(argv, env=env, cwd=_APP_DIR, timeout=timeout)
            self._log(log_name, f"== {step}: exit {result.exit_code}\n"
                                f"{result.stdout}{result.stderr}")
        if result.exit_code != 0:
            raise StackError(f"Failed while {step} (exit {result.exit_code}); "
                             f"see {self.log_dir / log_name}")
        return result

    def _start_process(self, name: str, code: str) -> None:
        with _step(f"starting the {name}"):
            self._processes[name] = self.host.start(
                [sys.executable, "-c", code], env=self._service_environment(), cwd=_APP_DIR,
                log_path=self.log_dir / f"{name}.log",
            )

    def _require_running_processes(self) -> None:
        for name, process in self._processes.items():
            code = process.poll()
            if code is not None:
                raise StackError(f"The {name} exited (exit {code}); "
                                 f"see {self.log_dir / f'{name}.log'}")

    def _wait_until_ready(self) -> None:
        deadline = self.host.clock() + _READY_TIMEOUT_SECONDS
        while True:
            self._require_running_processes()
            if self.host.service_is_live(self.settings.http_port):
                return
            if self.host.clock() >= deadline:
                raise StackError(f"The service was not ready after {_READY_TIMEOUT_SECONDS} s; "
                                 f"see {self.log_dir / 'service.log'}")
            self.host.sleep(_READY_POLL_SECONDS)

    def _create_caller(self) -> None:
        limits = self.settings.caller_limits
        argv = [
            sys.executable, "-m", "sec_rag.pipeline.caller_admin",
            "--config", str(self.config_dir / _SERVICE_CONFIG_NAME),
            "create", "--name", self.caller_name,
            "--read-per-minute", str(limits.read.per_minute),
            "--read-per-day", str(limits.read.per_day),
            "--filings-index-per-minute", str(limits.filings_index.per_minute),
            "--filings-index-per-day", str(limits.filings_index.per_day),
        ]
        step = "creating the caller token"
        with _step(step):
            result = self.host.run(argv, env=self._service_environment(), cwd=_APP_DIR,
                                   timeout=_CALLER_TIMEOUT_SECONDS)
            # Standard output is the token itself and is never logged.
            token = result.stdout.strip()
            if token:
                self._redactions[_TOKEN_SECRET_NAME] = token
            self._log("caller.log", f"== {step}: exit {result.exit_code}\n{result.stderr}")
            if result.exit_code != 0 or not token:
                raise StackError(f"Failed while {step} (exit {result.exit_code}); "
                                 f"see {self.log_dir / 'caller.log'}")
            self._created.append(self.token_file)
            descriptor = os.open(self.token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(token.encode("utf-8") + b"\n")

    # ------------------------------------------------------------------ pre-indexing

    def _index(self, filing: FilingToIndex) -> str:
        """Index the bundle of ``filing``; return the CIK the server resolved its company to."""
        search = {"company": filing.company, "period": filing.period, "form": filing.form}
        answer = self._command("filings search", search)
        if answer["status"] == "refresh_required":
            operation = {"operation_id": self._field(answer, "operation_id", filing)}
            refreshed = self._command("catalog refresh", {"company": filing.company, **operation})
            if refreshed["status"] != "ok":
                raise self._not_indexed(filing, "catalog refresh", refreshed)
            answer = self._command("filings search", {**search, **operation})
        bundles = [bundle.get("accessions", []) for bundle in answer["body"].get("bundles", [])]
        accessions = next((bundle for bundle in bundles if filing.accession in bundle), None)
        if accessions is None:
            raise self._not_indexed(filing, "filings search", answer)
        operation_id = self._field(answer, "operation_id", filing)
        cik = self._field(answer, "cik", filing)
        indexed = self._command(
            "filings index", {"operation_id": operation_id, "accessions": accessions})
        if indexed["status"] == "running":
            self._wait_for_jobs(filing, operation_id, self._field(indexed, "jobs", filing))
        elif indexed["status"] != "ready":
            raise self._not_indexed(filing, "filings index", indexed)
        return cik

    def _wait_for_jobs(self, filing: FilingToIndex, operation_id: str,
                       jobs: list[dict[str, Any]]) -> None:
        pending = [job["job_id"] for job in jobs if job["status"] != "ready"]
        deadline = self.host.clock() + _INDEXING_TIMEOUT_SECONDS
        while pending:
            self._require_running_processes()
            if self.host.clock() >= deadline:
                raise StackError(f"Filing {filing.accession} was not indexed after "
                                 f"{_INDEXING_TIMEOUT_SECONDS} s; see {self.log_dir}")
            self.host.sleep(_JOB_POLL_SECONDS)
            unfinished = []
            for job_id in pending:
                answer = self._command(
                    "jobs status", {"operation_id": operation_id, "job_id": job_id})
                if answer["status"] in ("queued", "running"):
                    unfinished.append(job_id)
                elif answer["status"] != "ready":
                    raise self._not_indexed(filing, "jobs status", answer)
            pending = unfinished

    def _command(self, command: str, request: dict[str, str | list[str]]) -> dict[str, Any]:
        """One call of the server command line; return its envelope."""
        argv = [sys.executable, "-c", _SERVER_CLI_CODE, *command.split(),
                "--output", "json", "--request-json", "-"]
        body = json.dumps(request)
        with _step(f"running `{command}`"):
            result = self.host.run(argv, env=self._service_environment(), cwd=_APP_DIR,
                                   timeout=_COMMAND_TIMEOUT_SECONDS, stdin=body)
            self._log("preindex.log", f"== {command} {body}: exit {result.exit_code}\n"
                                      f"{result.stdout}{result.stderr}")
        try:
            envelope = json.loads(result.stdout)
            valid = isinstance(envelope["status"], str) and isinstance(envelope["body"], dict)
        except (ValueError, KeyError, TypeError):
            valid = False
        if result.exit_code != 0 or not valid:
            status = f", status {envelope['status']}" if valid else ""
            raise StackError(f"`{command}` failed (exit {result.exit_code}{status}); "
                             f"see {self.log_dir / 'preindex.log'}")
        return envelope

    def _field(self, answer: dict[str, Any], name: str, filing: FilingToIndex) -> Any:
        if name not in answer["body"]:
            raise StackError(f"Filing {filing.accession}: a server answer has no `{name}`; "
                             f"see {self.log_dir / 'preindex.log'}")
        return answer["body"][name]

    def _not_indexed(self, filing: FilingToIndex, command: str,
                     answer: dict[str, Any]) -> StackError:
        reason = answer["body"].get("reason")
        outcome = answer["status"] + (f" ({reason})" if reason else "")
        return StackError(
            f"Filing {filing.accession} was not indexed: `{command}` answered {outcome}; "
            f"see {self.log_dir / 'preindex.log'}"
        )

    # ------------------------------------------------------------------ facts

    def _company_cik(self, company: str) -> str:
        """The CIK of ``company``: a CIK as it is, else the one company of ``companies search``
        with that ticker or registered name (the rule of ``catalog refresh``, which would also
        store the company's filings)."""
        selector = _company(company)
        if selector.isdecimal():
            return selector
        answer = self._command("companies search", {"query": company})
        ciks = {match["cik"] for match in answer["body"].get("matches", [])
                if selector in match["tickers"] or selector == match["name"].upper()}
        if len(ciks) != 1:
            raise StackError(
                f"`companies search` names no single company for {company!r}; name it by its "
                f"CIK; see {self.log_dir / 'preindex.log'}"
            )
        return ciks.pop()

    def _load_facts(self, ciks: list[str]) -> None:
        """Indexing loads no XBRL facts; loading them here keeps the first ``facts search`` of a
        session from doing it within the session's time."""
        result = self._run(
            "loading the XBRL facts", "facts.log", [sys.executable, "-c", _FACTS_CODE, *ciks],
            env=self._service_environment(), timeout=_FACTS_TIMEOUT_SECONDS * len(ciks),
        )
        try:
            loaded = json.loads(result.stdout)
            without = [cik for cik in ciks if not loaded.get(cik)]
        except (ValueError, AttributeError):
            without = ciks
        # The database started empty, so a company without a new row has no facts at all.
        if without:
            raise StackError(f"No XBRL facts were loaded for CIK {', '.join(without)}; "
                             f"see {self.log_dir / 'facts.log'}")

    # ------------------------------------------------------------------ teardown

    def tear_down(self) -> list[str]:
        """Run every teardown step; return a description of each step that failed.

        A second interrupt does not skip the remaining steps; it is raised after them.
        """
        actions = [(f"stopping the {name}", self._processes[name].stop)
                   for name in ("worker", "service") if name in self._processes]
        if self._containers_started:
            actions.append(("removing the containers and volumes", self._remove_containers))
        actions.append(("replacing secrets in the logs", self._redact_logs))
        # Newest first, so the token file goes first; one step each, so a path that cannot
        # be deleted does not keep the others.
        actions.extend((f"deleting {path.name}", partial(self._delete, path))
                       for path in reversed(self._created))
        failures: list[str] = []
        interrupt: BaseException | None = None
        for step, action in actions:
            try:
                action()
            except Exception as error:
                detail = str(error) if isinstance(error, StackError) else type(error).__name__
                failures.append(f"{step}: {detail}")
            except BaseException as error:
                interrupt = error
                failures.append(f"{step}: interrupted")
        if interrupt is not None:
            raise interrupt
        return failures

    def _remove_containers(self) -> None:
        self._compose("removing the containers and volumes",
                      ["down", "-v", "--remove-orphans"], _COMPOSE_DOWN_TIMEOUT_SECONDS)
        self._containers_started = False

    def _delete(self, path: Path) -> None:
        # The override file is needed to remove containers that are still there.
        if path == self.override_file and self._containers_started:
            return
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)

    # ------------------------------------------------------------------ logs

    def _redact(self, content: bytes) -> bytes:
        # Longest first, so a value that contains another one is replaced as a whole.
        for name, value in sorted(self._redactions.items(), key=lambda item: -len(item[1])):
            content = content.replace(value.encode("utf-8"), f"<{name}>".encode())
        return content

    def _log(self, name: str, text: str) -> None:
        with open(self.log_dir / name, "ab") as log:
            log.write(self._redact(text.encode("utf-8")) + b"\n")

    def _redact_logs(self) -> None:
        """The service and the worker write their logs themselves; clean them once stopped."""
        for name in PROCESS_LOG_NAMES:
            path = self.log_dir / name
            if path.exists():
                path.write_bytes(self._redact(path.read_bytes()))


@contextmanager
def _step(step: str) -> Iterator[None]:
    """Report a failure of the machine itself (missing program, timeout, disk) by its step."""
    try:
        yield
    except subprocess.TimeoutExpired:
        raise StackError(f"Timed out while {step}") from None
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise StackError(f"Failed while {step}: {type(error).__name__}") from error


def _write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
