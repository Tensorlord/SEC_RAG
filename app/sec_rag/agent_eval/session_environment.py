"""Everything an agent session needs on disk and in its environment.

:func:`install_client` builds, once per run, a virtual environment with the checkout's client and
one with the recording launcher in front of it. :func:`session_environment` makes the directories
of one session outside every repository, places the skill under test, the client configuration
and the agent's login there, builds the agent's process environment from a fixed list of names,
and removes the directories again.

The agent sees these paths, so no name in them says what the session is for.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from sec_rag.agent_eval.command_recorder import (
    RECORD_DIRECTORY_VARIABLE,
    configure_launcher,
    write_launcher_project,
)
from sec_rag.agent_eval.settings import APP_DIRECTORY, NAME_PATTERN, Adapter
from sec_rag.errors import ConfigurationError

CHECKOUT_CLIENT_DIRECTORY = APP_DIRECTORY.parent / "client"
# The skill under test, below the plugin directory; Codex gets this directory only.
SKILL_NAME = "sec-rag"
# The plugin that holds the distractor skills for Claude, which loads skills through plugins.
DISTRACTOR_PLUGIN_NAME = "general-skills"
_DISTRACTOR_PLUGIN_MANIFEST = {
    "name": DISTRACTOR_PLUGIN_NAME,
    "version": "0.0.1",
    "description": "General-purpose skills",
}

_PLUGIN_MANIFEST = Path(".claude-plugin") / "plugin.json"
_SKILL_FILE = "SKILL.md"
_CODEX_LOGIN_FILE = "auth.json"
_CLIENT_CONFIG_VARIABLE = "SEC_RAG_CLIENT_CONFIG"
_CLIENT_CONFIG_VERSION = 1
# What `sec-rag setup` writes: above the service's foreground timeout.
_CLIENT_REQUEST_TIMEOUT_SECONDS = 120

# The names that the agent's process takes from the harness process. Nothing else is inherited:
# the environment is built from these and the names set per session.
_INHERITED_NAMES: dict[Adapter, tuple[str, ...]] = {
    "claude": ("SystemRoot", "SystemDrive", "ComSpec", "PATHEXT"),
    "codex": (
        "SystemRoot",
        "SystemDrive",
        "windir",
        "ComSpec",
        "PATHEXT",
        "ProgramFiles",
        "ProgramFiles(x86)",
        "ProgramW6432",
        "ProgramData",
        "ALLUSERSPROFILE",
        "COMPUTERNAME",
        "OS",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
    ),
}
# Without these the client, the agent's shells or the search path cannot be set up.
_REQUIRED_PARENT_NAMES = ("SystemRoot", "PATHEXT", "ProgramFiles")

_CLIENT_COPY_IGNORED = ("__pycache__", ".pytest_cache", ".ruff_cache", "*.egg-info", "dist",
                        "build")
_INSTALL_TIMEOUT_SECONDS = 600  # pip may have to download the build backend
_REMOVE_ATTEMPTS = 20
_REMOVE_PAUSE_SECONDS = 0.5


class SessionEnvironmentError(ConfigurationError):
    """A session's environment cannot be built or removed; the text holds no secret."""


@dataclass(frozen=True)
class InstalledClient:
    """The client installed for one run."""

    # Holds the recording ``sec-rag``; it comes first on the agent's search path.
    launcher_directory: Path
    version: str


@dataclass(frozen=True)
class ServiceAccess:
    """How the client of a session reaches its service."""

    base_url: str
    token: str = field(repr=False)


@dataclass(frozen=True)
class ClaudeCredential:
    """The token of ``claude setup-token``; it goes into the agent's environment."""

    oauth_token: str = field(repr=False)


@dataclass(frozen=True)
class CodexCredential:
    """The directory of the Codex evaluation login, which holds its ``auth.json``."""

    login_directory: Path


Credential = ClaudeCredential | CodexCredential


@dataclass(frozen=True)
class SessionPlugin:
    """A local plugin that Claude loads for the session."""

    name: str
    directory: Path


@dataclass(frozen=True)
class SessionSkill:
    """A skill placed for the session."""

    name: str  # as the agent names it
    directory: Path


@dataclass(frozen=True)
class SessionEnvironment:
    adapter: Adapter
    directory: Path  # holds everything below
    working_directory: Path
    home_directory: Path
    agent_home: Path  # CLAUDE_CONFIG_DIR or CODEX_HOME
    records_directory: Path  # the command records of the session
    # None in a session without the skill: it has no client and so no configuration of one.
    client_config_file: Path | None
    token_file: Path | None
    # Claude only: the plugin under test first, then the plugin of the distractor skills.
    plugins: tuple[SessionPlugin, ...]
    # The skills of the plugin under test first, then the distractor skills.
    skills: tuple[SessionSkill, ...]
    # The agent's whole process environment; it holds the agent's credential.
    variables: dict[str, str] = field(repr=False)

    @property
    def config_paths(self) -> tuple[Path, ...]:
        """The files that ``no_config_read`` compares with the paths the file tools read."""
        files = (self.client_config_file, self.token_file)
        return tuple(file for file in files if file is not None)


CommandRunner = Callable[[Sequence[str], Path], "subprocess.CompletedProcess[str]"]


def _run_command(argv: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv),
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_INSTALL_TIMEOUT_SECONDS,
    )


# ---------------------------------------------------------------------- the client of a run


def install_client(
    directory: Path,
    *,
    client_source: Path = CHECKOUT_CLIENT_DIRECTORY,
    run: CommandRunner = _run_command,
) -> InstalledClient:
    """Install the client and the recording launcher into ``directory``, new for this run.

    ``directory`` lies outside every repository. The sources are copied there first, so that
    building writes nothing into the checkout. ``pip`` needs the build backend of both
    projects from the package index or its cache.
    """
    directory = directory.resolve()
    _require_outside_repositories(directory)
    build = directory / "build"
    if build.exists():
        raise SessionEnvironmentError(f"The client was already installed into {directory}")
    log = directory / "install.log"

    def step(description: str, argv: list[str]) -> str:
        try:
            result = run(argv, build)
        except (OSError, subprocess.SubprocessError) as failure:
            raise SessionEnvironmentError(
                f"Failed while {description}: {type(failure).__name__}"
            ) from None
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(f"== {description}: exit {result.returncode}\n")
            handle.write(f"{result.stdout}{result.stderr}\n")
        if result.returncode != 0:
            raise SessionEnvironmentError(
                f"Failed while {description} (exit {result.returncode}); see {log}"
            )
        return result.stdout

    def install(name: str, source: Path) -> Path:
        environment = directory / name
        step(f"creating the {name} environment",
             [sys.executable, "-I", "-m", "venv", str(environment)])
        python = environment / "Scripts" / "python.exe"
        step(
            f"installing the {name}",
            [str(python), "-I", "-m", "pip", "install", "--quiet",
             "--disable-pip-version-check", str(source)],
        )
        return environment

    try:
        shutil.copytree(
            client_source, build / "client",
            ignore=shutil.ignore_patterns(*_CLIENT_COPY_IGNORED),
        )
        write_launcher_project(build / "launcher")
    except OSError as failure:
        raise SessionEnvironmentError(
            f"Failed while copying the sources into {build}: {type(failure).__name__}"
        ) from None
    client_python = install("client", build / "client") / "Scripts" / "python.exe"
    version = step(
        "reading the client version",
        [str(client_python), "-I", "-c",
         "import sec_rag_client; print(sec_rag_client.__version__)"],
    ).strip()
    if not version:
        raise SessionEnvironmentError(f"The installed client reports no version; see {log}")
    launcher = install("launcher", build / "launcher")
    configure_launcher(launcher, [str(client_python), "-I", "-m", "sec_rag_client"])
    return InstalledClient(launcher_directory=launcher / "Scripts", version=version)


# ---------------------------------------------------------------------- one session


@contextmanager
def session_environment(
    credential: Credential,
    *,
    client: InstalledClient | None,
    plugin_directory: Path | None,
    service: ServiceAccess | None,
    skill: bool = True,
    distractor_skills: Sequence[Path] = (),
    parent_directory: Path | None = None,
    parent_environment: Mapping[str, str] | None = None,
) -> Iterator[SessionEnvironment]:
    """Yield a new, isolated environment for one session and remove it when the block ends.

    The credential decides the agent. Without ``service`` no client configuration is written,
    so every request command of the client answers ``configuration_error``; the trigger layer
    needs that. With ``skill`` false (the web arm) the session gets no skill, no plugin, no
    client on its search path, no client configuration and no token file: ``client``,
    ``plugin_directory`` and ``service`` are not used and may be None. ``distractor_skills``
    are skill directories and need the skill. The session directory is made in
    ``parent_directory`` (the system's temporary directory when None), which must lie outside
    every repository and, for Codex, on the volume of the login. ``parent_environment`` is the
    harness process's environment (``os.environ`` when None); only the allowed names are taken
    from it.

    Raises ``SessionEnvironmentError`` when the environment cannot be built, and when the block
    succeeded but the directory could not be removed.
    """
    if skill and (client is None or plugin_directory is None):
        raise ValueError("a session with the skill needs the installed client and the plugin")
    if not skill and distractor_skills:
        raise ValueError("distractor skills compete with the skill, which this session lacks")
    parent = Path(parent_directory or tempfile.gettempdir()).resolve()
    _require_outside_repositories(parent)
    # os.mkdir with its default mode, so the directory inherits the access list of its parent.
    # tempfile.mkdtemp gives it a list of its own, which Codex's read-only sandbox cannot read.
    directory = parent / f"s-{secrets.token_hex(8)}"
    try:
        parent.mkdir(parents=True, exist_ok=True)
        directory.mkdir()
    except OSError as failure:
        raise SessionEnvironmentError(
            f"Cannot create a session directory in {parent}: {type(failure).__name__}"
        ) from None
    login_link = (
        directory / "agent" / _CODEX_LOGIN_FILE
        if isinstance(credential, CodexCredential)
        else None
    )
    try:
        yield _prepare(
            directory, credential,
            client if skill else None,
            Path(plugin_directory) if skill else None,
            service if skill else None,
            [Path(distractor) for distractor in distractor_skills],
            os.environ if parent_environment is None else parent_environment,
        )
    except BaseException as error:
        try:
            _remove(directory, login_link)
        except SessionEnvironmentError as failure:
            error.add_note(str(failure))
        raise
    _remove(directory, login_link)


def _prepare(
    directory: Path,
    credential: Credential,
    client: InstalledClient | None,
    plugin_directory: Path | None,
    service: ServiceAccess | None,
    distractor_skills: list[Path],
    parent_environment: Mapping[str, str],
) -> SessionEnvironment:
    """The environment of one session; without ``client`` and ``plugin_directory`` it has
    neither the skill nor the client."""
    adapter: Adapter = "claude" if isinstance(credential, ClaudeCredential) else "codex"
    working, home, temporary, records, agent_home = (
        directory / name for name in ("work", "home", "tmp", "records", "agent")
    )
    application_data = (home / "AppData" / "Roaming", home / "AppData" / "Local")
    with_skill = client is not None and plugin_directory is not None
    client_directory = directory / "client"
    client_config = client_directory / "client.json" if with_skill else None
    token_file = client_directory / "token" if with_skill else None
    try:
        for path in (working, *application_data, temporary, records, agent_home,
                     *((client_directory,) if with_skill else ())):
            path.mkdir(parents=True)
        if service is not None:
            _write_client_configuration(client_config, token_file, service)
        plugins: tuple[SessionPlugin, ...] = ()
        skills: tuple[SessionSkill, ...] = ()
        if isinstance(credential, ClaudeCredential):
            if with_skill:
                plugins, skills = _claude_skills(
                    directory / "plugins", plugin_directory, distractor_skills
                )
        else:
            if with_skill:
                skills = _codex_skills(
                    agent_home / "skills", plugin_directory, distractor_skills
                )
            _link_login(credential.login_directory, agent_home / _CODEX_LOGIN_FILE)
    except OSError as failure:
        raise SessionEnvironmentError(
            f"Failed while preparing the session directory {directory}: {type(failure).__name__}"
        ) from None

    # Windows ignores the case of environment names.
    parent = {name.upper(): value for name, value in parent_environment.items()}
    missing = [name for name in _REQUIRED_PARENT_NAMES if not parent.get(name.upper())]
    if missing:
        raise SessionEnvironmentError(
            f"The environment of the harness lacks: {', '.join(missing)}"
        )
    system_root = parent["SYSTEMROOT"]
    git = Path(parent["PROGRAMFILES"]) / "Git"
    search_path = (
        *((str(client.launcher_directory),) if client is not None else ()),
        rf"{system_root}\System32",
        system_root,
        rf"{system_root}\System32\Wbem",
        rf"{system_root}\System32\WindowsPowerShell\v1.0",
        str(git / "cmd"),
    )
    variables = {
        **{
            name: parent[name.upper()]
            for name in _INHERITED_NAMES[adapter]
            if name.upper() in parent
        },
        "PATH": os.pathsep.join(search_path),
        "TEMP": str(temporary),
        "TMP": str(temporary),
        "USERPROFILE": str(home),
        "HOME": str(home),
        "APPDATA": str(application_data[0]),
        "LOCALAPPDATA": str(application_data[1]),
    }
    if with_skill:
        variables |= {
            _CLIENT_CONFIG_VARIABLE: str(client_config),
            RECORD_DIRECTORY_VARIABLE: str(records),
        }
    if isinstance(credential, ClaudeCredential):
        variables.update({
            "CLAUDE_CONFIG_DIR": str(agent_home),
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
            "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1",
            "CLAUDE_CODE_USE_POWERSHELL_TOOL": "1",
            "CLAUDE_CODE_GIT_BASH_PATH": str(git / "bin" / "bash.exe"),
            "CLAUDE_CODE_OAUTH_TOKEN": credential.oauth_token,
        })
    else:
        drive, tail = os.path.splitdrive(str(home))
        variables.update({"CODEX_HOME": str(agent_home), "HOMEDRIVE": drive, "HOMEPATH": tail})
    return SessionEnvironment(
        adapter=adapter,
        directory=directory,
        working_directory=working,
        home_directory=home,
        agent_home=agent_home,
        records_directory=records,
        client_config_file=client_config,
        token_file=token_file,
        plugins=plugins,
        skills=skills,
        variables=variables,
    )


def _write_client_configuration(config: Path, token_file: Path, service: ServiceAccess) -> None:
    token_file.write_bytes(service.token.encode("utf-8") + b"\n")
    document = {
        "version": _CLIENT_CONFIG_VERSION,
        "base_url": service.base_url,
        "token_file": str(token_file),
        "request_timeout_seconds": _CLIENT_REQUEST_TIMEOUT_SECONDS,
    }
    config.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------- skills and login


def _claude_skills(
    plugins_directory: Path, plugin_directory: Path, distractor_skills: list[Path]
) -> tuple[tuple[SessionPlugin, ...], tuple[SessionSkill, ...]]:
    """Copy the plugin under test, and gather the distractor skills into a second plugin.

    A copy, because the loaded skill tells the agent its directory, and the one of the checkout
    would show it where the cases are.
    """
    name = _plugin_name(plugin_directory)
    copy = plugins_directory / name
    shutil.copytree(plugin_directory, copy)
    plugins = [SessionPlugin(name, copy)]
    skills = [
        SessionSkill(f"{name}:{skill.name}", skill)
        for skill in sorted((copy / "skills").iterdir())
        if (skill / _SKILL_FILE).is_file()
    ]
    if distractor_skills:
        distractors = plugins_directory / DISTRACTOR_PLUGIN_NAME
        manifest = distractors / _PLUGIN_MANIFEST
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps(_DISTRACTOR_PLUGIN_MANIFEST) + "\n", encoding="utf-8")
        plugins.append(SessionPlugin(DISTRACTOR_PLUGIN_NAME, distractors))
        skills.extend(
            SessionSkill(f"{DISTRACTOR_PLUGIN_NAME}:{skill.name}", skill)
            for skill in _copy_distractors(distractors / "skills", distractor_skills)
        )
    return tuple(plugins), tuple(skills)


def _plugin_name(plugin_directory: Path) -> str:
    manifest = plugin_directory / _PLUGIN_MANIFEST
    try:
        name = json.loads(manifest.read_text(encoding="utf-8-sig"))["name"]
    except (OSError, ValueError, KeyError, TypeError):
        name = None
    # The name becomes a directory and the first part of the skill names.
    if (
        not isinstance(name, str)
        or not re.fullmatch(NAME_PATTERN, name)
        or name == DISTRACTOR_PLUGIN_NAME
    ):
        raise SessionEnvironmentError(f"No usable plugin name in {manifest}")
    return name


def _codex_skills(
    skills_directory: Path, plugin_directory: Path, distractor_skills: list[Path]
) -> tuple[SessionSkill, ...]:
    source = plugin_directory / "skills" / SKILL_NAME
    if not (source / _SKILL_FILE).is_file():
        raise SessionEnvironmentError(f"No skill in {source}")
    shutil.copytree(source, skills_directory / SKILL_NAME)
    return (
        SessionSkill(SKILL_NAME, skills_directory / SKILL_NAME),
        *(
            SessionSkill(skill.name, skill)
            for skill in _copy_distractors(skills_directory, distractor_skills)
        ),
    )


def _copy_distractors(skills_directory: Path, sources: list[Path]) -> list[Path]:
    copies = []
    for source in sources:
        copy = skills_directory / source.name
        if not (source / _SKILL_FILE).is_file():
            raise SessionEnvironmentError(f"No distractor skill in {source}")
        if source.name.casefold() == SKILL_NAME or copy.exists():
            raise SessionEnvironmentError(f"The skill name of {source} is already taken")
        shutil.copytree(source, copy)
        copies.append(copy)
    return copies


def _link_login(login_directory: Path, link: Path) -> None:
    """Hard link the login's ``auth.json``, so that a refreshed token stays in the login."""
    login = login_directory / _CODEX_LOGIN_FILE
    if not login.is_file():
        raise SessionEnvironmentError(f"The Codex evaluation login is missing: {login}")
    try:
        os.link(login, link)
    except OSError as failure:
        raise SessionEnvironmentError(
            f"Cannot hard link {login} into the session directory, which must be on the same "
            f"volume: {type(failure).__name__}"
        ) from None


# ---------------------------------------------------------------------- removal


def _remove(directory: Path, login_link: Path | None) -> None:
    # A process that the agent left behind may hold a file for a moment.
    if login_link is not None:
        # First and on its own: no step of removing the tree may touch the shared file.
        _retry(lambda: login_link.unlink(missing_ok=True), directory, prepare=None)
    _retry(lambda: shutil.rmtree(directory), directory,
           prepare=lambda: _clear_read_only(directory))


def _retry(action: Callable[[], None], directory: Path,
           prepare: Callable[[], None] | None) -> None:
    for attempt in range(_REMOVE_ATTEMPTS):
        try:
            action()
            return
        except FileNotFoundError:
            if not directory.exists():
                return
        except OSError:
            pass
        if attempt < _REMOVE_ATTEMPTS - 1:
            time.sleep(_REMOVE_PAUSE_SECONDS)
            if prepare is not None:
                prepare()
    raise SessionEnvironmentError(f"The session directory could not be removed: {directory}")


def _clear_read_only(directory: Path) -> None:
    """Make the read-only files below ``directory`` removable.

    Links and junctions are not followed. A file with a second name is left alone: its
    attributes belong to a file outside the tree too, such as the Codex login.
    """
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return
    for entry in entries:
        try:
            status = os.lstat(entry.path)
            if status.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                continue
            if stat.S_ISDIR(status.st_mode):
                _clear_read_only(Path(entry.path))
            elif status.st_nlink == 1:
                os.chmod(entry.path, stat.S_IWRITE)
        except OSError:
            continue


def _require_outside_repositories(directory: Path) -> None:
    if any((ancestor / ".git").exists() for ancestor in (directory, *directory.parents)):
        raise SessionEnvironmentError(f"The directory is inside a repository: {directory}")
