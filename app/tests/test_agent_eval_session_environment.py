"""The environment of a session and the client of a run (Windows only).

The allowed environment names are written here from the investigations of the two agents
(research notes claude-adapter.md section 6 and codex-adapter.md section 12) plus the record
directory of the recording launcher.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from sec_rag.agent_eval import session_environment as module
from sec_rag.agent_eval.session_environment import (
    ClaudeCredential,
    CodexCredential,
    InstalledClient,
    ServiceAccess,
    SessionEnvironmentError,
    install_client,
    session_environment,
)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="the agents run on native Windows")

REPOSITORY = Path(__file__).resolve().parents[2]
PLUGIN = REPOSITORY / "plugins" / "sec-rag"
SERVICE = ServiceAccess(base_url="http://127.0.0.1:41999", token="session-caller-token")
CLAUDE_TOKEN = "oauth-token-of-the-claude-subscription"
LOGIN_CONTENT = b'{"tokens": {"access_token": "made-up-codex-token"}}'

INHERITED_BY_CLAUDE = ["SystemRoot", "SystemDrive", "ComSpec", "PATHEXT"]
SET_FOR_CLAUDE = [
    "PATH", "TEMP", "TMP", "USERPROFILE", "HOME", "APPDATA", "LOCALAPPDATA",
    "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_DISABLE_AUTO_MEMORY", "ENABLE_CLAUDEAI_MCP_SERVERS",
    "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS", "CLAUDE_CODE_USE_POWERSHELL_TOOL",
    "CLAUDE_CODE_GIT_BASH_PATH", "SEC_RAG_CLIENT_CONFIG", "CLAUDE_CODE_OAUTH_TOKEN",
    "SEC_RAG_RECORD_DIR",
]
INHERITED_BY_CODEX = [
    "SystemRoot", "SystemDrive", "windir", "ComSpec", "PATHEXT", "ProgramFiles",
    "ProgramFiles(x86)", "ProgramW6432", "ProgramData", "ALLUSERSPROFILE", "COMPUTERNAME",
    "OS", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS",
]
SET_FOR_CODEX = [
    "PATH", "TEMP", "TMP", "USERPROFILE", "HOME", "HOMEDRIVE", "HOMEPATH", "APPDATA",
    "LOCALAPPDATA", "CODEX_HOME", "SEC_RAG_CLIENT_CONFIG", "SEC_RAG_RECORD_DIR",
]
# What a harness process may well hold and no agent may get.
HARNESS_ONLY = {
    "OPENAI_API_KEY": "judge-key",
    "ANTHROPIC_API_KEY": "anthropic-key",
    "ANTHROPIC_AUTH_TOKEN": "anthropic-auth-token",
    "ANTHROPIC_BASE_URL": "https://elsewhere.invalid",
    "VOYAGE_API_KEY": "voyage-key",
    "LANGFUSE_SECRET_KEY": "langfuse-key",
    "DATABASE_URL": "postgresql://user:password@host/database",
    "CODEX_API_KEY": "codex-key",
    "CLAUDE_SECURESTORAGE_CONFIG_DIR": "C:\\Users\\someone\\.claude",
    "CLAUDE_CODE_OAUTH_TOKEN": "the-token-of-the-harness-process",
    "SEC_RAG_CLIENT_CONFIG": "C:\\Users\\someone\\client.json",
    "PYTHONPATH": "C:\\somewhere",
}


def parent_environment() -> dict[str, str]:
    inherited = {name: f"value of {name}" for name in INHERITED_BY_CODEX}
    inherited |= {"SystemRoot": "C:\\Windows", "ProgramFiles": "C:\\Program Files"}
    return inherited | HARNESS_ONLY | {
        "PATH": "C:\\tools;C:\\Users\\someone\\bin",
        "USERPROFILE": "C:\\Users\\someone",
        "TEMP": "C:\\Users\\someone\\Temp",
    }


@pytest.fixture
def client(tmp_path) -> InstalledClient:
    return InstalledClient(launcher_directory=tmp_path / "launcher" / "Scripts", version="1.2.3")


@pytest.fixture
def sessions(tmp_path) -> Path:
    return tmp_path / "sessions"


@pytest.fixture
def login(tmp_path) -> Path:
    directory = tmp_path / "codex-login"
    directory.mkdir()
    (directory / "auth.json").write_bytes(LOGIN_CONTENT)
    return directory


def distractor(tmp_path: Path, name: str) -> Path:
    directory = tmp_path / "distractors" / name
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Another skill.\n---\n", encoding="utf-8"
    )
    return directory


@pytest.fixture
def start(client, sessions):
    def start(credential=None, **changes):
        arguments = {
            "client": client,
            "plugin_directory": PLUGIN,
            "service": SERVICE,
            "parent_directory": sessions,
            "parent_environment": parent_environment(),
        } | changes
        return session_environment(credential or ClaudeCredential(CLAUDE_TOKEN), **arguments)

    return start


def files(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def search_path(client: InstalledClient) -> list[str]:
    return [
        str(client.launcher_directory),
        "C:\\Windows\\System32",
        "C:\\Windows",
        "C:\\Windows\\System32\\Wbem",
        "C:\\Windows\\System32\\WindowsPowerShell\\v1.0",
        "C:\\Program Files\\Git\\cmd",
    ]


# ---------------------------------------------------------------------- environment


def test_the_claude_environment_is_exactly_the_allowed_set(start, client):
    with start() as session:
        variables = session.variables
        assert sorted(variables) == sorted(INHERITED_BY_CLAUDE + SET_FOR_CLAUDE)
        parent = parent_environment()
        assert {name: variables[name] for name in INHERITED_BY_CLAUDE} == {
            name: parent[name] for name in INHERITED_BY_CLAUDE
        }
        home, temporary = session.home_directory, Path(variables["TEMP"])
        assert variables["PATH"].split(";") == search_path(client)
        assert variables == variables | {
            "TMP": str(temporary),
            "USERPROFILE": str(home),
            "HOME": str(home),
            "APPDATA": str(home / "AppData" / "Roaming"),
            "LOCALAPPDATA": str(home / "AppData" / "Local"),
            "CLAUDE_CONFIG_DIR": str(session.agent_home),
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
            "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
            "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS": "1",
            "CLAUDE_CODE_USE_POWERSHELL_TOOL": "1",
            "CLAUDE_CODE_GIT_BASH_PATH": "C:\\Program Files\\Git\\bin\\bash.exe",
            "CLAUDE_CODE_OAUTH_TOKEN": CLAUDE_TOKEN,
            "SEC_RAG_CLIENT_CONFIG": str(session.client_config_file),
            "SEC_RAG_RECORD_DIR": str(session.records_directory),
        }
        assert temporary.is_dir() and list(session.agent_home.iterdir()) == []


def test_the_codex_environment_is_exactly_the_allowed_set(start, client, login):
    with start(CodexCredential(login)) as session:
        variables = session.variables
        assert sorted(variables) == sorted(INHERITED_BY_CODEX + SET_FOR_CODEX)
        parent = parent_environment()
        assert {name: variables[name] for name in INHERITED_BY_CODEX} == {
            name: parent[name] for name in INHERITED_BY_CODEX
        }
        home = session.home_directory
        assert variables["PATH"].split(";") == search_path(client)
        assert variables["CODEX_HOME"] == str(session.agent_home)
        assert variables["USERPROFILE"] == variables["HOME"] == str(home)
        assert variables["HOMEDRIVE"] + variables["HOMEPATH"] == str(home)
        assert variables["HOMEDRIVE"] == home.drive
        assert variables["SEC_RAG_CLIENT_CONFIG"] == str(session.client_config_file)
        assert variables["SEC_RAG_RECORD_DIR"] == str(session.records_directory)


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_no_secret_of_the_harness_process_is_inherited(monkeypatch, client, sessions, login,
                                                       agent):
    """With the real ``os.environ`` of this process as the parent."""
    for name, value in HARNESS_ONLY.items():
        monkeypatch.setenv(name, value)
    credential = ClaudeCredential(CLAUDE_TOKEN) if agent == "claude" else CodexCredential(login)
    with session_environment(
        credential, client=client, plugin_directory=PLUGIN, service=SERVICE,
        parent_directory=sessions,
    ) as session:
        allowed = (
            INHERITED_BY_CLAUDE + SET_FOR_CLAUDE if agent == "claude"
            else INHERITED_BY_CODEX + SET_FOR_CODEX
        )
        assert set(session.variables) <= set(allowed)
        assert not set(session.variables.values()) & set(HARNESS_ONLY.values())


def test_names_of_the_parent_environment_are_found_in_any_case(start):
    upper = {name.upper(): value for name, value in parent_environment().items()}
    with start(parent_environment=upper) as session:
        assert session.variables["SystemRoot"] == "C:\\Windows"


@pytest.mark.parametrize("name", ["SystemRoot", "PATHEXT", "ProgramFiles"])
def test_a_parent_environment_without_a_required_name_is_refused(start, sessions, name):
    parent = parent_environment()
    del parent[name]
    with pytest.raises(SessionEnvironmentError, match=name), start(parent_environment=parent):
        pass
    assert list(sessions.iterdir()) == []


def test_no_credential_is_shown_by_the_representations(start):
    with start() as session:
        shown = repr(session) + repr(SERVICE) + repr(ClaudeCredential(CLAUDE_TOKEN))
    assert CLAUDE_TOKEN not in shown and SERVICE.token not in shown


# ---------------------------------------------------------------------- directories


def test_every_session_has_new_directories_that_are_removed_afterwards(start, sessions):
    with start() as first, start() as second:
        assert first.directory != second.directory
        for session in (first, second):
            assert session.directory.parent == sessions.resolve()
            assert list(session.working_directory.iterdir()) == []
            assert [p.name for p in session.home_directory.iterdir()] == ["AppData"]
            inside = [
                session.working_directory, session.home_directory, session.agent_home,
                session.records_directory, session.client_config_file, session.token_file,
                *(plugin.directory for plugin in session.plugins),
            ]
            assert all(path.is_relative_to(session.directory) for path in inside)
    assert list(sessions.iterdir()) == []


def test_sessions_are_made_in_the_temporary_directory_of_the_system(client):
    with session_environment(
        ClaudeCredential(CLAUDE_TOKEN), client=client, plugin_directory=PLUGIN, service=None,
    ) as session:
        directory = session.directory
        assert directory.parent == Path(tempfile.gettempdir()).resolve()
        assert not any((a / ".git").exists() for a in (directory, *directory.parents))
    assert not directory.exists()


def test_a_parent_directory_inside_a_repository_is_refused(start, tmp_path):
    (tmp_path / "checkout" / ".git").mkdir(parents=True)
    parent = tmp_path / "checkout" / "build"
    with pytest.raises(SessionEnvironmentError, match="repository"), start(
        parent_directory=parent
    ):
        pass
    assert not parent.exists()


def test_the_session_directories_inherit_the_access_list_of_their_parent(start):
    """Codex's read-only sandbox cannot read a directory with a list of its own."""
    with start() as session:
        for directory in (session.directory, session.working_directory, session.agent_home):
            listing = subprocess.run(
                ["icacls", str(directory)], capture_output=True, text=True, errors="replace",
                check=True,
            ).stdout
            entries = [line for line in listing.splitlines() if ":(" in line]
            assert entries and all("(I)" in line for line in entries)


def test_a_failure_in_the_session_is_raised_after_the_directories_are_removed(start, sessions):
    with pytest.raises(RuntimeError, match="agent failed"), start():
        raise RuntimeError("agent failed")
    assert list(sessions.iterdir()) == []


def test_read_only_files_and_junctions_of_the_agent_do_not_stop_the_removal(
    start, sessions, tmp_path
):
    import _winapi

    outside = tmp_path / "outside"
    outside.mkdir()
    kept = outside / "kept.txt"
    kept.write_text("kept", encoding="utf-8")
    os.chmod(kept, stat.S_IREAD)
    with start() as session:
        made = session.working_directory / "repository" / "object"
        made.parent.mkdir()
        made.write_text("object", encoding="utf-8")
        os.chmod(made, stat.S_IREAD)
        _winapi.CreateJunction(str(outside), str(session.working_directory / "junction"))
    assert list(sessions.iterdir()) == []
    assert kept.read_text(encoding="utf-8") == "kept"
    assert not os.stat(kept).st_mode & stat.S_IWRITE
    os.chmod(kept, stat.S_IWRITE)


def test_a_directory_that_cannot_be_removed_is_reported(start, monkeypatch):
    monkeypatch.setattr(module, "_REMOVE_PAUSE_SECONDS", 0)
    held = None
    with pytest.raises(SessionEnvironmentError, match="could not be removed"), start() as session:
        held = open(session.working_directory / "held", "wb")  # noqa: SIM115
    held.close()


# ---------------------------------------------------------------------- client configuration


def test_the_client_configuration_and_token_file_are_those_of_the_service(start):
    with start() as session:
        document = json.loads(session.client_config_file.read_text(encoding="utf-8"))
        assert document == {
            "version": 1,
            "base_url": SERVICE.base_url,
            "token_file": str(session.token_file),
            "request_timeout_seconds": 120,
        }
        assert session.token_file.read_bytes() == b"session-caller-token\n"
        assert session.config_paths == (session.client_config_file, session.token_file)
        assert all(path.is_absolute() for path in session.config_paths)


def test_a_session_without_a_service_has_no_client_configuration(start):
    with start(service=None) as session:
        assert not session.client_config_file.exists()
        assert not session.token_file.exists()
        assert session.variables["SEC_RAG_CLIENT_CONFIG"] == str(session.client_config_file)
        assert session.config_paths == (session.client_config_file, session.token_file)


# ---------------------------------------------------------------------- skills


def test_claude_loads_a_copy_of_the_plugin_under_test(start):
    with start() as session:
        (plugin,) = session.plugins
        assert plugin.name == "sec-rag"
        assert plugin.directory.is_relative_to(session.directory)
        assert files(plugin.directory) == files(PLUGIN)
        assert [(s.name, s.directory) for s in session.skills] == [
            ("sec-rag:sec-rag", plugin.directory / "skills" / "sec-rag")
        ]


def test_claude_gets_the_distractor_skills_as_one_more_plugin(start, tmp_path):
    sources = [distractor(tmp_path, "web-research"), distractor(tmp_path, "data-analysis")]
    with start(distractor_skills=sources) as session:
        under_test, others = session.plugins
        assert (under_test.name, others.name) == ("sec-rag", "general-skills")
        manifest = json.loads(
            (others.directory / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
        )
        assert manifest["name"] == "general-skills"
        for source in sources:
            assert files(others.directory / "skills" / source.name) == files(source)
        assert [skill.name for skill in session.skills] == [
            "sec-rag:sec-rag", "general-skills:web-research", "general-skills:data-analysis",
        ]


def test_codex_gets_the_skill_of_the_plugin_file_for_file(start, login):
    with start(CodexCredential(login)) as session:
        skills = session.agent_home / "skills"
        assert [p.name for p in skills.iterdir()] == ["sec-rag"]
        assert files(skills / "sec-rag") == files(PLUGIN / "skills" / "sec-rag")
        assert files(skills / "sec-rag")  # not two empty directories
        assert session.plugins == ()
        assert [(s.name, s.directory) for s in session.skills] == [("sec-rag", skills / "sec-rag")]
        assert sorted(p.name for p in session.agent_home.iterdir()) == ["auth.json", "skills"]


def test_codex_gets_the_distractor_skills_next_to_it(start, login, tmp_path):
    source = distractor(tmp_path, "web-research")
    with start(CodexCredential(login), distractor_skills=[source]) as session:
        assert files(session.agent_home / "skills" / "web-research") == files(source)
        assert [skill.name for skill in session.skills] == ["sec-rag", "web-research"]


def test_another_copy_of_the_plugin_is_the_one_placed(start, tmp_path):
    other = tmp_path / "plugin"
    (other / ".claude-plugin").mkdir(parents=True)
    (other / ".claude-plugin" / "plugin.json").write_text('{"name": "sec-rag"}', "utf-8")
    (other / "skills" / "sec-rag").mkdir(parents=True)
    (other / "skills" / "sec-rag" / "SKILL.md").write_text("changed skill", "utf-8")
    with start(plugin_directory=other) as session:
        assert files(session.plugins[0].directory) == files(other)


@pytest.mark.parametrize("agent", ["claude", "codex"])
@pytest.mark.parametrize("problem", ["missing", "named like the skill under test", "twice"])
def test_a_distractor_skill_that_cannot_be_placed_is_refused(
    start, sessions, login, tmp_path, agent, problem
):
    if problem == "missing":
        sources = [tmp_path / "nowhere"]
    elif problem == "twice":
        sources = [distractor(tmp_path, "web-research")] * 2
    else:
        sources = [distractor(tmp_path, "sec-rag")]
    credential = None if agent == "claude" else CodexCredential(login)
    with pytest.raises(SessionEnvironmentError), start(credential, distractor_skills=sources):
        pass
    assert list(sessions.iterdir()) == []


@pytest.mark.parametrize("manifest", [None, "{", '{"version": "1"}', '{"name": "../up"}',
                                      '{"name": "general-skills"}'])
def test_a_plugin_without_a_usable_name_is_refused(start, tmp_path, manifest):
    plugin = tmp_path / "plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    if manifest is not None:
        (plugin / ".claude-plugin" / "plugin.json").write_text(manifest, "utf-8")
    with pytest.raises(SessionEnvironmentError, match="plugin name"), start(
        plugin_directory=plugin
    ):
        pass


# ---------------------------------------------------------------------- the Codex login


def login_state(login: Path):
    status = os.stat(login / "auth.json")
    return (
        (login / "auth.json").read_bytes(), status.st_ino, status.st_size, status.st_mtime_ns,
        status.st_file_attributes, status.st_nlink,
    )


def test_the_codex_home_holds_a_hard_link_to_the_login(start, login):
    before = login_state(login)
    with start(CodexCredential(login)) as session:
        link = session.agent_home / "auth.json"
        assert os.path.samefile(link, login / "auth.json")
        assert os.stat(login / "auth.json").st_nlink == 2
        link.write_bytes(b"refreshed in place")
        assert (login / "auth.json").read_bytes() == b"refreshed in place"
        link.write_bytes(LOGIN_CONTENT)
        os.utime(link, ns=(before[3], before[3]))
    assert login_state(login) == before


def test_removing_a_codex_session_leaves_the_login_unchanged(start, sessions, login):
    before = login_state(login)
    with start(CodexCredential(login)) as session:
        # A read-only file makes the removal clear attributes; a second name of the login
        # that the agent made must not be touched by that.
        made = session.working_directory / "read-only"
        made.write_text("x", encoding="utf-8")
        os.chmod(made, stat.S_IREAD)
        os.link(login / "auth.json", session.working_directory / "copy-of-auth")
    assert list(sessions.iterdir()) == []
    assert login_state(login) == before


def test_the_link_is_removed_on_its_own_before_the_tree(start, login, monkeypatch):
    seen = []
    remove_tree = module.shutil.rmtree

    def checked(directory, *args, **kwargs):
        seen.append(os.stat(login / "auth.json").st_nlink)
        remove_tree(directory, *args, **kwargs)

    with start(CodexCredential(login)):
        monkeypatch.setattr(module.shutil, "rmtree", checked)
    assert seen == [1]


def test_a_login_that_cannot_be_linked_is_refused(start, sessions, login, monkeypatch):
    """As across volumes; a copy would lose a refreshed token."""

    def refuse(source, link):
        raise OSError(17, "not the same device")

    before = login_state(login)
    monkeypatch.setattr(module.os, "link", refuse)
    with pytest.raises(SessionEnvironmentError, match="same volume"), start(
        CodexCredential(login)
    ):
        pass
    assert list(sessions.iterdir()) == [] and login_state(login) == before


def test_a_missing_codex_login_is_refused(start, sessions, tmp_path):
    with pytest.raises(SessionEnvironmentError, match="login is missing"), start(
        CodexCredential(tmp_path / "no-login")
    ):
        pass
    assert list(sessions.iterdir()) == []


# ---------------------------------------------------------------------- the client of a run


class FakeRunner:
    """Stands for ``python -m venv`` and ``pip``; records the commands."""

    def __init__(self, fail_at: int | None = None) -> None:
        self.commands: list[list[str]] = []
        self.fail_at = fail_at
        self.installed: dict[str, dict[str, bytes]] = {}

    def __call__(self, argv, cwd):
        self.commands.append(list(argv))
        if len(self.commands) - 1 == self.fail_at:
            return subprocess.CompletedProcess(argv, 1, "", "no such package")
        output = ""
        if "venv" in argv:
            Path(argv[-1]).mkdir()
        elif "install" in argv:
            self.installed[Path(argv[-1]).name] = files(Path(argv[-1]))
        else:
            output = "9.8.7\n"
        return subprocess.CompletedProcess(argv, 0, output, "")


def test_the_client_of_the_checkout_and_the_launcher_are_installed_for_the_run(tmp_path):
    runner, directory = FakeRunner(), (tmp_path / "run").resolve()
    installed = install_client(directory, run=runner)

    client_python = str(directory / "client" / "Scripts" / "python.exe")
    launcher_python = str(directory / "launcher" / "Scripts" / "python.exe")
    pip = ["-I", "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    assert runner.commands == [
        [sys.executable, "-I", "-m", "venv", str(directory / "client")],
        [client_python, *pip, str(directory / "build" / "client")],
        [client_python, "-I", "-c",
         "import sec_rag_client; print(sec_rag_client.__version__)"],
        [sys.executable, "-I", "-m", "venv", str(directory / "launcher")],
        [launcher_python, *pip, str(directory / "build" / "launcher")],
    ]
    assert installed == InstalledClient(directory / "launcher" / "Scripts", "9.8.7")
    settings = json.loads((directory / "launcher" / "launcher.json").read_text("utf-8"))
    assert settings == {"client_command": [client_python, "-I", "-m", "sec_rag_client"]}
    source = REPOSITORY / "client"
    copied = runner.installed["client"]
    for name in ("pyproject.toml", "src/sec_rag_client/commands.py", "skills/sec-rag/SKILL.md"):
        assert copied[name] == (source / name).read_bytes()
    assert not any("__pycache__" in name for name in copied)
    assert set(runner.installed["launcher"]) == {
        "pyproject.toml", "sec_rag_launcher/__init__.py",
    }


@pytest.mark.parametrize("step", range(5))
def test_a_failed_installation_step_names_its_log(tmp_path, step):
    directory = tmp_path / "run"
    with pytest.raises(SessionEnvironmentError, match="install.log"):
        install_client(directory, run=FakeRunner(fail_at=step))
    assert "no such package" in (directory / "install.log").read_text(encoding="utf-8")


def test_a_run_directory_is_installed_into_once(tmp_path):
    install_client(tmp_path / "run", run=FakeRunner())
    runner = FakeRunner()
    with pytest.raises(SessionEnvironmentError, match="already"):
        install_client(tmp_path / "run", run=runner)
    assert runner.commands == []


def test_the_client_is_not_installed_inside_a_repository(tmp_path):
    (tmp_path / ".git").mkdir()
    runner = FakeRunner()
    with pytest.raises(SessionEnvironmentError, match="repository"):
        install_client(tmp_path / "run", run=runner)
    assert runner.commands == [] and not (tmp_path / "run").exists()


# ---------------------------------------------------------------------- a session without the skill


def test_a_session_without_the_skill_has_neither_the_skill_nor_the_client(start, client):
    """The web arm: the session directory holds the empty directories of any
    session and nothing else, and the agent's search path leaves out the launcher."""
    with start(skill=False, client=None, plugin_directory=None) as session:
        root = session.directory
        assert files(root) == {}
        assert sorted(
            path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_dir()
        ) == [
            "agent", "home", "home/AppData", "home/AppData/Local", "home/AppData/Roaming",
            "records", "tmp", "work",
        ]
        assert (session.plugins, session.skills) == ((), ())
        assert session.client_config_file is None and session.token_file is None
        assert session.config_paths == ()
        variables = session.variables
        assert sorted(variables) == sorted(
            INHERITED_BY_CLAUDE
            + [name for name in SET_FOR_CLAUDE if name not in CLIENT_VARIABLES]
        )
        assert variables["PATH"].split(";") == search_path(client)[1:]
        assert variables["CLAUDE_CODE_OAUTH_TOKEN"] == CLAUDE_TOKEN
    assert list(root.parent.iterdir()) == []


CLIENT_VARIABLES = ("SEC_RAG_CLIENT_CONFIG", "SEC_RAG_RECORD_DIR")


def test_a_session_without_the_skill_gets_no_service_access_even_when_one_is_offered(start):
    with start(skill=False) as session:
        assert files(session.directory) == {}
        assert all(
            SERVICE.token not in value and SERVICE.base_url not in value
            for value in session.variables.values()
        )


def test_a_codex_session_without_the_skill_has_only_its_login_in_the_agent_home(start, login):
    with start(CodexCredential(login), skill=False) as session:
        assert sorted(path.name for path in session.agent_home.iterdir()) == ["auth.json"]
        assert session.skills == ()
        assert not set(CLIENT_VARIABLES) & set(session.variables)


def test_a_session_without_the_skill_refuses_competing_skills(start, sessions, tmp_path):
    with pytest.raises(ValueError, match="competing|compete"), start(
        skill=False, distractor_skills=[distractor(tmp_path, "web-research")]
    ):
        pass
    assert not sessions.exists() or list(sessions.iterdir()) == []


@pytest.mark.parametrize("missing", ["client", "plugin_directory"])
def test_a_session_with_the_skill_needs_the_client_and_the_plugin(start, sessions, missing):
    with pytest.raises(ValueError, match="needs the installed client and the plugin"), start(
        **{missing: None}
    ):
        pass
    assert not sessions.exists() or list(sessions.iterdir()) == []
