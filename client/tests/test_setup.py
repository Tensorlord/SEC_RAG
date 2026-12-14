"""`sec-rag setup`, its expectations written independently of the code.

Every run uses the temporary home of the autouse fixture and the local test service. The terminal
check and the two prompt readers are injected, so no pseudo-terminal is needed. A negative case is
the valid case with one change.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from conftest import CLIENT, TOKEN, envelope, home_environ, send_body, unused_loopback_url

import sec_rag_client
from sec_rag_client import commands, skill_install

OTHER_TOKEN = "other-9Qr2_Tt7~Ww1.Ee5+Yy3/Uu8=Ii4"
VALIDATION = envelope(
    "invalid_request", "invalid_request", message="Required request fields are missing"
)
REJECTED = envelope(
    "authentication_error", "authentication_error", message="A valid bearer token is required."
)
ROUTE_REJECTION = envelope(
    "invalid_request",
    "invalid_request",
    message="Only configured HTTP command routes are supported.",
)
SERVICE_TEXT = "text-only-the-service-knows-7c1d"
RESULT_FIELDS = {
    "version",
    "client_version",
    "ok",
    "configuration",
    "token",
    "skills",
    "doctor",
    "problem",
}
DOCTOR_FIELDS = {
    "version",
    "transport",
    "client_version",
    "configuration_loads",
    "token_file_readable",
    "service_reachable",
    "token_accepted",
    "problem",
}
SHARED_FILES = {
    "AGENTS.md": "agents memory",
    "CLAUDE.md": "claude memory",
    ".claude/CLAUDE.md": "claude memory",
    ".claude/settings.json": '{"hooks": {}}',
    ".codex/AGENTS.md": "codex memory",
    ".codex/config.toml": "model = 'x'",
}
PROTECTION = "inherited" if os.name == "nt" else "owner_only"


def serve_like_the_service(service, accepted: str = TOKEN) -> None:
    """Answer the check as the real service does: 401 to a bad token, else validate the body."""

    def behavior(handler):
        if handler.headers.get("Authorization") != f"Bearer {accepted}":
            send_body(handler, 401, json.dumps(REJECTED).encode())
        else:
            send_body(handler, 400, json.dumps(VALIDATION).encode())

    service.behavior = behavior


@dataclass
class Outcome:
    code: int
    stdout: str
    stderr: str
    argv: list[str]
    environ: dict[str, str]
    visible_prompts: list[str] = field(default_factory=list)
    hidden_prompts: list[str] = field(default_factory=list)

    @property
    def result(self) -> dict[str, Any]:
        assert self.stdout.count("\n") == 1 and self.stdout.endswith("\n"), self.stdout
        return json.loads(self.stdout)

    @property
    def everything_printed(self) -> str:
        return self.stdout + self.stderr


def execute(
    home: Path,
    argv: list[str],
    *,
    stdin: bytes | str = b"",
    terminal: bool = False,
    visible: list[str] | None = None,
    hidden: list[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Outcome:
    """Run `sec-rag setup <argv>` in-process with injected terminal check and prompt readers."""
    from sec_rag_client import setup as setup_module

    outcome = Outcome(0, "", "", argv, {**home_environ(home), **(environ or {})})
    visible_answers, hidden_answers = list(visible or []), list(hidden or [])

    def read_visible(prompt: str) -> str:
        outcome.visible_prompts.append(prompt)
        return visible_answers.pop(0)

    def read_hidden(prompt: str) -> str:
        outcome.hidden_prompts.append(prompt)
        return hidden_answers.pop(0)

    stdout, stderr = io.StringIO(), io.StringIO()
    stream = io.BytesIO(stdin if isinstance(stdin, bytes) else stdin.encode("utf-8"))
    outcome.code = setup_module.run(
        argv,
        stdin=stream,
        stdout=stdout,
        stderr=stderr,
        environ=outcome.environ,
        is_terminal=lambda: terminal,
        read_visible=read_visible,
        read_hidden=read_hidden,
    )
    outcome.stdout, outcome.stderr = stdout.getvalue(), stderr.getvalue()
    assert not visible_answers and not hidden_answers, "an injected answer was never asked for"
    return outcome


def tree(root: Path) -> dict[str, bytes | None]:
    """Every file (its bytes) and directory (None) below `root`, by relative POSIX path."""
    found: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        found[path.relative_to(root).as_posix()] = path.read_bytes() if path.is_file() else None
    return found


def config_path(home: Path) -> Path:
    return home / ".config" / "sec-rag" / "client.json"


def token_path(home: Path) -> Path:
    return home / ".config" / "sec-rag" / "token"


def skill_tree_names(root: str) -> set[str]:
    source = skill_install.bundled_skill_dir()
    names = {f"{root}/{name}" for name in skill_install.skill_files(source)}
    names.add(f"{root}/{skill_install.MARKER_NAME}")
    return names


def parents_of(names: set[str]) -> set[str]:
    found = set()
    for name in names:
        parts = name.split("/")
        found.update("/".join(parts[:i]) for i in range(1, len(parts)))
    return found


@pytest.fixture
def agent_home(isolated_home) -> Path:
    """A home with one `.claude` and one `.codex` directory: two agents to detect."""
    (isolated_home / ".claude").mkdir()
    (isolated_home / ".codex").mkdir()
    return isolated_home


@pytest.fixture
def working_service(service):
    serve_like_the_service(service)
    return service


def noninteractive(service, *extra: str) -> list[str]:
    return ["--base-url", service.url, "--token-stdin", *extra]


def first_run(home: Path, service, **kwargs) -> Outcome:
    """The valid case every negative case below changes in one place."""
    return execute(home, noninteractive(service), stdin=TOKEN + "\n", **kwargs)


# --- the non-interactive happy path ---------------------------------------------------------


def test_happy_path_writes_exactly_the_configuration_the_token_and_both_skills(
    agent_home, working_service
):
    before = tree(agent_home)

    outcome = first_run(agent_home, working_service)

    assert outcome.code == 0
    assert outcome.stderr == ""
    added = set(tree(agent_home)) - set(before)
    files = {
        ".config/sec-rag/client.json",
        ".config/sec-rag/token",
        *skill_tree_names(".claude/skills/sec-rag"),
        *skill_tree_names(".agents/skills/sec-rag"),
    }
    expected_directories = parents_of(files) - set(before)
    assert added == files | expected_directories
    assert json.loads(config_path(agent_home).read_text("utf-8")) == {
        "version": 1,
        "base_url": working_service.url,
        "token_file": str(token_path(agent_home)),
        "request_timeout_seconds": 120,
    }
    assert Path(json.loads(config_path(agent_home).read_text("utf-8"))["token_file"]).is_absolute()
    assert token_path(agent_home).read_bytes() == TOKEN.encode() + b"\n"


def test_happy_path_result_object_has_exactly_the_documented_fields(agent_home, working_service):
    outcome = first_run(agent_home, working_service)

    result = outcome.result
    assert set(result) == RESULT_FIELDS
    assert result["version"] == 1
    assert result["client_version"] == sec_rag_client.__version__
    assert result["ok"] is True
    assert result["problem"] is None
    assert result["configuration"] == {
        "action": "create",
        "path": str(config_path(agent_home)),
        "source": "default",
    }
    assert result["token"] == {
        "action": "create",
        "path": str(token_path(agent_home)),
        "protection": PROTECTION,
    }
    assert {entry["target"]: entry for entry in result["skills"]} == {
        "agents": {
            "target": "agents",
            "action": "create",
            "directory": str(agent_home / ".agents" / "skills" / "sec-rag"),
        },
        "claude": {
            "target": "claude",
            "action": "create",
            "directory": str(agent_home / ".claude" / "skills" / "sec-rag"),
        },
    }
    assert len(result["skills"]) == 2
    assert set(result["doctor"]) == DOCTOR_FIELDS
    assert result["doctor"]["token_accepted"] is True
    assert result["doctor"]["problem"] is None


def test_the_check_costs_exactly_one_request_with_the_new_token(agent_home, working_service):
    first_run(agent_home, working_service)

    (request,) = working_service.requests
    assert request.header("Authorization") == f"Bearer {TOKEN}"


def test_agent_memory_and_settings_files_are_never_touched(agent_home, working_service):
    for name, text in SHARED_FILES.items():
        path = agent_home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    before = {name: (agent_home / name).read_bytes() for name in SHARED_FILES}

    outcome = first_run(agent_home, working_service)

    assert outcome.code == 0
    assert {name: (agent_home / name).read_bytes() for name in SHARED_FILES} == before


# --- running again, an existing token, replacement ------------------------------------------


def test_a_second_run_keeps_the_configuration_and_token_bytes(agent_home, working_service):
    first_run(agent_home, working_service)
    config_bytes = config_path(agent_home).read_bytes()
    token_bytes = token_path(agent_home).read_bytes()

    again = execute(agent_home, ["--base-url", working_service.url])

    assert again.code == 0
    assert config_path(agent_home).read_bytes() == config_bytes
    assert token_path(agent_home).read_bytes() == token_bytes
    assert again.result["configuration"]["action"] == "keep"
    assert again.result["token"]["action"] == "keep"
    assert {entry["action"] for entry in again.result["skills"]} == {"update"}
    assert len(working_service.requests) == 2  # one per run


def test_a_second_run_without_any_option_keeps_everything(agent_home, working_service):
    first_run(agent_home, working_service)
    before = tree(agent_home)

    again = execute(agent_home, [])

    assert again.code == 0
    assert tree(agent_home) == before
    assert again.result["configuration"]["action"] == "keep"


def test_an_existing_token_with_token_stdin_needs_replace_token(agent_home, working_service):
    first_run(agent_home, working_service)
    before = tree(agent_home)
    requests_before = len(working_service.requests)

    outcome = execute(agent_home, noninteractive(working_service), stdin=OTHER_TOKEN + "\n")

    assert outcome.code == 2
    assert tree(agent_home) == before
    assert len(working_service.requests) == requests_before
    assert outcome.result["ok"] is False
    assert OTHER_TOKEN not in outcome.everything_printed


def test_replace_token_replaces_the_token_and_the_old_one_is_gone(agent_home, working_service):
    first_run(agent_home, working_service)
    serve_like_the_service(working_service, accepted=OTHER_TOKEN)

    outcome = execute(
        agent_home, noninteractive(working_service, "--replace-token"), stdin=OTHER_TOKEN + "\n"
    )

    assert outcome.code == 0
    assert outcome.result["token"]["action"] == "replace"
    assert outcome.result["configuration"]["action"] == "keep"
    assert token_path(agent_home).read_bytes() == OTHER_TOKEN.encode() + b"\n"
    assert all(TOKEN.encode() not in data for data in tree(agent_home).values() if data)
    assert working_service.requests[-1].header("Authorization") == f"Bearer {OTHER_TOKEN}"


def test_replacing_a_token_with_the_same_token_changes_no_byte(agent_home, working_service):
    first_run(agent_home, working_service)
    token_path(agent_home).write_bytes(b"\xef\xbb\xbf" + TOKEN.encode() + b"\r\n")
    before = token_path(agent_home).read_bytes()

    outcome = execute(
        agent_home, noninteractive(working_service, "--replace-token"), stdin=TOKEN + "\n"
    )

    assert outcome.code == 0
    assert outcome.result["token"]["action"] == "keep"
    assert token_path(agent_home).read_bytes() == before


def test_replace_token_without_a_token_source_is_exit_2(agent_home, working_service):
    first_run(agent_home, working_service)
    before = tree(agent_home)

    outcome = execute(agent_home, ["--replace-token"])

    assert outcome.code == 2
    assert tree(agent_home) == before
    assert "--replace-token needs a new token" in outcome.stderr
    assert "--token-stdin" in outcome.stderr


@pytest.mark.parametrize(
    "damage",
    [
        lambda path: path.unlink(),
        lambda path: path.write_bytes(b""),
        lambda path: path.write_bytes(b"two words\n"),
        lambda path: path.write_bytes(b"\xff\xfe\xfa\n"),
    ],
    ids=["missing", "empty", "not one token", "not text"],
)
def test_a_token_file_that_is_not_one_token_counts_as_absent(agent_home, working_service, damage):
    first_run(agent_home, working_service)
    damage(token_path(agent_home))

    outcome = execute(agent_home, noninteractive(working_service), stdin=TOKEN + "\n")

    assert outcome.code == 0
    assert outcome.result["token"]["action"] == "create"
    assert token_path(agent_home).read_bytes() == TOKEN.encode() + b"\n"


# --- prompts ---------------------------------------------------------------------------------


def test_base_url_and_token_by_prompt(agent_home, working_service):
    outcome = execute(
        agent_home,
        [],
        terminal=True,
        visible=[working_service.url],
        hidden=[TOKEN],
    )

    assert outcome.code == 0
    assert outcome.result["token"]["action"] == "create"
    assert json.loads(config_path(agent_home).read_text("utf-8"))["base_url"] == working_service.url
    assert token_path(agent_home).read_bytes() == TOKEN.encode() + b"\n"
    assert len(outcome.visible_prompts) == len(outcome.hidden_prompts) == 1
    assert TOKEN not in outcome.everything_printed
    assert TOKEN not in "".join(outcome.visible_prompts + outcome.hidden_prompts)


def test_enter_keeps_an_existing_base_url_and_an_existing_token(agent_home, working_service):
    first_run(agent_home, working_service)
    before = tree(agent_home)

    outcome = execute(agent_home, [], terminal=True, visible=[""], hidden=[""])

    assert outcome.code == 0
    assert working_service.url in outcome.visible_prompts[0]  # the default is offered
    assert outcome.result["configuration"]["action"] == "keep"
    assert outcome.result["token"]["action"] == "keep"
    assert config_path(agent_home).read_bytes() == before[".config/sec-rag/client.json"]
    assert token_path(agent_home).read_bytes() == before[".config/sec-rag/token"]


def test_a_typed_base_url_at_the_prompt_updates_the_configuration(agent_home, working_service):
    first_run(agent_home, working_service)
    other = working_service.url + "/prefix"

    outcome = execute(agent_home, [], terminal=True, visible=[other], hidden=[""])

    assert outcome.result["configuration"]["action"] == "update"
    assert json.loads(config_path(agent_home).read_text("utf-8"))["base_url"] == other


def test_a_typed_token_at_the_prompt_replaces_an_existing_one(agent_home, working_service):
    first_run(agent_home, working_service)
    serve_like_the_service(working_service, accepted=OTHER_TOKEN)

    outcome = execute(agent_home, [], terminal=True, visible=[""], hidden=[OTHER_TOKEN])

    assert outcome.code == 0
    assert outcome.result["token"]["action"] == "replace"
    assert token_path(agent_home).read_bytes() == OTHER_TOKEN.encode() + b"\n"


def test_an_empty_hidden_answer_with_replace_token_is_exit_2(agent_home, working_service):
    first_run(agent_home, working_service)
    before = tree(agent_home)

    outcome = execute(agent_home, ["--replace-token"], terminal=True, visible=[""], hidden=[""])

    assert outcome.code == 2
    assert tree(agent_home) == before


def test_the_base_url_option_skips_its_prompt(agent_home, working_service):
    outcome = execute(
        agent_home, ["--base-url", working_service.url], terminal=True, hidden=[TOKEN]
    )

    assert outcome.code == 0
    assert outcome.visible_prompts == []


def test_token_stdin_on_a_terminal_still_uses_the_hidden_prompt(agent_home, working_service):
    outcome = execute(
        agent_home,
        noninteractive(working_service),
        stdin=OTHER_TOKEN + "\n",
        terminal=True,
        hidden=[TOKEN],
    )

    assert outcome.code == 0
    assert token_path(agent_home).read_bytes() == TOKEN.encode() + b"\n"


@pytest.mark.parametrize("which", ["base_url", "token"])
def test_an_empty_answer_with_nothing_to_keep_is_exit_2_and_writes_nothing(
    agent_home, working_service, which
):
    argv = ["--base-url", working_service.url] if which == "token" else []
    outcome = execute(
        agent_home,
        argv,
        terminal=True,
        visible=[] if which == "token" else [""],
        hidden=[""] if which == "token" else [],
    )

    assert outcome.code == 2
    assert not config_path(agent_home).parent.exists()
    assert working_service.requests == []


@pytest.mark.parametrize(
    ("which", "advice"),
    [("base_url", "--base-url"), ("token", "--token-stdin")],
)
def test_an_empty_answer_in_a_terminal_says_so_and_does_not_send_the_person_to_a_terminal(
    agent_home, working_service, which, advice
):
    argv = ["--base-url", working_service.url] if which == "token" else []
    outcome = execute(
        agent_home,
        argv,
        terminal=True,
        visible=[] if which == "token" else [""],
        hidden=[""] if which == "token" else [],
    )

    assert outcome.code == 2
    assert "empty answer" in outcome.stderr
    assert "type the" in outcome.stderr
    assert advice in outcome.stderr
    assert "in a terminal" not in outcome.stderr
    assert "in a terminal" not in outcome.result["problem"]


@pytest.mark.parametrize(
    ("argv", "stdin", "advice"),
    [
        (["--token-stdin"], TOKEN + "\n", "run setup in a terminal to be asked"),
        (["--base-url", "{url}"], "", "run setup in a terminal to be asked"),
    ],
    ids=["no base URL", "no token source"],
)
def test_without_a_terminal_the_missing_value_message_still_offers_a_terminal(
    agent_home, working_service, argv, stdin, advice
):
    argv = [working_service.url if part == "{url}" else part for part in argv]

    outcome = execute(agent_home, argv, stdin=stdin)

    assert outcome.code == 2
    assert advice in outcome.stderr
    assert "empty answer" not in outcome.stderr
    assert advice in outcome.result["problem"]


@pytest.mark.parametrize(
    ("argv", "stdin", "named"),
    [
        (["--token-stdin"], TOKEN + "\n", "--base-url"),
        (["--base-url", "{url}"], "", "--token-stdin"),
    ],
    ids=["no base URL", "no token source"],
)
def test_without_a_terminal_a_missing_value_is_exit_2_naming_the_option(
    agent_home, working_service, argv, stdin, named
):
    argv = [working_service.url if part == "{url}" else part for part in argv]

    outcome = execute(agent_home, argv, stdin=stdin)

    assert outcome.code == 2
    assert named in outcome.stderr
    assert not config_path(agent_home).parent.exists()
    assert outcome.result["ok"] is False
    assert (outcome.result["configuration"], outcome.result["token"], outcome.result["doctor"]) == (
        None,
        None,
        None,
    )
    assert working_service.requests == []


def test_without_a_terminal_the_stdin_is_not_read_unless_token_stdin_is_given(
    agent_home, working_service
):
    outcome = execute(agent_home, ["--base-url", working_service.url], stdin=TOKEN + "\n")

    assert outcome.code == 2
    assert not token_path(agent_home).exists()


def test_without_a_terminal_a_base_url_is_kept_from_the_existing_configuration(
    agent_home, working_service
):
    first_run(agent_home, working_service)

    outcome = execute(agent_home, ["--token-stdin", "--replace-token"], stdin=OTHER_TOKEN + "\n")

    assert outcome.result["configuration"]["action"] == "keep"
    assert outcome.result["token"]["action"] == "replace"


# --- invalid input: exit 2, nothing written, nothing echoed ----------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "http://example.com",
        "http://example.com:8080/v1",
        "https://user:pw-9x3k@example.com",
        "https://example.com/?q=zq81",
        "https://example.com/#frag-zq81",
        "ftp://example.com",
        "example.com",
        "",
    ],
)
def test_an_invalid_base_url_is_exit_2_with_nothing_written_and_no_echo(
    agent_home, working_service, base_url
):
    before = tree(agent_home)

    outcome = execute(agent_home, ["--base-url", base_url, "--token-stdin"], stdin=TOKEN + "\n")

    assert outcome.code == 2
    assert tree(agent_home) == before
    assert working_service.requests == []
    for part in ("pw-9x3k", "zq81", "example.com"):
        assert part not in outcome.everything_printed
    assert TOKEN not in outcome.everything_printed


@pytest.mark.parametrize(
    "base_url", ["http://localhost:8080", "http://[::1]:9", "https://a.example"]
)
def test_https_or_a_loopback_host_is_a_valid_base_url(agent_home, base_url, monkeypatch):
    """Only the configuration step is under test, so the check of the service is replaced: no
    request leaves the test (the https host would be looked up in the DNS, a loopback port
    belongs to whatever runs on the machine). The URL grammar itself is tested in test_config.py."""
    from sec_rag_client import setup as setup_module

    calls: list[Mapping[str, str]] = []

    def passing_check(environ):
        calls.append(environ)
        return {name: None for name in DOCTOR_FIELDS}, 0

    monkeypatch.setattr(setup_module, "diagnose", passing_check)

    outcome = execute(
        agent_home, ["--base-url", base_url, "--token-stdin", "--no-skill"], stdin=TOKEN + "\n"
    )

    assert outcome.code == 0
    assert len(calls) == 1
    assert outcome.result["configuration"]["action"] == "create"
    assert json.loads(config_path(agent_home).read_text("utf-8"))["base_url"] == base_url


@pytest.mark.parametrize(
    "token_line",
    [
        "has a space",
        "comma,inside",
        'quote"inside',
        "tab\tinside",
        "",
        " ",
        "x" * 5000,
        "tökén",
    ],
    ids=[
        "space",
        "comma",
        "quote",
        "tab",
        "empty",
        "blank",
        "very long",
        "not ascii",
    ],
)
def test_a_token_that_breaks_the_grammar_is_exit_2_with_nothing_written_and_no_echo(
    agent_home, working_service, token_line
):
    before = tree(agent_home)

    outcome = execute(
        agent_home, noninteractive(working_service), stdin=token_line.encode("utf-8") + b"\n"
    )

    assert outcome.code == 2
    assert tree(agent_home) == before
    assert working_service.requests == []
    if token_line.strip():
        assert token_line not in outcome.everything_printed


def test_only_the_first_line_of_stdin_is_the_token(agent_home, working_service):
    outcome = execute(
        agent_home, noninteractive(working_service), stdin=TOKEN + "\nsecond line, ignored\n"
    )

    assert outcome.code == 0
    assert token_path(agent_home).read_bytes() == TOKEN.encode() + b"\n"


def test_a_token_that_is_not_utf8_is_exit_2(agent_home, working_service):
    outcome = execute(agent_home, noninteractive(working_service), stdin=b"\xff\xfe-token\n")

    assert outcome.code == 2
    assert not config_path(agent_home).parent.exists()


def test_a_token_that_breaks_the_grammar_at_the_prompt_is_exit_2_and_not_echoed(
    agent_home, working_service
):
    outcome = execute(
        agent_home,
        ["--base-url", working_service.url],
        terminal=True,
        hidden=["bad token-zz81"],
    )

    assert outcome.code == 2
    assert "zz81" not in outcome.everything_printed
    assert not config_path(agent_home).parent.exists()


@pytest.mark.parametrize("seconds", ["0", "-1", "abc", "nan", "inf", ""])
def test_an_invalid_timeout_is_exit_2_with_nothing_written(agent_home, working_service, seconds):
    outcome = execute(
        agent_home,
        [*noninteractive(working_service), "--request-timeout-seconds", seconds],
        stdin=TOKEN + "\n",
    )

    assert outcome.code == 2
    assert not config_path(agent_home).parent.exists()


@pytest.mark.parametrize(("text", "value"), [("30", 30), ("1.5", 1.5)])
def test_the_timeout_option_sets_the_configuration_value(agent_home, working_service, text, value):
    outcome = execute(
        agent_home,
        [*noninteractive(working_service), "--request-timeout-seconds", text],
        stdin=TOKEN + "\n",
    )

    assert outcome.code == 0
    document = json.loads(config_path(agent_home).read_text("utf-8"))
    assert document["request_timeout_seconds"] == value


def test_an_existing_timeout_is_kept_and_the_option_changes_it(agent_home, working_service):
    first_run(agent_home, working_service)
    document = json.loads(config_path(agent_home).read_text("utf-8"))
    document["request_timeout_seconds"] = 77
    config_path(agent_home).write_text(json.dumps(document), encoding="utf-8")

    kept = execute(agent_home, [])
    assert kept.result["configuration"]["action"] == "keep"
    changed = execute(agent_home, ["--request-timeout-seconds", "80"])
    assert changed.result["configuration"]["action"] == "update"
    assert json.loads(config_path(agent_home).read_text("utf-8"))["request_timeout_seconds"] == 80


def test_the_timeout_option_of_a_second_run_overrides_the_value_of_the_first(
    agent_home, working_service
):
    first_run(agent_home, working_service)
    assert json.loads(config_path(agent_home).read_text("utf-8"))["request_timeout_seconds"] == 120

    second = execute(agent_home, ["--request-timeout-seconds", "45"])

    assert second.code == 0
    assert json.loads(config_path(agent_home).read_text("utf-8"))["request_timeout_seconds"] == 45


@pytest.mark.parametrize(
    "argv",
    [
        ["--token", TOKEN],
        [f"--token={TOKEN}"],
        ["--token-stdin", TOKEN],
        [f"--token-stdin={TOKEN}"],
        [f"--replace-token={TOKEN}"],
        [f"--no-skill={TOKEN}"],
        [TOKEN],
        ["--target", TOKEN],
        ["--base-url"],
        ["--no-such-option"],
    ],
    ids=[
        "token option",
        "token option with equals",
        "token positional",
        "token as the value of --token-stdin",
        "token as the value of --replace-token",
        "token as the value of --no-skill",
        "bare",
        "target",
        "no value",
        "unknown",
    ],
)
def test_a_command_line_error_is_exit_2_and_never_repeats_what_was_typed(agent_home, argv):
    before = tree(agent_home)

    outcome = execute(agent_home, argv, stdin=TOKEN + "\n")

    assert outcome.code == 2
    assert tree(agent_home) == before
    assert TOKEN not in outcome.everything_printed


def test_a_token_glued_to_the_help_flag_is_never_repeated(agent_home):
    """argparse reads `-h<text>` as the help flag followed by more flags; the version decides
    whether it prints the help (exit 0) or refuses the rest (exit 2). Either way the text stays
    unseen and nothing is written."""
    before = tree(agent_home)

    outcome = execute(agent_home, [f"-h{TOKEN}"], stdin=TOKEN + "\n")

    assert outcome.code in (0, 2)
    assert tree(agent_home) == before
    assert TOKEN not in outcome.everything_printed


def test_a_relative_override_path_is_exit_2(agent_home, working_service):
    outcome = first_run(
        agent_home, working_service, environ={"SEC_RAG_CLIENT_CONFIG": "relative/client.json"}
    )

    assert outcome.code == 2
    assert not (agent_home / ".config").exists()
    assert working_service.requests == []


# --- an existing configuration or a directory that cannot be used: exit 1 ---------------------


def write_config(home: Path, text: str | bytes) -> bytes:
    path = config_path(home)
    path.parent.mkdir(parents=True)
    data = text if isinstance(text, bytes) else text.encode("utf-8")
    path.write_bytes(data)
    return data


def valid_document(home: Path, base_url: str) -> dict[str, Any]:
    return {
        "version": 1,
        "base_url": base_url,
        "token_file": str(token_path(home)),
        "request_timeout_seconds": 5,
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda d: "not json",
        lambda d: "[]",
        lambda d: b"\xff\xfe",
        lambda d: {k: v for k, v in d.items() if k != "token_file"},
        lambda d: {**d, "extra": 1},
        lambda d: {**d, "version": 2},
        lambda d: {**d, "token_file": "relative-token"},
        lambda d: {**d, "base_url": "http://example.com"},
        lambda d: {**d, "request_timeout_seconds": 0},
    ],
    ids=[
        "not json",
        "array",
        "not text",
        "missing key",
        "unknown key",
        "wrong version",
        "relative token_file",
        "plain http",
        "timeout",
    ],
)
def test_an_existing_configuration_that_does_not_load_is_refused_and_left_alone(
    agent_home, working_service, change
):
    changed = change(valid_document(agent_home, working_service.url))
    original = write_config(
        agent_home, changed if isinstance(changed, str | bytes) else json.dumps(changed)
    )
    before = tree(agent_home)

    outcome = first_run(agent_home, working_service)

    assert outcome.code == 1
    assert config_path(agent_home).read_bytes() == original
    assert tree(agent_home) == before
    assert working_service.requests == []
    assert outcome.result["ok"] is False
    assert outcome.result["configuration"] is None
    assert "fix or delete" in outcome.stderr
    assert TOKEN not in outcome.everything_printed


@pytest.mark.parametrize("blocked", [".config", ".config/sec-rag"])
def test_a_regular_file_where_the_configuration_directory_should_be_is_exit_1(
    agent_home, working_service, blocked
):
    blocker = agent_home / blocked
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text("not a directory", encoding="utf-8")
    before = tree(agent_home)

    outcome = first_run(agent_home, working_service)

    assert outcome.code == 1
    assert tree(agent_home) == before
    assert working_service.requests == []
    assert outcome.result["configuration"] is None
    assert outcome.result["doctor"] is None


def test_a_relative_home_is_exit_1_with_nothing_written(working_service, tmp_path, monkeypatch):
    # A relative home resolves against the working directory: make that directory the one whose
    # contents are compared, so a file written there cannot go unseen (or into the checkout).
    monkeypatch.chdir(tmp_path)
    before = tree(tmp_path)

    outcome = execute(
        tmp_path,
        noninteractive(working_service),
        stdin=TOKEN + "\n",
        environ={"HOME": "relative-home", "USERPROFILE": "relative-home"},
    )

    assert outcome.code == 1
    assert tree(tmp_path) == before
    assert working_service.requests == []


def test_a_failed_configuration_write_leaves_no_configuration_naming_a_missing_token_file(
    agent_home, working_service, monkeypatch
):
    from sec_rag_client import config

    def failing(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(config, "save_config", failing)

    outcome = first_run(agent_home, working_service)

    assert outcome.code == 1
    assert not config_path(agent_home).exists()
    assert outcome.result["token"] is not None  # the token was written first
    assert outcome.result["configuration"] is None
    assert outcome.result["skills"] == []
    assert outcome.result["doctor"] is None
    assert working_service.requests == []


def test_a_failed_token_write_writes_no_configuration(agent_home, working_service, monkeypatch):
    from sec_rag_client import config

    def failing(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(config, "save_token", failing)

    outcome = first_run(agent_home, working_service)

    assert outcome.code == 1
    assert not (agent_home / ".config").exists()
    assert outcome.result["token"] is None


# --- skills and the check --------------------------------------------------------------------


def foreign_skill_directory(home: Path, root: str) -> bytes:
    directory = home / root / "skills" / "sec-rag"
    directory.mkdir(parents=True)
    (directory / "mine.txt").write_text("not created by sec-rag", encoding="utf-8")
    return b"not created by sec-rag"


def test_a_refused_skill_target_with_a_passing_check_is_exit_1_and_the_files_are_written(
    agent_home, working_service
):
    foreign = foreign_skill_directory(agent_home, ".claude")

    outcome = first_run(agent_home, working_service)

    assert outcome.code == 1
    result = outcome.result
    assert result["ok"] is False
    assert result["problem"] is not None
    assert {entry["target"]: entry["action"] for entry in result["skills"]} == {
        "claude": "refused",
        "agents": "create",
    }
    assert result["doctor"]["token_accepted"] is True
    assert config_path(agent_home).is_file() and token_path(agent_home).is_file()
    # never --force: the foreign directory is intact and was not replaced
    claude_skill = agent_home / ".claude" / "skills" / "sec-rag"
    assert sorted(path.name for path in claude_skill.iterdir()) == ["mine.txt"]
    assert (claude_skill / "mine.txt").read_bytes() == foreign
    assert len(working_service.requests) == 1


@pytest.mark.parametrize(
    ("reply", "code", "field"),
    [
        (
            lambda service: service.reply_json(401, REJECTED),
            5,
            {"service_reachable": True, "token_accepted": False},
        ),
        (
            lambda service: service.reply_json(429, envelope("rate_limited", "rate_limited")),
            6,
            {"service_reachable": True, "token_accepted": True},
        ),
        (
            lambda service: service.reply_json(400, ROUTE_REJECTION),
            3,
            {"service_reachable": True, "token_accepted": None},
        ),
        (
            lambda service: service.reply_json(200, envelope("ok", None)),
            4,
            {"service_reachable": True, "token_accepted": None},
        ),
    ],
    ids=["authentication_error", "rate_limited", "wrong path", "unexpected answer"],
)
def test_a_failed_check_gives_its_code_and_keeps_the_files_and_the_skills(
    agent_home, service, reply, code, field
):
    reply(service)
    reached = len(service.requests)

    outcome = first_run(agent_home, service)

    assert outcome.code == code
    result = outcome.result
    assert result["ok"] is False
    assert result["problem"] is not None
    assert {key: result["doctor"][key] for key in field} == field
    assert result["configuration"]["action"] == "create"
    assert result["token"]["action"] == "create"
    assert {entry["action"] for entry in result["skills"]} == {"create"}
    assert config_path(agent_home).is_file() and token_path(agent_home).is_file()
    assert (agent_home / ".claude" / "skills" / "sec-rag" / "SKILL.md").is_file()
    assert len(service.requests) == reached + 1


def test_an_unreachable_service_is_exit_7_with_the_files_kept(agent_home):
    outcome = execute(
        agent_home,
        ["--base-url", unused_loopback_url(), "--token-stdin"],
        stdin=TOKEN + "\n",
    )

    assert outcome.code == 7
    assert outcome.result["doctor"]["service_reachable"] is False
    assert outcome.result["configuration"]["action"] == "create"
    assert config_path(agent_home).is_file() and token_path(agent_home).is_file()
    assert {entry["action"] for entry in outcome.result["skills"]} == {"create"}


def test_the_corrected_address_updates_the_configuration_on_the_next_run(
    agent_home, working_service
):
    execute(agent_home, ["--base-url", unused_loopback_url(), "--token-stdin"], stdin=TOKEN + "\n")

    outcome = execute(agent_home, ["--base-url", working_service.url])

    assert outcome.code == 0
    assert outcome.result["configuration"]["action"] == "update"
    assert outcome.result["token"]["action"] == "keep"


def test_a_refused_skill_and_a_failed_check_give_the_check_code(agent_home, service):
    service.reply_json(401, REJECTED)
    foreign_skill_directory(agent_home, ".agents")

    outcome = first_run(agent_home, service)

    assert outcome.code == 5
    assert {entry["target"]: entry["action"] for entry in outcome.result["skills"]}[
        "agents"
    ] == "refused"


def test_no_detected_agent_is_not_a_failure(isolated_home, working_service):
    outcome = first_run(isolated_home, working_service)

    assert outcome.code == 0
    assert outcome.result["skills"] == []
    assert outcome.result["ok"] is True
    assert "--target" in outcome.stderr
    assert not (isolated_home / ".claude").exists()
    assert not (isolated_home / ".agents").exists()


def test_no_skill_installs_nothing_even_where_agents_are_detected(agent_home, working_service):
    before = set(tree(agent_home))

    outcome = execute(agent_home, noninteractive(working_service, "--no-skill"), stdin=TOKEN + "\n")

    assert outcome.code == 0
    assert outcome.result["skills"] == []
    assert set(tree(agent_home)) - before == {
        ".config",
        ".config/sec-rag",
        ".config/sec-rag/client.json",
        ".config/sec-rag/token",
    }


def test_repeated_targets_install_each_target_once_and_need_no_detection(
    isolated_home, working_service
):
    outcome = execute(
        isolated_home,
        noninteractive(
            working_service, "--target", "claude", "--target", "agents", "--target", "claude"
        ),
        stdin=TOKEN + "\n",
    )

    assert outcome.code == 0
    assert [entry["target"] for entry in outcome.result["skills"]] == ["claude", "agents"]
    assert (isolated_home / ".claude" / "skills" / "sec-rag" / "SKILL.md").is_file()
    assert (isolated_home / ".agents" / "skills" / "sec-rag" / "SKILL.md").is_file()


def test_a_target_option_replaces_detection(agent_home, working_service):
    outcome = execute(
        agent_home, noninteractive(working_service, "--target", "agents"), stdin=TOKEN + "\n"
    )

    assert [entry["target"] for entry in outcome.result["skills"]] == ["agents"]
    assert not (agent_home / ".claude" / "skills").exists()


def test_setup_never_passes_force(agent_home, working_service, monkeypatch):
    seen = []
    real = skill_install.install

    def spy(home, target, **kwargs):
        seen.append(kwargs)
        return real(home, target, **kwargs)

    monkeypatch.setattr(skill_install, "install", spy)

    first_run(agent_home, working_service)

    assert seen and all(not call.get("force", False) for call in seen)
    assert all(not call.get("dry_run", False) for call in seen)


def test_an_unwritable_skill_target_is_reported_as_failed(agent_home, working_service, monkeypatch):
    def failing(home, target, **kwargs):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(skill_install, "install", failing)

    outcome = first_run(agent_home, working_service)

    assert outcome.code == 1
    assert {entry["action"] for entry in outcome.result["skills"]} == {"failed"}
    assert outcome.result["doctor"]["token_accepted"] is True


# --- the override variable and a custom token file -------------------------------------------


def test_the_override_variable_names_where_the_files_are_written(
    agent_home, working_service, tmp_path
):
    override = tmp_path / "elsewhere" / "client.json"

    outcome = first_run(
        agent_home, working_service, environ={"SEC_RAG_CLIENT_CONFIG": str(override)}
    )

    assert outcome.code == 0
    assert outcome.result["configuration"]["source"] == "environment"
    assert outcome.result["configuration"]["path"] == str(override)
    assert json.loads(override.read_text("utf-8"))["token_file"] == str(
        tmp_path / "elsewhere" / "token"
    )
    assert (tmp_path / "elsewhere" / "token").read_bytes() == TOKEN.encode() + b"\n"
    assert not (agent_home / ".config").exists()
    assert len(working_service.requests) == 1


def test_a_custom_token_file_keeps_its_place_and_its_directory_is_not_created(
    agent_home, working_service, tmp_path
):
    custom = tmp_path / "secrets" / "token"
    custom.parent.mkdir()
    write_config(
        agent_home,
        json.dumps({**valid_document(agent_home, working_service.url), "token_file": str(custom)}),
    )

    outcome = execute(agent_home, noninteractive(working_service), stdin=TOKEN + "\n")

    assert outcome.code == 0
    assert outcome.result["token"]["path"] == str(custom)
    assert custom.read_bytes() == TOKEN.encode() + b"\n"
    assert not token_path(agent_home).exists()


def test_a_missing_parent_of_a_custom_token_file_is_exit_1_and_nothing_is_created(
    agent_home, working_service, tmp_path
):
    custom = tmp_path / "absent" / "deeper" / "token"
    original = write_config(
        agent_home,
        json.dumps({**valid_document(agent_home, working_service.url), "token_file": str(custom)}),
    )
    before = tree(agent_home)

    outcome = execute(agent_home, noninteractive(working_service), stdin=TOKEN + "\n")

    assert outcome.code == 1
    assert tree(agent_home) == before
    assert config_path(agent_home).read_bytes() == original
    assert not custom.parent.exists()
    assert working_service.requests == []


# --- the secret boundary ---------------------------------------------------------------------


class RecordingEnvironment(dict):
    """An environment that remembers every name that was read from it."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.read: set[str] = set()

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self.read.add(key)
        return super().__contains__(key)


def scenario_success(home, service):
    return first_run(home, service)


def scenario_prompts(home, service):
    return execute(home, [], terminal=True, visible=[service.url], hidden=[TOKEN])


def scenario_second_run(home, service):
    first_run(home, service)
    return execute(home, [])


def scenario_token_stdin_without_replace(home, service):
    first_run(home, service)
    return execute(home, noninteractive(service), stdin=TOKEN + "\n")


def scenario_replace(home, service):
    first_run(home, service)
    return execute(home, noninteractive(service, "--replace-token"), stdin=TOKEN + "\n")


def scenario_invalid_base_url(home, service):
    return execute(home, ["--base-url", "http://example.com", "--token-stdin"], stdin=TOKEN + "\n")


def scenario_invalid_token(home, service):
    return execute(home, noninteractive(service), stdin=TOKEN + " x\n")


def scenario_no_terminal_no_source(home, service):
    return execute(home, ["--base-url", service.url])


def scenario_unknown_option(home, service):
    return execute(home, ["--token", TOKEN], stdin=TOKEN + "\n")


def scenario_invalid_existing_configuration(home, service):
    write_config(home, "{")
    return first_run(home, service)


def scenario_blocked_directory(home, service):
    (home / ".config").write_text("file", encoding="utf-8")
    return first_run(home, service)


def scenario_refused_skill(home, service):
    foreign_skill_directory(home, ".claude")
    return first_run(home, service)


def scenario_rejected_token(home, service):
    service.reply_json(401, envelope("authentication_error", "authentication_error", message=TOKEN))
    return first_run(home, service)


def scenario_rate_limited(home, service):
    service.reply_json(429, envelope("rate_limited", "rate_limited", message=SERVICE_TEXT))
    return first_run(home, service)


def scenario_unreachable(home, service):
    return execute(home, ["--base-url", unused_loopback_url(), "--token-stdin"], stdin=TOKEN + "\n")


def scenario_echoing_service(home, service):
    service.behavior = lambda handler: send_body(
        handler,
        400,
        json.dumps(
            envelope(
                "invalid_request",
                "invalid_request",
                message=f"{SERVICE_TEXT} {handler.headers['Authorization']}",
            )
        ).encode(),
    )
    return first_run(home, service)


SCENARIOS = [
    scenario_success,
    scenario_prompts,
    scenario_second_run,
    scenario_token_stdin_without_replace,
    scenario_replace,
    scenario_invalid_base_url,
    scenario_invalid_token,
    scenario_no_terminal_no_source,
    scenario_unknown_option,
    scenario_invalid_existing_configuration,
    scenario_blocked_directory,
    scenario_refused_skill,
    scenario_rejected_token,
    scenario_rate_limited,
    scenario_unreachable,
    scenario_echoing_service,
]


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.__name__ for s in SCENARIOS])
def test_the_token_reaches_no_output_argument_or_environment_value(agent_home, service, scenario):
    serve_like_the_service(service)

    outcome = scenario(agent_home, service)

    assert TOKEN not in outcome.stdout
    assert TOKEN not in outcome.stderr
    if scenario is not scenario_unknown_option:  # that one types the token as an option on purpose
        assert all(TOKEN not in argument for argument in outcome.argv)
    assert all(TOKEN not in value for value in outcome.environ.values())
    # nothing from the service is repeated either
    assert SERVICE_TEXT not in outcome.everything_printed


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s.__name__ for s in SCENARIOS])
def test_the_result_object_and_messages_never_repeat_the_base_url(agent_home, service, scenario):
    serve_like_the_service(service)

    outcome = scenario(agent_home, service)

    if outcome.hidden_prompts or outcome.visible_prompts:
        # the prompt may offer an existing base URL; the printed output may not
        assert service.url not in outcome.stdout
    else:
        assert service.url not in outcome.everything_printed
    assert f"127.0.0.1:{service.port}" not in outcome.stdout


def test_only_the_documented_environment_variables_are_read(agent_home, working_service):
    from sec_rag_client import setup as setup_module

    environ = RecordingEnvironment(home_environ(agent_home))
    stdout, stderr = io.StringIO(), io.StringIO()

    code = setup_module.run(
        noninteractive(working_service),
        stdin=io.BytesIO((TOKEN + "\n").encode()),
        stdout=stdout,
        stderr=stderr,
        environ=environ,
        is_terminal=lambda: False,
    )

    assert code == 0
    assert environ.read <= {"SEC_RAG_CLIENT_CONFIG", "HOME", "USERPROFILE"}


def test_no_option_carries_the_token():
    from sec_rag_client import setup as setup_module

    help_text = setup_module.build_parser().format_help()

    assert "--token-stdin" in help_text
    options = {word.strip(",[]") for word in help_text.split() if word.startswith("--")}
    assert not {name for name in options if "token" in name} - {"--token-stdin", "--replace-token"}


# --- the command line, help and the lazy import ----------------------------------------------


def test_setup_is_reached_through_the_command_line(agent_home, working_service):
    stdout, stderr = io.StringIO(), io.StringIO()

    code = commands.run(
        ["setup", *noninteractive(working_service)],
        stdin=io.BytesIO((TOKEN + "\n").encode()),
        stdout=stdout,
        stderr=stderr,
        environ=home_environ(agent_home),
    )

    assert code == 0
    assert json.loads(stdout.getvalue())["ok"] is True


def test_help_lists_the_options_the_files_and_the_exit_codes(run_process):
    completed = run_process("setup", "--help")

    text = completed.stdout.decode()
    assert completed.returncode == 0
    assert completed.stderr == b""
    assert set(re.findall(r"--[a-z][a-z-]*", text)) == {
        "--help",
        "--base-url",
        "--token-stdin",
        "--replace-token",
        "--request-timeout-seconds",
        "--target",
        "--no-skill",
    }
    assert "client.json" in text and "token" in text
    for code in ("0", "1", "2", "3, 4, 5, 6, 7"):
        assert any(line.strip().startswith(code) for line in text.splitlines()), code


def test_help_says_the_timeout_option_overrides_an_existing_value(run_process):
    text = " ".join(run_process("setup", "--help").stdout.decode().split())

    assert (
        "request timeout in seconds; overrides an existing value, which is kept without this "
        "option (a new configuration gets 120)"
    ) in text


def test_the_top_level_help_lists_setup(run_process):
    completed = run_process("--help")

    assert completed.returncode == 0
    assert "setup" in completed.stdout.decode()


@pytest.mark.parametrize("option", ["--no-skill", "--target"])
def test_the_request_commands_do_not_take_the_setup_options(agent_home, option):
    stdout, stderr = io.StringIO(), io.StringIO()
    argv = ["filings", "search", "--output", "json", "--request-json", "-", option]

    code = commands.run(
        argv,
        stdin=io.BytesIO(b"{}"),
        stdout=stdout,
        stderr=stderr,
        environ=home_environ(agent_home),
    )

    assert code == 2


@pytest.mark.parametrize(
    "arguments",
    [
        ["--version"],
        ["doctor"],
        ["schema"],
        ["install-skill", "--target", "claude", "--dry-run"],
        ["filings", "search", "--output", "json", "--request-json", "-"],
    ],
    ids=["version", "doctor", "schema", "install-skill", "request"],
)
def test_the_other_commands_do_not_import_the_setup_module(run_process, arguments):
    code = (
        "import io, sys\n"
        "from sec_rag_client import commands\n"
        "commands.run(sys.argv[1:], stdin=io.BytesIO(b'{}'), stdout=io.StringIO(),\n"
        "             stderr=io.StringIO(), environ={})\n"
        "print('sec_rag_client.setup' in sys.modules)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code, *arguments],
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(CLIENT / "src"), **home_environ(CLIENT)},
        timeout=60,
        check=False,
    )

    assert completed.stdout.decode().strip().splitlines()[-1] == "False", completed.stderr


def test_the_setup_command_imports_it_on_demand():
    code = (
        "import io, sys\n"
        "from sec_rag_client import commands\n"
        "commands.run(['setup', '--help'], stdin=io.BytesIO(b''), stdout=io.StringIO(),\n"
        "             stderr=io.StringIO(), environ={})\n"
        "print('sec_rag_client.setup' in sys.modules)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(CLIENT / "src")},
        timeout=60,
        check=False,
    )

    assert completed.stdout.decode().strip().splitlines()[-1] == "True", completed.stderr


# --- a real process fed through a pipe -------------------------------------------------------


@pytest.mark.parametrize(
    "stdin",
    [
        TOKEN.encode() + b"\r\n",
        b"\xef\xbb\xbf" + TOKEN.encode() + b"\n",
        b"\xef\xbb\xbf" + TOKEN.encode() + b"\r\n",
        TOKEN.encode(),
    ],
    ids=["crlf", "byte order mark", "both", "no line end"],
)
def test_a_real_process_reads_the_token_from_a_pipe_and_writes_lf_without_a_mark(
    agent_home, working_service, run_process, stdin
):
    completed = run_process("setup", *noninteractive(working_service), stdin=stdin)

    assert completed.returncode == 0, completed.stderr
    assert token_path(agent_home).read_bytes() == TOKEN.encode() + b"\n"
    assert json.loads(completed.stdout)["ok"] is True
    assert TOKEN.encode() not in completed.stdout + completed.stderr
    assert (working_service.requests[0]).header("Authorization") == f"Bearer {TOKEN}"
    assert len(working_service.requests) == 1


def test_a_real_process_without_a_terminal_or_token_source_exits_2(
    agent_home, working_service, run_process
):
    completed = run_process("setup", "--base-url", working_service.url, stdin=TOKEN.encode())

    assert completed.returncode == 2
    assert b"--token-stdin" in completed.stderr
    assert TOKEN.encode() not in completed.stdout + completed.stderr
    assert not (agent_home / ".config").exists()


def test_a_real_process_never_receives_the_token_in_its_arguments_or_environment(
    agent_home, working_service, run_process, monkeypatch
):
    seen: dict[str, Any] = {}
    real_run = subprocess.run

    def spy(command, **kwargs):
        seen["command"], seen["env"] = command, kwargs["env"]
        return real_run(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", spy)

    completed = run_process("setup", *noninteractive(working_service), stdin=TOKEN.encode())

    assert completed.returncode == 0
    assert all(TOKEN not in argument for argument in seen["command"])
    assert all(TOKEN not in value for value in seen["env"].values())
