"""The CLI that serves the judge on the subscription, run as a process. A Python script stands
for the CLI and records what it was given; no Claude CLI runs and nothing goes to the network.
"""

from __future__ import annotations

import importlib.machinery
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sec_rag.agent_eval import claude_cli
from sec_rag.agent_eval.agents.claude.loaded_content import PINNED_SDK_VERSION
from sec_rag.agent_eval.claude_cli import ClaudeCli, CliResult, bundled_cli
from sec_rag.errors import ConfigurationError

TOKEN = "sk-ant-oat-test-7d1c"
# Stands for the CLI: writes what it was given to the file named by its first argument and
# prints a result, then ends with exit code 3.
STAND_IN = """\
import json, os, sys, time
record_file, arguments = sys.argv[1], sys.argv[2:]
if "sleep" in arguments:
    time.sleep(30)
system_file = arguments[arguments.index("--system-prompt-file") + 1]
record = {
    "arguments": arguments,
    "environment": dict(os.environ),
    "cwd": os.getcwd(),
    "stdin": sys.stdin.buffer.read().decode("utf-8"),
    "system_prompt": open(system_file, "rb").read().decode("utf-8"),
}
with open(record_file, "w", encoding="utf-8") as file:
    json.dump(record, file)
sys.stdout.buffer.write(json.dumps({"result": "zażółć"}, ensure_ascii=False).encode("utf-8"))
sys.exit(3)
"""


@pytest.fixture(autouse=True)
def variables_of_a_windows_harness(monkeypatch):
    """The session environment is built from variables of the harness process that only Windows
    sets and that the evaluation requires; the other platforms (CI) get stand-ins."""
    for name, value in {
        "SystemRoot": r"C:\Windows",
        "PATHEXT": ".EXE;.CMD",
        "ProgramFiles": r"C:\Program Files",
    }.items():
        if name not in os.environ:
            monkeypatch.setenv(name, value)


@pytest.fixture
def stand_in(tmp_path):
    script = tmp_path / "cli.py"
    script.write_text(STAND_IN, encoding="utf-8")
    record = tmp_path / "record.json"
    return [sys.executable, "-I", str(script), str(record)], record


def cli(executable, timeout=60.0):
    # The harness's environment, with an API key that must not reach the CLI.
    parent = {**os.environ, "ANTHROPIC_API_KEY": "sk-ant-api-must-not-pass"}
    return ClaudeCli(
        api_key=TOKEN, timeout=timeout, executable=executable, parent_environment=parent
    )


def test_the_cli_gets_the_arguments_the_system_prompt_file_and_the_prompt(stand_in):
    executable, record_file = stand_in
    system_prompt = "Judge.\r\nZażółć gęślą jaźń.\n{\"instructions\":{}}\n"

    result = cli(executable).run(
        arguments=["--print", "--tools", ""], system_prompt=system_prompt, prompt="Prompt ż."
    )

    assert result == CliResult(3, '{"result": "zażółć"}')
    record = json.loads(record_file.read_text(encoding="utf-8"))
    assert record["arguments"][:3] == ["--print", "--tools", ""]
    assert record["arguments"][3] == "--system-prompt-file"
    assert len(record["arguments"]) == 5
    # The bytes as given: no line ending is translated, nothing is re-encoded.
    assert record["system_prompt"] == system_prompt
    assert record["stdin"] == "Prompt ż."


def test_the_cli_runs_with_the_token_alone_in_a_directory_that_is_removed(stand_in):
    executable, record_file = stand_in

    cli(executable).run(arguments=[], system_prompt="S\n", prompt="P")

    record = json.loads(record_file.read_text(encoding="utf-8"))
    environment = {name.upper(): value for name, value in record["environment"].items()}
    assert environment["CLAUDE_CODE_OAUTH_TOKEN"] == TOKEN
    assert "ANTHROPIC_API_KEY" not in environment
    config = Path(environment["CLAUDE_CONFIG_DIR"])
    session = config.parent
    assert Path(record["cwd"]).parent == session
    assert not session.exists()


def test_a_request_that_runs_too_long_is_ended(stand_in):
    executable, _ = stand_in

    with pytest.raises(subprocess.TimeoutExpired):
        cli(executable, timeout=1.0).run(arguments=["sleep"], system_prompt="S\n", prompt="P")


# --------------------------------------------------------------------------- the pinned CLI


def test_the_cli_of_the_pinned_sdk_is_found_below_its_package(monkeypatch, tmp_path):
    bundled = tmp_path / "claude_agent_sdk" / "_bundled"
    bundled.mkdir(parents=True)
    (bundled / "claude.exe").write_bytes(b"")
    spec = importlib.machinery.ModuleSpec("claude_agent_sdk", None, is_package=True)
    spec.submodule_search_locations = [str(tmp_path / "claude_agent_sdk")]
    monkeypatch.setattr(claude_cli.importlib.metadata, "version", lambda _: PINNED_SDK_VERSION)
    monkeypatch.setattr(claude_cli.importlib.util, "find_spec", lambda _: spec)

    assert bundled_cli() == bundled / "claude.exe"


def test_another_release_of_the_sdk_is_refused(monkeypatch):
    monkeypatch.setattr(claude_cli.importlib.metadata, "version", lambda _: "0.0.1")

    with pytest.raises(ConfigurationError, match=f"{PINNED_SDK_VERSION} is required, 0.0.1"):
        bundled_cli()


def test_a_missing_sdk_is_refused(monkeypatch):
    def missing(_):
        raise claude_cli.importlib.metadata.PackageNotFoundError

    monkeypatch.setattr(claude_cli.importlib.metadata, "version", missing)

    with pytest.raises(ConfigurationError, match="not installed"):
        bundled_cli()
