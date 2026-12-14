"""One request to a Claude model on the subscription, through the Claude Code CLI in print mode.

Public API
----------
:class:`ClaudeCli` runs, once per request, the CLI that the pinned ``claude-agent-sdk`` bundles
(the release the Claude agent sessions run) with the given command-line arguments, a system
prompt and a prompt, and returns its exit code and what it printed. Each request runs in an
environment of its own, built like that of an agent session without the skill
(:func:`~sec_rag.agent_eval.session_environment.session_environment`): an empty Claude
configuration directory, a home and a temporary directory that are removed afterwards, the
subscription token and nothing else of the harness's environment, so no API key, settings,
memory, plugin or MCP server of the machine reaches the request.

The system prompt goes into a file in that environment, named by ``--system-prompt-file`` (it
is longer than a Windows command line allows); the prompt goes to the CLI's standard input.
What the printed result means is for the caller to read.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from sec_rag.agent_eval.agents.claude.loaded_content import PINNED_SDK_VERSION
from sec_rag.agent_eval.session_environment import ClaudeCredential, session_environment
from sec_rag.errors import ConfigurationError

_SDK_DISTRIBUTION = "claude-agent-sdk"
_SDK_PACKAGE = "claude_agent_sdk"
# Where the SDK keeps the CLI it starts, below its package directory.
_BUNDLED_DIRECTORY = "_bundled"
_CLI_NAMES = ("claude.exe", "claude")
_SYSTEM_PROMPT_FILE = "system-prompt.txt"
SYSTEM_PROMPT_OPTION = "--system-prompt-file"


@dataclass(frozen=True)
class CliResult:
    """How the CLI ended and what it printed on its standard output, read as UTF-8."""

    exit_code: int
    stdout: str


def bundled_cli() -> Path:
    """The CLI of the installed ``claude-agent-sdk``, which must be the pinned release.

    Raises ``ConfigurationError`` when the SDK is missing, of another release, or holds no CLI.
    """
    try:
        version = importlib.metadata.version(_SDK_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        raise ConfigurationError(
            f"{_SDK_DISTRIBUTION} is not installed: run the evaluation in its environment "
            "(`python -m sec_rag.agent_eval.python_environment interpreter` prints its interpreter)"
        ) from None
    if version != PINNED_SDK_VERSION:
        raise ConfigurationError(
            f"{_SDK_DISTRIBUTION} {PINNED_SDK_VERSION} is required, {version} is installed"
        )
    spec = importlib.util.find_spec(_SDK_PACKAGE)
    locations = list(spec.submodule_search_locations or ()) if spec is not None else []
    for location in locations:
        for name in _CLI_NAMES:
            path = Path(location) / _BUNDLED_DIRECTORY / name
            if path.is_file():
                return path
    raise ConfigurationError(f"{_SDK_DISTRIBUTION} {version} holds no bundled CLI")


class ClaudeCli:
    """Runs one request through the CLI with the subscription token ``api_key``.

    ``executable`` is the command that starts the CLI (the bundled one when None);
    ``parent_environment`` is the harness's environment (``os.environ`` when None), of which
    only the names that an agent session inherits are passed on. A request that runs longer
    than ``timeout`` seconds is ended and raises ``subprocess.TimeoutExpired``; a CLI that
    cannot be started raises ``OSError``.
    """

    def __init__(
        self,
        *,
        api_key: str,
        timeout: float,
        executable: Sequence[str] | None = None,
        parent_environment: Mapping[str, str] | None = None,
    ):
        self._credential = ClaudeCredential(api_key)
        self._timeout = timeout
        self._executable = list(executable) if executable else [str(bundled_cli())]
        self._parent_environment = parent_environment

    def run(self, *, arguments: Sequence[str], system_prompt: str, prompt: str) -> CliResult:
        with session_environment(
            self._credential,
            client=None,
            plugin_directory=None,
            service=None,
            skill=False,
            parent_environment=self._parent_environment,
        ) as environment:
            system_file = environment.directory / _SYSTEM_PROMPT_FILE
            # newline="": the text is written as it is, so its bytes are the same in every call.
            system_file.write_text(system_prompt, encoding="utf-8", newline="")
            completed = subprocess.run(
                [*self._executable, *arguments, SYSTEM_PROMPT_OPTION, str(system_file)],
                input=prompt.encode("utf-8"),
                capture_output=True,
                env=environment.variables,
                cwd=environment.working_directory,
                timeout=self._timeout,
                check=False,
            )
        return CliResult(completed.returncode, completed.stdout.decode("utf-8", "replace"))
