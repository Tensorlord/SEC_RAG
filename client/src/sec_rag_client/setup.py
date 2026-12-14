"""`sec-rag setup`: configure the client and install the skill in one command.

A person supplies the two values only a person can: the service address and the caller token. Setup
validates them, writes the token file and the configuration through `config`, installs the skill
for each agent through `skill_install` (never with `--force`), runs the check of `sec-rag doctor`
and prints one result object on stdout. Prompts and messages go to stderr.

The token exists only in the hidden-prompt buffer or the stdin line it is read from, in the token
file and in the one request header of the check. It is in no option, no environment value, no
message and no result field, and every message here is a fixed text that names no value.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, NoReturn

from sec_rag_client import __version__, config, skill_install
from sec_rag_client.config import (
    CONFIG_ENVIRONMENT_VARIABLE,
    ConfigurationError,
    RelativeOverrideError,
    is_token,
    load_config,
    parse_base_url,
    read_token,
    resolve_config_path,
)
from sec_rag_client.diagnosis import diagnose
from sec_rag_client.user_home import HomeDirectoryError, home_directory

COMMAND = "setup"
RESULT_VERSION = 1
# The template for a new configuration: above the service's 95 s deadline. An existing
# file keeps its own value; the loader has no default.
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120
TOKEN_FILE_NAME = "token"
# A token is far shorter; the bound keeps a runaway stdin line out of memory.
MAX_TOKEN_CHARACTERS = 4096
MAX_ANSWER_BYTES = 4096

BASE_URL_PROMPT = "Service base URL"
TOKEN_PROMPT = "Caller token (input is hidden): "
TOKEN_PROMPT_KEEPABLE = "Caller token (input is hidden; Enter keeps the existing token): "

EXIT_OK = 0
EXIT_LOCAL_FAILURE = 1
EXIT_USAGE = 2

# Fixed problem texts: the result's `problem` and the message on stderr.
RELATIVE_OVERRIDE = f"{CONFIG_ENVIRONMENT_VARIABLE} must be an absolute path."
BASE_URL_INVALID = (
    "The base URL is not valid: it must use https (http only for a loopback host) and hold no "
    "credentials, query or fragment."
)
BASE_URL_REQUIRED = (
    "A base URL is required: pass --base-url, or run setup in a terminal to be asked."
)
TOKEN_REQUIRED = (
    "A token is required: pass --token-stdin and send the token on stdin, or run setup in a "
    "terminal to be asked."
)
BASE_URL_EMPTY_ANSWER = (
    "An empty answer was given and there is no base URL to keep: type the base URL at the "
    "prompt, or pass --base-url."
)
TOKEN_EMPTY_ANSWER = (
    "An empty answer was given and there is no token to keep: type the token at the prompt, or "
    "pass --token-stdin and send the token on stdin."
)
TOKEN_INVALID = "The token must be one token of the RFC 6750 token grammar."
TOKEN_EXISTS = (
    "A token already exists: add --replace-token to replace it, or leave out --token-stdin to "
    "keep it. Nothing was changed."
)
REPLACE_WITHOUT_SOURCE = (
    "--replace-token needs a new token: add --token-stdin or run setup in a terminal."
)
HOME_UNUSABLE = (
    "The home directory is not usable: HOME (USERPROFILE on Windows) must be an absolute path."
)
CONFIGURATION_INVALID = (
    "The existing configuration is not valid; fix or delete it. Nothing was changed."
)
TOKEN_DIRECTORY_MISSING = (
    "The directory of the configured token_file does not exist; create it or fix the "
    "configuration. Nothing was changed."
)
TOKEN_NOT_WRITTEN = "The token file cannot be written."
CONFIGURATION_NOT_WRITTEN = "The configuration file cannot be written."
SKILL_PROBLEM = "A skill target was refused or failed; see skills."
CHECK_PROBLEM = "The service check failed; see doctor."
UNEXPECTED_FAILURE = "Setup failed unexpectedly."
NO_AGENT_HINT = (
    "no agent found in the home directory (looked for .claude, .agents and .codex), so no skill "
    "was installed; use --target agents or --target claude, or the Claude Code plugin."
)

HELP_TEXT = """\
Syntax:
  sec-rag setup [--base-url URL] [--token-stdin] [--replace-token]
                [--request-timeout-seconds N] [--target agents|claude]... [--no-skill]

Run it yourself in a terminal; an agent must never run it. It asks for the service base URL and,
with the characters hidden, for the caller token. Without a terminal use --base-url and
--token-stdin (the token is the first line of stdin). The token is never an option or an
environment variable.

Prompts: Enter keeps an existing base URL and an existing token. --replace-token asks for a new
token when one exists. An existing valid configuration is updated in place.

Files written (nothing else; nothing is deleted):
  ~/.config/sec-rag/client.json   the configuration (or the file named by SEC_RAG_CLIENT_CONFIG)
  ~/.config/sec-rag/token         the token file, next to the configuration unless it names another
  ~/.claude/skills/sec-rag, ~/.agents/skills/sec-rag   the skill, for each agent found or --target
It never edits AGENTS.md, CLAUDE.md, settings, hooks, a shell profile or the environment.

stdout is one JSON result object; prompts and messages go to stderr. Setup then makes one request
to the service (the check of `sec-rag doctor`).

Exit codes:
  0  every step succeeded: files written or kept, skills installed (or none found), check passed
  1  a local step was refused or failed: the existing configuration is not valid, the home
     directory is unusable, a file cannot be written, or a skill target was refused or failed
  2  usage or input error, nothing written: unknown option, a missing or invalid base URL or token,
     --token-stdin with an existing token and no --replace-token, a relative
     SEC_RAG_CLIENT_CONFIG
  3, 4, 5, 6, 7  the code of the failed check, as in `sec-rag doctor`; when a skill target was also
     refused, the check code is returned
"""


TARGET_REFUSED = "must be one of: " + ", ".join(skill_install.TARGET_DIRECTORIES)
SECONDS_REFUSED = "must be a positive number"
OPTION_REFUSED = "the option is not used correctly"
COMMAND_LINE_REFUSED = "the command line is not valid"
# The only reasons an option's error may state: the converters above refuse a value with a text
# of their own that holds nothing typed. Any other reason of argparse can quote the typed text.
_STATABLE_REASONS = frozenset({TARGET_REFUSED, SECONDS_REFUSED})


def _target_name(text: str) -> str:
    if text not in skill_install.TARGET_DIRECTORIES:
        raise argparse.ArgumentTypeError(TARGET_REFUSED)
    return text


def _seconds(text: str) -> int | float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(SECONDS_REFUSED) from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(SECONDS_REFUSED)
    return int(value) if value.is_integer() else value


class _Parser(argparse.ArgumentParser):
    """An argument parser whose errors are fixed texts: a mistyped secret stays unseen.

    argparse quotes the typed text in its own sentences (`ignored explicit argument 'x'`, an
    unrecognized argument, an ambiguous option), so no sentence of argparse is printed. An error
    names the option and, for a value the converters above refused, their fixed reason.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, exit_on_error=False, **kwargs)

    def parse_known_args(self, args: Sequence[str] | None = None, namespace: Any = None) -> Any:
        try:
            return super().parse_known_args(args, namespace)
        except argparse.ArgumentError as refusal:
            reason = refusal.message if refusal.message in _STATABLE_REASONS else OPTION_REFUSED
            self._refuse(f"argument {refusal.argument_name}: {reason}; see --help")

    def parse_args(self, args: Sequence[str] | None = None, namespace: Any = None) -> Any:
        parsed, extra = self.parse_known_args(args, namespace)
        if extra:
            self._refuse("unrecognized arguments (not repeated here); see --help")
        return parsed

    def error(self, message: str) -> NoReturn:
        self._refuse(f"{COMMAND_LINE_REFUSED}; see --help")

    def _refuse(self, text: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: error: {text}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="sec-rag setup",
        description=HELP_TEXT,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--base-url", help="the service base URL (https; http only for loopback)")
    parser.add_argument(
        "--token-stdin",
        action="store_true",
        help="read the token from the first line of stdin (without a terminal)",
    )
    parser.add_argument(
        "--replace-token", action="store_true", help="replace an existing token with a new one"
    )
    parser.add_argument(
        "--request-timeout-seconds",
        type=_seconds,
        metavar="N",
        help="request timeout in seconds; overrides an existing value, which is kept without "
        f"this option (a new configuration gets {DEFAULT_REQUEST_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--target",
        type=_target_name,
        action="append",
        metavar="{" + ",".join(skill_install.TARGET_DIRECTORIES) + "}",
        help="install the skill for this agent (repeatable); default: every agent found",
    )
    parser.add_argument("--no-skill", action="store_true", help="do not install the skill")
    return parser


class _Stop(Exception):
    """A step that ends the run with an exit code and a fixed problem text."""

    def __init__(self, code: int, problem: str) -> None:
        super().__init__(problem)
        self.code = code
        self.problem = problem


@dataclass
class _Console:
    stdin: IO[Any]
    stderr: IO[str]
    terminal: bool
    read_visible: Callable[[str], str]
    read_hidden: Callable[[str], str]


@dataclass
class _Existing:
    configuration: config.ClientConfig
    document: dict[str, Any]


def run(
    arguments: Sequence[str],
    *,
    stdin: IO[Any],
    stdout: IO[str],
    stderr: IO[str],
    environ: Mapping[str, str],
    is_terminal: Callable[[], bool] | None = None,
    read_visible: Callable[[str], str] | None = None,
    read_hidden: Callable[[str], str] | None = None,
) -> int:
    """Run `sec-rag setup`; the three optional functions are injected by tests."""
    parser = build_parser()
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            args = parser.parse_args(list(arguments))
    except SystemExit as request:
        return request.code if isinstance(request.code, int) else 0

    console = _Console(
        stdin,
        stderr,
        is_terminal() if is_terminal is not None else _is_terminal(stdin),
        read_visible or _visible_reader(stdin, stderr),
        read_hidden or _hidden_reader(stderr),
    )
    result: dict[str, Any] = {
        "version": RESULT_VERSION,
        "client_version": __version__,
        "ok": False,
        "configuration": None,
        "token": None,
        "skills": [],
        "doctor": None,
        "problem": None,
    }
    try:
        code, problem = _setup(args, console, environ, result)
    except _Stop as stop:
        code, problem = stop.code, stop.problem
    except Exception:
        code, problem = EXIT_LOCAL_FAILURE, UNEXPECTED_FAILURE
    if problem is not None:
        stderr.write(f"sec-rag setup: {problem}\n")
    result["ok"] = code == EXIT_OK
    result["problem"] = problem
    stdout.write(json.dumps(result, allow_nan=False) + "\n")
    return code


def _is_terminal(stream: IO[Any]) -> bool:
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


def _visible_reader(stdin: IO[Any], stderr: IO[str]) -> Callable[[str], str]:
    def read(prompt: str) -> str:
        stderr.write(prompt)
        stderr.flush()
        line = stdin.readline(MAX_ANSWER_BYTES)
        return line.decode("utf-8", errors="replace") if isinstance(line, bytes) else line

    return read


def _hidden_reader(stderr: IO[str]) -> Callable[[str], str]:
    def read(prompt: str) -> str:
        import getpass

        try:
            return getpass.getpass(prompt, stream=stderr)
        except EOFError:
            return ""

    return read


def _setup(
    args: argparse.Namespace, console: _Console, environ: Mapping[str, str], result: dict[str, Any]
) -> tuple[int, str | None]:
    # 1. Everything that needs no disk: a refusal here writes nothing (exit 2).
    typed_base_url = None if args.base_url is None else _checked_base_url(args.base_url)
    if args.replace_token and not (console.terminal or args.token_stdin):
        raise _Stop(EXIT_USAGE, REPLACE_WITHOUT_SOURCE)
    path, source = _configuration_path(environ)
    home = _home_or_none(environ)
    if home is None and not (source == "environment" and args.no_skill):
        raise _Stop(EXIT_LOCAL_FAILURE, HOME_UNUSABLE)

    # 2. The state on disk.
    existing = _load_existing(path, environ)
    token_path = existing.configuration.token_file if existing else path.parent / TOKEN_FILE_NAME
    if existing and token_path.parent != path.parent and not token_path.parent.is_dir():
        # Directories are created only along the default location and next to the configuration.
        raise _Stop(EXIT_LOCAL_FAILURE, TOKEN_DIRECTORY_MISSING)
    try:
        current_token: str | None = read_token(token_path)
    except ConfigurationError:
        current_token = None  # missing, unreadable or not one token: counts as absent

    # 3. The two inputs (exit 2 and nothing written on any problem).
    base_url = typed_base_url or _ask_base_url(existing, console)
    new_token = _new_token(args, console, current_token)
    timeout = _timeout(args, existing)

    # 4. Write: the token file first, the configuration second (exit 1 stops here).
    protection = "inherited" if os.name == "nt" else "owner_only"
    if new_token is None or new_token == current_token:
        token_action = "keep"
    else:
        token_action = "create" if current_token is None else "replace"
        try:
            config.save_token(token_path, new_token)
        except (OSError, ConfigurationError):
            raise _Stop(EXIT_LOCAL_FAILURE, TOKEN_NOT_WRITTEN) from None
    result["token"] = {"action": token_action, "path": str(token_path), "protection": protection}

    document = {
        "version": config.CONFIG_VERSION,
        "base_url": base_url,
        "token_file": os.path.abspath(token_path),
        "request_timeout_seconds": timeout,
    }
    if existing is None:
        configuration_action = "create"
    elif existing.document == document:
        configuration_action = "keep"
    else:
        configuration_action = "update"
    if configuration_action != "keep":
        try:
            config.save_config(
                path,
                base_url=base_url,
                token_file=token_path,
                request_timeout_seconds=timeout,
            )
        except (OSError, ConfigurationError):
            raise _Stop(EXIT_LOCAL_FAILURE, CONFIGURATION_NOT_WRITTEN) from None
    result["configuration"] = {"action": configuration_action, "path": str(path), "source": source}

    # 5. Skills (a failure continues), then the one request of the check.
    skills_failed = _install_skills(args, home, console, result["skills"])
    report, check_code = diagnose(environ)
    result["doctor"] = report
    if check_code != 0:
        return check_code, CHECK_PROBLEM
    if skills_failed:
        return EXIT_LOCAL_FAILURE, SKILL_PROBLEM
    return EXIT_OK, None


def _checked_base_url(value: str) -> str:
    try:
        parse_base_url(value)
    except ConfigurationError:
        raise _Stop(EXIT_USAGE, BASE_URL_INVALID) from None
    return value


def _configuration_path(environ: Mapping[str, str]) -> tuple[Path, str]:
    """The configuration path: the override variable when set and not empty, else the default."""
    try:
        path, overridden = resolve_config_path(environ)
    except RelativeOverrideError:
        raise _Stop(EXIT_USAGE, RELATIVE_OVERRIDE) from None
    except ConfigurationError:
        raise _Stop(EXIT_LOCAL_FAILURE, HOME_UNUSABLE) from None
    return path, "environment" if overridden else "default"


def _home_or_none(environ: Mapping[str, str]) -> Path | None:
    try:
        return home_directory(environ)
    except HomeDirectoryError:
        return None


def _load_existing(path: Path, environ: Mapping[str, str]) -> _Existing | None:
    if not os.path.lexists(path):
        return None
    try:
        configuration = load_config(environ)
        document = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (ConfigurationError, OSError, ValueError):
        raise _Stop(EXIT_LOCAL_FAILURE, CONFIGURATION_INVALID) from None
    return _Existing(configuration, document)


def _ask_base_url(existing: _Existing | None, console: _Console) -> str:
    default = existing.document["base_url"] if existing else None
    if not console.terminal:
        if default is None:
            raise _Stop(EXIT_USAGE, BASE_URL_REQUIRED)
        return default
    suffix = f" [{default}]: " if default else ": "
    answer = console.read_visible(BASE_URL_PROMPT + suffix).strip()
    if not answer:
        if default is None:
            raise _Stop(EXIT_USAGE, BASE_URL_EMPTY_ANSWER)
        return default
    return _checked_base_url(answer)


def _new_token(args: argparse.Namespace, console: _Console, current: str | None) -> str | None:
    """The token to write, or None to keep the existing one."""
    keepable = current is not None and not args.replace_token
    if console.terminal:
        answer = console.read_hidden(TOKEN_PROMPT_KEEPABLE if keepable else TOKEN_PROMPT)
        if not answer:
            if keepable:
                return None
            raise _Stop(EXIT_USAGE, TOKEN_EMPTY_ANSWER)
        return _checked_token(answer)
    if args.token_stdin:
        if keepable:
            raise _Stop(EXIT_USAGE, TOKEN_EXISTS)
        return _checked_token(_first_line(console.stdin))
    if keepable:
        return None
    raise _Stop(EXIT_USAGE, TOKEN_REQUIRED)


def _first_line(stdin: IO[Any]) -> str:
    line = stdin.readline(MAX_TOKEN_CHARACTERS + 4)
    try:
        return line.decode("utf-8-sig") if isinstance(line, bytes) else line.removeprefix("﻿")
    except UnicodeDecodeError:
        raise _Stop(EXIT_USAGE, TOKEN_INVALID) from None


def _checked_token(text: str) -> str:
    # One trailing line end is accepted, as in the token file.
    token = text.removesuffix("\n").removesuffix("\r")
    if len(token) > MAX_TOKEN_CHARACTERS or not is_token(token):
        raise _Stop(EXIT_USAGE, TOKEN_INVALID)
    return token


def _timeout(args: argparse.Namespace, existing: _Existing | None) -> int | float:
    if args.request_timeout_seconds is not None:
        return args.request_timeout_seconds
    if existing is not None:
        return existing.document["request_timeout_seconds"]
    return DEFAULT_REQUEST_TIMEOUT_SECONDS


def _install_skills(
    args: argparse.Namespace, home: Path | None, console: _Console, skills: list[dict[str, Any]]
) -> bool:
    """Install the skill for each wanted target, filling `skills`; True when one did not install."""
    if args.no_skill or home is None:
        return False
    targets = list(dict.fromkeys(args.target or skill_install.detected_targets(home)))
    if not targets:
        console.stderr.write(f"sec-rag setup: {NO_AGENT_HINT}\n")
        return False
    failed = False
    for target in targets:
        directory = home.joinpath(
            *skill_install.TARGET_DIRECTORIES[target], skill_install.SKILL_NAME
        )
        try:
            report = skill_install.install(home, target)
            action = report["action"]
        except skill_install.InstallRefused as refusal:
            console.stderr.write(f"sec-rag setup: {refusal}\n")
            action = "refused"
        except OSError as error:
            console.stderr.write(
                f"sec-rag setup: cannot write the {target} skill ({error.strerror or 'error'})\n"
            )
            action = "failed"
        failed = failed or action in ("refused", "failed")
        skills.append({"target": target, "action": action, "directory": str(directory)})
    return failed
