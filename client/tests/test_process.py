"""The command as a real process, and its packaging facts."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

from conftest import REQUEST, SEARCH_ARGV, TOKEN

import sec_rag_client

CLIENT = Path(__file__).resolve().parents[1]


def test_version_flag_prints_the_distribution_identity(run_process):
    completed = run_process("--version")

    assert completed.returncode == 0
    assert completed.stdout.decode() == f"sec-rag-client {sec_rag_client.__version__}\n"
    assert completed.stderr == b""


def test_a_search_through_a_real_process(setup, service, run_process):
    completed = run_process(*SEARCH_ARGV, stdin=REQUEST.encode(), environ=setup.environ)

    assert completed.returncode == 0
    assert completed.stdout.decode().count("\n") == 1
    assert completed.stderr == b""
    assert service.requests[0].header("Authorization") == f"Bearer {TOKEN}"


def test_exit_code_of_the_process_follows_the_envelope(setup, service, run_process):
    service.reply_json(
        429, {"version": 1, "status": "rate_limited", "body": {}, "error_class": "rate_limited"}
    )

    completed = run_process(*SEARCH_ARGV, stdin=REQUEST.encode(), environ=setup.environ)

    assert completed.returncode == 6


def test_unicode_envelope_is_written_as_utf8_to_a_pipe(setup, service, run_process):
    service.reply_json(
        200,
        {"version": 1, "status": "ok", "body": {"t": "“net” — 😀"}, "error_class": None},
    )

    completed = run_process(*SEARCH_ARGV, stdin=REQUEST.encode(), environ=setup.environ)

    assert "“net” — \U0001f600" in completed.stdout.decode("utf-8")


def test_unset_variable_without_a_default_file_exits_3_in_a_real_process(run_process):
    completed = run_process(*SEARCH_ARGV, stdin=REQUEST.encode())

    assert completed.returncode == 3


def test_package_imports_only_the_standard_library():
    code = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import sec_rag_client, sec_rag_client.commands, sec_rag_client.config, "
        "sec_rag_client.transport, sec_rag_client.envelope\n"
        "top = {m.split('.')[0] for m in set(sys.modules) - before}\n"
        "foreign = sorted(m for m in top if m not in sys.stdlib_module_names "
        "and m != 'sec_rag_client' and not m.startswith('_'))\n"
        "print(','.join(foreign))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(CLIENT / "src")},
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.decode().strip() == ""


def test_distribution_metadata():
    project = tomllib.loads((CLIENT / "pyproject.toml").read_text(encoding="utf-8"))["project"]

    assert project["name"] == "sec-rag-client"
    assert project["requires-python"] == ">=3.11"
    assert project["dependencies"] == []
    assert project["scripts"] == {"sec-rag": "sec_rag_client.commands:main"}
    assert "version" in project["dynamic"]
