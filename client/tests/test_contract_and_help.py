"""`schema` and per-command `--help` against ON_DEMAND_CLI.md."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from conftest import run_cli

from sec_rag_client.contract import load_contract
from sec_rag_client.help_text import EXAMPLE_REQUESTS

REPOSITORY = Path(__file__).resolve().parents[2]
ON_DEMAND_CLI = (REPOSITORY / "ON_DEMAND_CLI.md").read_text(encoding="utf-8")
SKILL_COMMANDS = (
    REPOSITORY / "plugins" / "sec-rag" / "skills" / "sec-rag" / "references" / "commands.md"
).read_text(encoding="utf-8")
COMMANDS = [
    "filings search",
    "filings index",
    "catalog refresh",
    "jobs status",
    "evidence search",
    "facts search",
    "companies search",
]
# The exit codes, written down independently of the client's table.
EXIT_CODE_LINES = [
    "0  any envelope without error_class",
    "2  invalid_request",
    "3  configuration_error",
    "4  internal_error",
    "5  authentication_error",
    "6  rate_limited",
    "7  service_unavailable",
]


def table_rows(second_header: str, document: str = ON_DEMAND_CLI) -> dict[str, str]:
    """Rows of the document's table whose second header cell is `second_header` (by default in
    ON_DEMAND_CLI.md): the command mapped to its other cells joined with ' | '."""
    lines = document.splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith(f"| Command | {second_header}")
    )
    rows: dict[str, str] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split(" | ")]
        rows[cells[0].strip("`")] = " | ".join(cells[1:])
    return rows


def documented_statuses(row: str) -> list[str]:
    """Status names of a statuses-table row: the backticked names outside parentheses and
    outside a trailing 'with <fields>' clause."""
    row = re.sub(r"\([^)]*\)", "", row)
    row = re.split(r",? with ", row)[0]
    return re.findall(r"`([a-z_]+)`", row)


def documented_reasons(row: str) -> list[str]:
    reasons: list[str] = []
    for group in re.findall(r"\(([^)]*)\)", row):
        if group.startswith("`"):
            reasons += re.findall(r"`([a-z_]+)`", re.split(r",? with ", group)[0])
    return reasons


def command_args(command: str) -> list[str]:
    return command.split()


def test_schema_prints_the_whole_contract_as_one_line():
    result = run_cli({}, ["schema"], stdin=b"")

    assert result.code == 0
    assert result.stderr == ""
    assert result.stdout.count("\n") == 1
    contract = json.loads(result.stdout)
    assert contract == load_contract()
    assert sorted(contract["commands"]) == sorted(COMMANDS)
    assert len(COMMANDS) == 7


@pytest.mark.parametrize("command", COMMANDS)
def test_schema_of_one_command_prints_only_that_command(command):
    result = run_cli({}, ["schema", *command_args(command)], stdin=b"")

    assert result.code == 0
    printed = json.loads(result.stdout)
    assert printed["version"] == load_contract()["version"]
    assert printed["commands"] == {command: load_contract()["commands"][command]}


@pytest.mark.parametrize("document", [ON_DEMAND_CLI, SKILL_COMMANDS], ids=["cli", "skill"])
@pytest.mark.parametrize("command", COMMANDS)
def test_schema_required_and_optional_fields_match_the_requests_table(command, document):
    row = table_rows("Required", document)[command]
    required, optional = (re.findall(r"`([a-z_]+)`", cell) for cell in row.split(" | "))

    entry = load_contract()["commands"][command]

    assert sorted(entry["required"]) == sorted(required)
    assert sorted(entry["fields"]) == sorted(required + optional)


@pytest.mark.parametrize(
    "argv", [["schema", "filings"], ["schema", "filings", "nothing"], ["schema", "nothing", "x"]]
)
def test_schema_of_an_unknown_command_is_a_usage_error(argv):
    result = run_cli({}, argv, stdin=b"")

    assert result.code == 2
    assert result.stdout == ""
    assert "usage:" in result.stderr


def test_schema_needs_no_configuration_and_makes_no_request(service):
    result = run_cli({}, ["schema"], stdin=b"")

    assert result.code == 0
    assert service.requests == []


@pytest.mark.parametrize("command", COMMANDS)
def test_help_prints_syntax_example_statuses_and_exit_codes(command):
    result = run_cli({}, [*command_args(command), "--help"], stdin=b"")

    assert result.code == 0
    assert result.stderr == ""
    text = result.stdout
    assert f"sec-rag {command} --output json --request-json -" in text
    assert EXAMPLE_REQUESTS[command] in text
    for line in EXIT_CODE_LINES:
        assert line in text


@pytest.mark.parametrize("command", COMMANDS)
def test_help_statuses_are_those_of_the_documented_table(command):
    statuses_row = table_rows("Statuses (reason)")[command]
    text = run_cli({}, [*command_args(command), "--help"], stdin=b"").stdout
    section = text.split("Statuses of this command:\n")[1].split("\n\n")[0]

    listed = [line.strip().split(" ")[0] for line in section.splitlines()]
    assert listed == documented_statuses(statuses_row)
    reasons = re.findall(r"reasons: ([a-z_, ]+)\)", section)
    assert [r for chunk in reasons for r in chunk.split(", ")] == documented_reasons(statuses_row)


def test_help_lists_the_statuses_every_command_can_also_answer():
    # ON_DEMAND_CLI.md: "Any command can also answer `timeout`, `invalid_request`,
    # `configuration_error` or `internal_error`."
    text = run_cli({}, ["jobs", "status", "--help"], stdin=b"").stdout

    assert "Any command can also answer: timeout, invalid_request, configuration_error," in text
    assert "authentication_error, rate_limited, service_unavailable" in text


@pytest.mark.parametrize("command", COMMANDS)
def test_help_example_request_satisfies_the_contract(command):
    example = json.loads(EXAMPLE_REQUESTS[command])
    entry = load_contract()["commands"][command]

    assert set(entry["required"]) <= set(example)
    assert set(example) <= set(entry["fields"])
    for name, value in example.items():
        field = entry["fields"][name]
        if "enum" in field:
            assert value in field["enum"]
        if "pattern" in field.get("items", {}):
            assert all(re.fullmatch(field["items"]["pattern"], item) for item in value)
        if "pattern" in field:
            assert re.fullmatch(field["pattern"], value)


def test_help_makes_no_request_and_reads_no_configuration(service):
    result = run_cli({}, ["filings", "search", "--help"], stdin=b"not json")

    assert result.code == 0
    assert service.requests == []
