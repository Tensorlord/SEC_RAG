"""The request contract of the seven commands, as shipped in `contract.json`.

The file is generated from the service's own validation tables; this module only prints it.
"""

from __future__ import annotations

import argparse
import json
from typing import IO, Any

CONTRACT_RESOURCE = "contract.json"


def load_contract() -> dict[str, Any]:
    from importlib import resources  # deferred: only `schema` reads the file

    text = resources.files("sec_rag_client").joinpath(CONTRACT_RESOURCE).read_text("utf-8")
    return json.loads(text)


def contract_version() -> int:
    """The request contract version of the shipped file; every request declares it in its route."""
    return load_contract()["version"]


def add_schema_parser(groups: Any, commands: dict[str, tuple[str, ...]]) -> None:
    """Register `schema [<group> <action>]` on the top-level subparsers."""
    schema = groups.add_parser(
        "schema",
        help="print the request contract of the commands",
        description=(
            "Print the request contract (fields, required fields, types, enumerations and\n"
            "patterns) as one JSON line: of all seven commands, or of one with\n"
            "'sec-rag schema <group> <action>'."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    schema_groups = schema.add_subparsers(dest="schema_group", metavar="group")
    for group, actions in commands.items():
        group_parser = schema_groups.add_parser(group)
        group_actions = group_parser.add_subparsers(dest="schema_action", required=True)
        for action in actions:
            group_actions.add_parser(action)


def print_schema(args: argparse.Namespace, stdout: IO[str]) -> int:
    contract = load_contract()
    if args.schema_group is not None:
        key = f"{args.schema_group} {args.schema_action}"
        contract = {**contract, "commands": {key: contract["commands"][key]}}
    stdout.write(json.dumps(contract, ensure_ascii=False, allow_nan=False) + "\n")
    return 0
