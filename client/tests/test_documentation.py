"""The quick-start documentation against the code and the help text.

Only cheap, exact checks: the shell lines the READMEs show parse with the real argument parsers,
the options and exit codes of the `setup` section are those of `sec-rag setup --help`, and every
relative link of a README leads to an existing file and heading.
"""

from __future__ import annotations

import io
import json
import re
import shlex
from pathlib import Path

import pytest
from conftest import TOKEN, home_environ

from sec_rag_client import commands, setup

REPOSITORY = Path(__file__).resolve().parents[2]
ROOT_README = REPOSITORY / "README.md"
CLIENT_README = REPOSITORY / "client" / "README.md"
PLUGIN_README = REPOSITORY / "plugins" / "sec-rag" / "README.md"
DOCUMENTS = [ROOT_README, CLIENT_README, PLUGIN_README]
INSTALL_LINE = 'pipx install "git+https://github.com/Tensorlord/SEC_RAG.git#subdirectory=client"'

# Closed grammars of the documents themselves: a fenced block, a `sec-rag ` line, a placeholder.
_FENCE = re.compile(r"^```[a-z]*\n(.*?)^```", re.DOTALL | re.MULTILINE)
_PLACEHOLDER = re.compile(r"<[a-z-]+>")
_LINK = re.compile(r"\]\(([^)\s]+)\)")
_HEADING = re.compile(r"^#{1,6} (.+)$", re.MULTILINE)


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def fenced_lines(document: str) -> list[str]:
    return [line for block in _FENCE.findall(document) for line in block.splitlines()]


def sec_rag_lines(document: str) -> list[str]:
    """The fenced lines that start with `sec-rag ` and hold no placeholder such as `<group>`."""
    return [
        line
        for line in fenced_lines(document)
        if line.startswith("sec-rag ") and not _PLACEHOLDER.search(line)
    ]


def section(document: str, heading: str) -> str:
    """The text from `heading` to the next heading of the same or a higher level."""
    start = document.index(heading + "\n")
    level = len(heading) - len(heading.lstrip("#"))
    following = re.compile(rf"^#{{1,{level}}} ", re.MULTILINE).search(
        document, start + len(heading)
    )
    return document[start : following.start() if following else len(document)]


def parse(line: str, capsys) -> None:
    """Parse one documented command line with the parser that handles it; fail on a usage error."""
    words = shlex.split(line, comments=True)
    if "<" in words:  # a documented stdin redirect: `< request.json`
        words = words[: words.index("<")]
    assert words[0] == "sec-rag"
    parser = setup.build_parser() if words[1:2] == ["setup"] else commands.build_parser()
    arguments = words[2:] if words[1:2] == ["setup"] else words[1:]
    try:
        parser.parse_args(arguments)
    except SystemExit as stop:
        assert stop.code == 0, f"{line!r}: {capsys.readouterr().err}"


@pytest.mark.parametrize(
    "document", DOCUMENTS, ids=lambda path: path.relative_to(REPOSITORY).as_posix()
)
def test_every_sec_rag_line_the_document_shows_parses_with_the_real_parser(document, capsys):
    for line in sec_rag_lines(text(document)):
        parse(line, capsys)


def test_the_documents_show_the_lines_this_check_exists_for():
    # A guard against the extraction matching nothing: the quick start and the setup section.
    client = sec_rag_lines(text(CLIENT_README))
    assert "sec-rag setup" in client
    assert any(
        line.startswith("sec-rag setup --base-url") and "--token-stdin" in line for line in client
    )
    assert "sec-rag setup" in sec_rag_lines(text(ROOT_README))
    assert any(line.startswith("sec-rag filings search --output json") for line in client)
    assert any(line.startswith("sec-rag companies search --output json") for line in client)


def test_the_two_quick_start_commands_are_the_same_in_the_repository_and_client_readme():
    root = section(text(ROOT_README), "## Use the deployed service from an agent")
    client = section(text(CLIENT_README), "## Quick start")
    for document in (root, client):
        first_block = _FENCE.search(document).group(1).splitlines()
        assert first_block == [INSTALL_LINE, "sec-rag setup"]


def test_the_client_readme_opens_with_the_quick_start():
    headings = _HEADING.findall(text(CLIENT_README))
    assert headings[:2] == ["sec-rag-client", "Quick start"]


def test_the_quick_start_names_the_three_prerequisites_and_the_three_rules():
    for document in (
        section(text(ROOT_README), "## Use the deployed service from an agent"),
        section(text(CLIENT_README), "## Quick start"),
    ):
        flat = " ".join(document.split()).lower()
        assert "python 3.11 or newer" in flat
        assert "`pipx`" in flat or "[pipx]" in flat
        assert "`git`" in flat
        assert "an agent must not run it" in flat
        assert "never an option" in flat
        assert "changes no agent file" in flat


def documented_options(document: str) -> set[str]:
    """The options in the first column of the options table of the `setup` section."""
    body = section(document, "## `setup`")
    rows = re.findall(r"^\| `(--[a-z-]+)", body, flags=re.MULTILINE)
    return set(rows)


def test_the_setup_section_documents_exactly_the_options_of_the_setup_parser():
    options = {
        option
        for action in setup.build_parser()._actions
        for option in action.option_strings
        if option.startswith("--") and option != "--help"
    }
    assert documented_options(text(CLIENT_README)) == options


def exit_code_rows(table: str) -> list[str]:
    return re.findall(r"^\| (\d(?:, \d)*) \|", table, flags=re.MULTILINE)


def test_the_setup_exit_codes_are_those_of_the_help_text_and_the_readme_table():
    help_rows = re.findall(r"^  (\d(?:, \d)*)  ", setup.HELP_TEXT, flags=re.MULTILINE)
    table = section(text(CLIENT_README), "### `setup` exit codes")

    assert help_rows == ["0", "1", "2", "3, 4, 5, 6, 7"]
    assert exit_code_rows(table) == help_rows


def test_the_documented_result_object_is_what_setup_prints(isolated_home):
    """The JSON example of the setup section has the keys of a real result, in its order."""
    example = re.search(
        r"```json\n(\{\"version\": 1, \"client_version\".*?)\n```", text(CLIENT_README)
    )
    assert example is not None
    documented = json.loads(example.group(1))
    out, err = io.StringIO(), io.StringIO()
    # Without a terminal and without a base URL setup stops at once (exit 2), and still prints the
    # object with every key; nothing is written.
    code = setup.run(
        [],
        stdin=io.StringIO(""),
        stdout=out,
        stderr=err,
        environ=home_environ(isolated_home),
        is_terminal=lambda: False,
    )
    printed = json.loads(out.getvalue())

    assert code == 2 and not any(isolated_home.iterdir())

    assert list(documented) == list(printed)
    assert list(documented["doctor"]) == [
        "version",
        "transport",
        "client_version",
        "configuration_loads",
        "token_file_readable",
        "service_reachable",
        "token_accepted",
        "problem",
    ]
    assert list(documented["configuration"]) == ["action", "path", "source"]
    assert list(documented["token"]) == ["action", "path", "protection"]
    assert list(documented["skills"][0]) == ["target", "action", "directory"]


def slug(heading: str) -> str:
    """The anchor GitHub makes of a heading: lower case, punctuation dropped, spaces to hyphens."""
    kept = re.sub(r"[^a-z0-9 _-]", "", heading.replace("`", "").lower())
    return kept.replace(" ", "-")


@pytest.mark.parametrize(
    "document", DOCUMENTS, ids=lambda path: path.relative_to(REPOSITORY).as_posix()
)
def test_every_relative_link_leads_to_an_existing_file_and_heading(document):
    for target in _LINK.findall(text(document)):
        if "://" in target:
            continue
        name, _, fragment = target.partition("#")
        file = (document.parent / name).resolve() if name else document
        assert file.exists(), target
        if fragment:
            assert fragment in {slug(h) for h in _HEADING.findall(text(file))}, target


@pytest.mark.parametrize(
    "document", DOCUMENTS, ids=lambda path: path.relative_to(REPOSITORY).as_posix()
)
def test_no_document_holds_a_token(document):
    assert TOKEN not in text(document)
