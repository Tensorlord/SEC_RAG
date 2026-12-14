"""`sec-rag install-skill` and the bundled skill's content.

Every install runs against a temporary home passed in the environment; the real home is never
read or written.
"""

from __future__ import annotations

import io
import itertools
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from conftest import TOKEN, run_cli, structured_items

from sec_rag_client import setup, skill_install
from sec_rag_client.commands import COMMANDS, build_parser

CLIENT = Path(__file__).resolve().parents[1]
SKILL = CLIENT / "skills" / "sec-rag"
MARKER = ".sec-rag-client-skill"

# The skill's files: SKILL.md plus detail files next to it.
SKILL_FILES = {"SKILL.md", "references/commands.md", "references/workflow.md"}

# Files of the shared agent configuration that the installer must never touch.
SHARED_FILES = {
    ".claude/CLAUDE.md": "claude memory",
    ".claude/settings.json": '{"hooks": {}}',
    ".claude/settings.local.json": "{}",
    ".codex/AGENTS.md": "codex memory",
    ".codex/config.toml": "model = 'x'",
    ".codex/hooks.json": "{}",
    ".agents/AGENTS.md": "agents memory",
}

TARGET_ROOTS = {"agents": ".agents/skills/sec-rag", "claude": ".claude/skills/sec-rag"}


def make_home(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    for name, text in (files or {}).items():
        path = home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return home


def home_environ(home: Path) -> dict[str, str]:
    return {"HOME": str(home), "USERPROFILE": str(home)}


def snapshot(root: Path) -> dict[str, bytes | None]:
    """Every file (bytes) and directory (None) below root, by POSIX relative path."""
    found: dict[str, bytes | None] = {}
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        found[key] = path.read_bytes() if path.is_file() else None
    return found


def install_skill(home: Path, *options: str):
    return run_cli(home_environ(home), ["install-skill", *options], stdin=b"")


def make_directory_link(link: Path, target: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError):
        pass
    if os.name != "nt":
        pytest.skip("cannot create a symbolic link here")
    done = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, check=False
    )
    if done.returncode != 0:
        pytest.skip("cannot create a junction here")


# --- what an install writes -------------------------------------------------------------------


@pytest.mark.parametrize("target", ["agents", "claude"])
def test_install_writes_exactly_the_skill_files_and_the_marker(tmp_path, target):
    home = make_home(tmp_path, SHARED_FILES)
    before = snapshot(home)

    outcome = install_skill(home, "--target", target)

    assert outcome.code == 0, outcome.stderr
    root = TARGET_ROOTS[target]
    after = snapshot(home)
    written = {name for name in after if name not in before}
    directories = {root, *(str(Path(root).parents[i].as_posix()) for i in range(2))}
    expected = {f"{root}/{name}" for name in SKILL_FILES | {MARKER}}
    # new entries: the files, their sub-directory and the directories that lead to the skill
    new_files = {name for name in written if after[name] is not None}
    assert new_files == expected
    assert {name for name in written if after[name] is None} <= directories | {f"{root}/references"}
    # nothing that existed before changed, and the other target's directory was not created
    assert {name: after[name] for name in before} == before
    other = TARGET_ROOTS["claude" if target == "agents" else "agents"]
    assert not (home / other).exists()


@pytest.mark.parametrize("target", ["agents", "claude"])
def test_installed_files_equal_the_bundled_files(tmp_path, target):
    home = make_home(tmp_path)

    assert install_skill(home, "--target", target).code == 0

    installed = home / TARGET_ROOTS[target]
    for name in SKILL_FILES:
        assert (installed / name).read_bytes() == (SKILL / name).read_bytes()


def test_marker_names_its_owner_and_the_files_written(tmp_path):
    home = make_home(tmp_path)
    install_skill(home, "--target", "agents")

    marker = json.loads((home / TARGET_ROOTS["agents"] / MARKER).read_text(encoding="utf-8"))

    assert marker["installed_by"] == "sec-rag-client"
    assert set(marker["files"]) == SKILL_FILES | {MARKER}


def test_report_on_stdout_is_one_json_object_listing_the_files(tmp_path):
    home = make_home(tmp_path)

    outcome = install_skill(home, "--target", "claude")

    report = json.loads(outcome.stdout)
    assert outcome.stdout.count("\n") == 1
    assert report == {
        "action": "create",
        "directory": str(home / ".claude" / "skills" / "sec-rag"),
        "dry_run": False,
        "files": sorted(SKILL_FILES | {MARKER}),
        "target": "claude",
    }
    assert outcome.stderr == ""


def test_shared_agent_files_are_never_written(tmp_path):
    home = make_home(tmp_path, SHARED_FILES)

    for target in ("agents", "claude"):
        assert install_skill(home, "--target", target).code == 0
        assert install_skill(home, "--target", target, "--force").code == 0

    for name, text in SHARED_FILES.items():
        assert (home / name).read_text(encoding="utf-8") == text


# --- dry run ------------------------------------------------------------------------------------


@pytest.mark.parametrize("home_files", [{}, SHARED_FILES])
def test_dry_run_writes_nothing_and_lists_the_files(tmp_path, home_files):
    home = make_home(tmp_path, home_files)
    before = snapshot(home)

    outcome = install_skill(home, "--target", "agents", "--dry-run")

    assert outcome.code == 0
    assert snapshot(home) == before
    report = json.loads(outcome.stdout)
    assert report["dry_run"] is True
    assert report["action"] == "create"
    assert report["files"] == sorted(SKILL_FILES | {MARKER})


def test_dry_run_reports_the_refusal_for_a_foreign_directory_and_writes_nothing(tmp_path):
    home = make_home(tmp_path, {".agents/skills/sec-rag/notes.txt": "mine"})
    before = snapshot(home)

    outcome = install_skill(home, "--target", "agents", "--dry-run")

    assert outcome.code == 1
    assert outcome.stdout == ""
    assert snapshot(home) == before


def test_dry_run_of_an_existing_install_reports_an_update(tmp_path):
    home = make_home(tmp_path)
    install_skill(home, "--target", "agents")
    before = snapshot(home)

    outcome = install_skill(home, "--target", "agents", "--dry-run")

    assert json.loads(outcome.stdout)["action"] == "update"
    assert snapshot(home) == before


# --- foreign directories --------------------------------------------------------------------------


def test_a_directory_without_the_marker_is_refused_and_left_alone(tmp_path):
    home = make_home(tmp_path, {".claude/skills/sec-rag/SKILL.md": "somebody else's skill"})
    before = snapshot(home)

    outcome = install_skill(home, "--target", "claude")

    assert outcome.code == 1
    assert outcome.stdout == ""
    assert "--force" in outcome.stderr
    assert snapshot(home) == before


@pytest.mark.parametrize(
    "marker_text",
    ["", "not json", "[]", '{"installed_by": "someone-else", "files": []}', '{"files": []}'],
)
def test_a_marker_that_is_not_ours_does_not_make_the_directory_ours(tmp_path, marker_text):
    home = make_home(
        tmp_path,
        {".agents/skills/sec-rag/SKILL.md": "x", f".agents/skills/sec-rag/{MARKER}": marker_text},
    )
    before = snapshot(home)

    outcome = install_skill(home, "--target", "agents")

    assert outcome.code == 1
    assert snapshot(home) == before


def test_force_replaces_a_foreign_directory(tmp_path):
    home = make_home(
        tmp_path,
        {".claude/skills/sec-rag/SKILL.md": "old", ".claude/skills/sec-rag/extra/other.txt": "x"},
    )

    outcome = install_skill(home, "--target", "claude", "--force")

    assert outcome.code == 0
    assert json.loads(outcome.stdout)["action"] == "replace"
    installed = {
        name for name, content in snapshot(home / ".claude/skills/sec-rag").items() if content
    }
    assert installed == SKILL_FILES | {MARKER}


def test_a_file_in_place_of_the_directory_is_refused_even_with_force(tmp_path):
    home = make_home(tmp_path, {".agents/skills/sec-rag": "a plain file"})

    outcome = install_skill(home, "--target", "agents", "--force")

    assert outcome.code == 1
    assert (home / ".agents/skills/sec-rag").read_text(encoding="utf-8") == "a plain file"


def test_a_link_in_place_of_the_directory_is_refused_even_with_force(tmp_path):
    home = make_home(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.txt").write_text("keep", encoding="utf-8")
    (home / ".claude" / "skills").mkdir(parents=True)
    make_directory_link(home / ".claude" / "skills" / "sec-rag", elsewhere)

    outcome = install_skill(home, "--target", "claude", "--force")

    assert outcome.code == 1
    assert snapshot(elsewhere) == {"keep.txt": b"keep"}


def test_a_linked_skills_root_is_written_through(tmp_path):
    """A skills root that is a link (symbolic or junction) to another directory is followed."""
    home = make_home(tmp_path)
    real_root = tmp_path / "real_skills"
    real_root.mkdir()
    (home / ".agents").mkdir()
    make_directory_link(home / ".agents" / "skills", real_root)

    outcome = install_skill(home, "--target", "agents")

    assert outcome.code == 0
    assert {n for n, c in snapshot(real_root / "sec-rag").items() if c} == SKILL_FILES | {MARKER}


# --- reinstall ----------------------------------------------------------------------------------


@pytest.mark.parametrize("target", ["agents", "claude"])
def test_reinstall_is_idempotent(tmp_path, target):
    home = make_home(tmp_path, SHARED_FILES)
    assert install_skill(home, "--target", target).code == 0
    first = snapshot(home)

    outcome = install_skill(home, "--target", target)

    assert outcome.code == 0
    assert json.loads(outcome.stdout)["action"] == "update"
    assert snapshot(home) == first


def test_reinstall_restores_an_edited_skill_file(tmp_path):
    home = make_home(tmp_path)
    install_skill(home, "--target", "agents")
    installed = home / TARGET_ROOTS["agents"] / "SKILL.md"
    installed.write_text("edited", encoding="utf-8")

    assert install_skill(home, "--target", "agents").code == 0

    assert installed.read_bytes() == (SKILL / "SKILL.md").read_bytes()


def test_update_removes_a_file_an_older_install_wrote_and_keeps_the_users_files(tmp_path):
    home = make_home(tmp_path)
    install_skill(home, "--target", "agents")
    directory = home / TARGET_ROOTS["agents"]
    (directory / "references" / "retired.md").write_text("old", encoding="utf-8")
    (directory / "mine.txt").write_text("user file", encoding="utf-8")
    marker = json.loads((directory / MARKER).read_text(encoding="utf-8"))
    marker["files"].append("references/retired.md")
    (directory / MARKER).write_text(json.dumps(marker), encoding="utf-8")

    assert install_skill(home, "--target", "agents").code == 0

    assert not (directory / "references" / "retired.md").exists()
    assert (directory / "mine.txt").read_text(encoding="utf-8") == "user file"


@pytest.mark.parametrize("name", ["../outside.txt", "/outside.txt", "..\\outside.txt", "a/../../x"])
def test_update_ignores_marker_entries_that_leave_the_directory(tmp_path, name):
    home = make_home(tmp_path)
    install_skill(home, "--target", "agents")
    directory = home / TARGET_ROOTS["agents"]
    outside = directory.parent / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    marker = json.loads((directory / MARKER).read_text(encoding="utf-8"))
    marker["files"].append(name)
    (directory / MARKER).write_text(json.dumps(marker), encoding="utf-8")

    assert install_skill(home, "--target", "agents").code == 0

    assert outside.read_text(encoding="utf-8") == "keep"


# --- without --target: detection and the per-target loop ---------------------------------------

AGENT_DIRECTORIES = (".claude", ".agents", ".codex")
# Detection: claude when ~/.claude is a directory; agents when ~/.agents or ~/.codex is one.
EXPECTED_TARGET_OF = {".claude": "claude", ".agents": "agents", ".codex": "agents"}


def make_agent_directories(home: Path, *names: str) -> None:
    for name in names:
        (home / name).mkdir(parents=True, exist_ok=True)


def combinations_of_agent_directories() -> list[tuple[str, ...]]:
    return [
        names
        for count in range(len(AGENT_DIRECTORIES) + 1)
        for names in itertools.combinations(AGENT_DIRECTORIES, count)
    ]


def expected_new_entries(targets: set[str]) -> tuple[set[str], set[str]]:
    """Files and directories an install for `targets` adds to a home, from the install paths."""
    files: set[str] = set()
    directories: set[str] = set()
    for target in targets:
        root = TARGET_ROOTS[target]
        files |= {f"{root}/{name}" for name in SKILL_FILES | {MARKER}}
        directories |= {
            Path(root).parts[0],
            Path(root).parent.as_posix(),
            root,
            f"{root}/references",
        }
    return files, directories


def lines_of(outcome) -> list[dict]:
    return [json.loads(line) for line in outcome.stdout.splitlines()]


@pytest.mark.parametrize("names", combinations_of_agent_directories())
def test_detection_follows_the_directories_present(tmp_path, names):
    home = make_home(tmp_path)
    make_agent_directories(home, *names)
    before = snapshot(home)

    found = skill_install.detected_targets(home)

    assert sorted(found) == sorted({EXPECTED_TARGET_OF[name] for name in names})
    assert snapshot(home) == before  # detection only looks


def test_detection_in_a_home_that_does_not_exist_finds_nothing_and_creates_nothing(tmp_path):
    home = tmp_path / "no-such-home"

    assert skill_install.detected_targets(home) == []
    assert not home.exists()


@pytest.mark.parametrize("name", AGENT_DIRECTORIES)
def test_a_plain_file_named_like_an_agent_directory_is_not_detected(tmp_path, name):
    home = make_home(tmp_path, {name: "not a directory"})

    assert skill_install.detected_targets(home) == []
    outcome = install_skill(home)
    assert outcome.code == 1
    assert snapshot(home) == {name: b"not a directory"}


@pytest.mark.parametrize("name", AGENT_DIRECTORIES)
def test_a_link_to_a_directory_is_detected(tmp_path, name):
    home = make_home(tmp_path)
    real = tmp_path / "elsewhere"
    real.mkdir()
    make_directory_link(home / name, real)

    assert skill_install.detected_targets(home) == [EXPECTED_TARGET_OF[name]]


@pytest.mark.parametrize("names", [n for n in combinations_of_agent_directories() if n])
def test_without_a_target_every_detected_target_gets_exactly_its_files(tmp_path, names):
    home = make_home(tmp_path, {"notes.txt": "mine"})
    make_agent_directories(home, *names)
    before = snapshot(home)
    targets = {EXPECTED_TARGET_OF[name] for name in names}

    outcome = install_skill(home)

    assert outcome.code == 0, outcome.stderr
    assert outcome.stderr == ""
    after = snapshot(home)
    new = {name for name in after if name not in before}
    files, directories = expected_new_entries(targets)
    assert {name for name in new if after[name] is not None} == files
    assert {name for name in new if after[name] is None} <= directories
    assert {name: after[name] for name in before} == before  # nothing else changed
    assert sorted(report["target"] for report in lines_of(outcome)) == sorted(targets)


def test_agents_and_codex_together_write_the_agents_skill_once(tmp_path):
    home = make_home(tmp_path)
    make_agent_directories(home, ".agents", ".codex")

    outcome = install_skill(home)

    assert outcome.code == 0, outcome.stderr
    reports = lines_of(outcome)
    assert [report["target"] for report in reports] == ["agents"]
    assert reports[0]["action"] == "create"
    assert not (home / ".codex" / "skills").exists()
    assert (home / TARGET_ROOTS["agents"] / "SKILL.md").is_file()


def test_codex_alone_installs_the_agents_skill_without_creating_dot_claude(tmp_path):
    home = make_home(tmp_path)
    make_agent_directories(home, ".codex")

    outcome = install_skill(home)

    assert outcome.code == 0, outcome.stderr
    assert (home / TARGET_ROOTS["agents"] / "SKILL.md").is_file()
    assert not (home / ".claude").exists()


def test_each_line_is_the_object_the_target_form_prints(tmp_path):
    home = make_home(tmp_path)
    make_agent_directories(home, ".claude", ".agents")

    together = install_skill(home, "--dry-run")
    single = [
        install_skill(home, "--target", target, "--dry-run").stdout.strip()
        for target in ("agents", "claude")
    ]

    assert together.code == 0
    assert together.stdout.endswith("\n")
    assert sorted(together.stdout.splitlines()) == sorted(single)


def test_no_agent_found_exits_1_names_the_target_option_and_writes_nothing(tmp_path):
    home = make_home(tmp_path, {".config/other.toml": "x = 1", "notes.txt": "mine"})
    before = snapshot(home)

    for options in ([], ["--dry-run"], ["--force"]):
        outcome = install_skill(home, *options)

        assert outcome.code == 1
        assert outcome.stdout == ""
        assert "--target" in outcome.stderr
        assert snapshot(home) == before


def test_a_refused_target_does_not_hide_the_installed_one(tmp_path):
    home = make_home(tmp_path, {".claude/skills/sec-rag/notes.txt": "mine"})
    make_agent_directories(home, ".agents")
    foreign = snapshot(home / ".claude")

    outcome = install_skill(home)

    assert outcome.code == 1
    reports = lines_of(outcome)
    assert [(report["target"], report["action"]) for report in reports] == [("agents", "create")]
    assert str(home / ".claude" / "skills" / "sec-rag") in outcome.stderr
    installed = snapshot(home / TARGET_ROOTS["agents"])
    assert {name for name, content in installed.items() if content} == SKILL_FILES | {MARKER}
    assert snapshot(home / ".claude") == foreign


def test_a_refusal_of_the_first_target_does_not_stop_the_second(tmp_path):
    home = make_home(tmp_path, {".agents/skills/sec-rag/notes.txt": "mine"})
    make_agent_directories(home, ".claude")

    outcome = install_skill(home)

    assert outcome.code == 1
    assert [report["target"] for report in lines_of(outcome)] == ["claude"]
    assert (home / ".agents" / "skills" / "sec-rag" / "notes.txt").read_text() == "mine"
    assert (home / TARGET_ROOTS["claude"] / "SKILL.md").is_file()


def test_dry_run_without_a_target_lists_each_target_and_writes_nothing(tmp_path):
    home = make_home(tmp_path, SHARED_FILES)
    before = snapshot(home)

    outcome = install_skill(home, "--dry-run")

    assert outcome.code == 0, outcome.stderr
    reports = lines_of(outcome)
    assert sorted(report["target"] for report in reports) == ["agents", "claude"]
    for report in reports:
        assert report["dry_run"] is True
        assert report["action"] == "create"
        assert report["files"] == sorted(SKILL_FILES | {MARKER})
    assert snapshot(home) == before


def test_dry_run_without_a_target_reports_a_refusal_per_target(tmp_path):
    home = make_home(tmp_path, {".claude/skills/sec-rag/notes.txt": "mine"})
    make_agent_directories(home, ".agents")
    before = snapshot(home)

    outcome = install_skill(home, "--dry-run")

    assert outcome.code == 1
    assert [report["target"] for report in lines_of(outcome)] == ["agents"]
    assert snapshot(home) == before


def test_force_without_a_target_replaces_only_the_foreign_directory(tmp_path):
    home = make_home(tmp_path, {".claude/skills/sec-rag/notes.txt": "mine"})
    make_agent_directories(home, ".agents")
    assert install_skill(home, "--target", "agents").code == 0
    ours = snapshot(home / ".agents")

    outcome = install_skill(home, "--force")

    assert outcome.code == 0, outcome.stderr
    actions = {report["target"]: report["action"] for report in lines_of(outcome)}
    assert actions == {"agents": "update", "claude": "replace"}
    assert not (home / ".claude" / "skills" / "sec-rag" / "notes.txt").exists()
    assert (home / TARGET_ROOTS["claude"] / "SKILL.md").is_file()
    assert snapshot(home / ".agents") == ours


def test_a_second_run_without_a_target_updates_both(tmp_path):
    home = make_home(tmp_path)
    make_agent_directories(home, ".claude", ".agents")
    assert install_skill(home).code == 0

    outcome = install_skill(home)

    assert outcome.code == 0
    assert sorted(report["action"] for report in lines_of(outcome)) == ["update", "update"]


def test_shared_agent_files_are_never_written_without_a_target(tmp_path):
    home = make_home(tmp_path, SHARED_FILES)

    assert install_skill(home).code == 0
    assert install_skill(home, "--force").code == 0

    for name, text in SHARED_FILES.items():
        assert (home / name).read_text(encoding="utf-8") == text


def test_a_relative_home_is_refused_without_a_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # an agent directory under the relative home: an accepted home would detect it and install
    (tmp_path / "relative" / "home" / ".claude").mkdir(parents=True)
    before = snapshot(tmp_path)

    outcome = run_cli(
        {"HOME": "relative/home", "USERPROFILE": "relative/home"}, ["install-skill"], stdin=b""
    )

    assert outcome.code == 1
    assert outcome.stdout == ""
    assert snapshot(tmp_path) == before


def test_the_target_option_is_optional_and_the_help_explains_detection():
    assert build_parser().parse_args(["install-skill"]).target is None

    outcome = run_cli({}, ["install-skill", "--help"], stdin=b"")

    assert outcome.code == 0
    assert "[--target {agents,claude}]" in outcome.stdout
    assert "~/.codex" in outcome.stdout


# --- command line -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [["--target", "codex"], ["--target", "agents", "--unknown"], ["--unknown"]],
)
def test_usage_errors_exit_2_and_write_nothing(tmp_path, options):
    home = make_home(tmp_path)

    outcome = install_skill(home, *options)

    assert outcome.code == 2
    assert outcome.stdout == ""
    assert snapshot(home) == {}


def test_a_relative_home_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = snapshot(tmp_path)

    outcome = run_cli(
        {"HOME": "relative/home", "USERPROFILE": "relative/home"},
        ["install-skill", "--target", "agents"],
        stdin=b"",
    )

    assert outcome.code == 1
    assert outcome.stdout == ""
    assert snapshot(tmp_path) == before


def test_the_command_as_a_process_installs_into_the_home_of_its_environment(tmp_path):
    home = make_home(tmp_path, SHARED_FILES)
    env = {"PYTHONPATH": str(CLIENT / "src"), **home_environ(home)}
    for name in ("SYSTEMROOT", "SystemRoot", "TEMP", "TMP"):
        if name in os.environ:
            env[name] = os.environ[name]

    done = subprocess.run(
        [sys.executable, "-m", "sec_rag_client", "install-skill", "--target", "claude"],
        input=b"",
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    installed = home / TARGET_ROOTS["claude"]
    assert {n for n, c in snapshot(installed).items() if c} == SKILL_FILES | {MARKER}


def test_install_skill_does_not_read_stdin_or_the_client_configuration(tmp_path):
    home = make_home(tmp_path)
    stdout, stderr = io.StringIO(), io.StringIO()

    from sec_rag_client.commands import run

    code = run(
        ["install-skill", "--target", "agents"],
        stdin=io.BytesIO(b"this is not json"),
        stdout=stdout,
        stderr=stderr,
        environ=home_environ(home),
    )

    assert code == 0
    assert stderr.getvalue() == ""


# --- packaging ------------------------------------------------------------------------------------


def test_the_wheel_includes_the_skill_directory():
    pyproject = tomllib.loads((CLIENT / "pyproject.toml").read_text(encoding="utf-8"))

    force_include = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]

    assert force_include == {"skills/sec-rag": "sec_rag_client/skill"}
    assert (CLIENT / "skills" / "sec-rag" / "SKILL.md").is_file()


def test_the_checkout_resolves_the_bundled_skill_to_the_source_directory():
    assert skill_install.bundled_skill_dir() == SKILL
    assert set(skill_install.skill_files(SKILL)) == SKILL_FILES


# --- the skill's content ----------------------------------------------------------------------


def skill_documents() -> dict[str, str]:
    return {name: (SKILL / name).read_text(encoding="utf-8") for name in sorted(SKILL_FILES)}


def frontmatter(text: str) -> dict[str, str]:
    lines = text.split("\n")
    assert lines[0] == "---"
    end = lines.index("---", 1)
    fields = dict(line.split(": ", 1) for line in lines[1:end])
    # A description holds ": " inside its text, so it is a double-quoted YAML scalar.
    return {key: value.removeprefix('"').removesuffix('"') for key, value in fields.items()}


def code_texts(text: str) -> list[str]:
    """The text of every inline code span and fenced block (the places commands are written)."""
    fenced = re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.DOTALL)
    inline = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.DOTALL))
    return [*fenced, *inline]


def named_commands(text: str) -> set[tuple[str, ...]]:
    named = set()
    pattern = r"sec-rag (--version|doctor|setup|schema(?: [a-z]+ [a-z]+)?|[a-z]+ [a-z]+)(?![\w-])"
    for code in code_texts(text):
        for match in re.finditer(pattern, code):
            named.add(tuple(match.group(1).split(" ")))
    return named


# The skill's description, written out in full so that a change to it is a deliberate edit of
# this test: it names the topic (what a company reported or disclosed in its filings), says that
# the question need not name filings, and tells the agent to use the command before the web or
# its memory.
SKILL_DESCRIPTION = (
    "Use when the user asks what a US-listed (exchange or OTC) company reported or disclosed in "
    "its 10-K or 10-Q reports (and their amendments), for any period: results and exact figures, "
    "segments, risks, strategy, plans and outlook, or any XBRL financial fact. The question may "
    "be in any language and need not mention reports, filings or the SEC: asking what a "
    "company said, planned or expected about a period is enough. The sec-rag "
    "command returns cited passages and exact values from those filings, so use it for such "
    "questions before searching the web or answering from memory. Not for stock prices, market "
    "news, analyst opinions, or filings the user pasted into the conversation."
)


def test_skill_frontmatter_is_name_and_a_description_that_says_when_to_use_it():
    fields = frontmatter(skill_documents()["SKILL.md"])

    assert set(fields) == {"name", "description"}
    assert fields["name"] == "sec-rag"
    assert len(fields["description"]) <= 1024
    assert fields["description"].startswith("Use when")
    assert fields["description"] == SKILL_DESCRIPTION


def test_first_command_of_the_skill_is_the_version_identity_check():
    body = skill_documents()["SKILL.md"]
    first = re.search(r"`sec-rag ([^`]*)`", body)

    assert first is not None and first.group(1) == "--version"
    step = body.split("## Step 1", 1)[1].split("##", 1)[0]
    assert "sec-rag-client" in step


def test_every_command_the_skill_names_exists_in_the_client():
    parser = build_parser()
    named = set().union(*(named_commands(text) for text in skill_documents().values()))

    commands = {(group, action) for group, actions in COMMANDS.items() for action in actions}
    others = {("--version",), ("doctor",), ("setup",), ("schema",), ("schema", "filings", "search")}
    assert named == commands | others, "the skill names the seven, schema, doctor, setup, --version"
    for group, action in commands:
        args = parser.parse_args([group, action, "--output", "json", "--request-json", "-"])
        assert (args.group, args.action) == (group, action)
    assert parser.parse_args(["doctor"]).group == "doctor"
    assert parser.parse_args(["schema"]).group == "schema"
    one = parser.parse_args(["schema", "filings", "search"])
    assert (one.schema_group, one.schema_action) == ("filings", "search")
    # `setup` is dispatched before the main parser, which only lists it; the skill names it with and
    # without --replace-token, and the setup parser must accept that option.
    assert setup.build_parser().parse_args(["--replace-token"]).replace_token is True


def test_skill_sends_the_user_to_setup_and_never_runs_it_or_asks_for_a_token():
    # The sentences about `sec-rag setup`, each in its place.
    body = skill_documents()["SKILL.md"]
    step_one = body.split("## Step 1", 1)[1].split("##", 1)[0]
    rules = " ".join(body.split("## Rules that always apply", 1)[1].split("##", 1)[0].split())
    rows = dict(re.findall(r"^\| (\d) \| .*? \| (.*?) \|$", body, flags=re.MULTILINE))

    assert "Quick start section" in step_one and "`sec-rag setup` in their own terminal" in step_one
    assert "Never run `sec-rag setup`" in rules
    assert "Never ask the user for a token in the conversation" in rules
    assert "`sec-rag setup` in their own terminal" in rows["3"]
    assert "`sec-rag setup --replace-token` in their own terminal" in rows["5"]


def test_the_version_flag_the_skill_names_prints_the_identity(capsys):
    with pytest.raises(SystemExit) as stop:
        build_parser().parse_args(["--version"])

    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("sec-rag-client")


def test_exit_codes_2_3_5_and_7_point_to_doctor():
    body = skill_documents()["SKILL.md"]
    rows = dict(re.findall(r"^\| (\d) \| .*? \| (.*?) \|$", body, flags=re.MULTILINE))

    for code in ("2", "3", "5", "7"):
        assert "`sec-rag doctor`" in rows[code]


def test_every_reference_file_the_skill_names_exists_next_to_it():
    for text in skill_documents().values():
        for name in re.findall(r"`(references/[a-z]+\.md)`", text):
            assert name in SKILL_FILES


def test_exit_code_table_lists_codes_0_and_2_to_7_with_their_error_classes():
    body = skill_documents()["SKILL.md"]
    rows = re.findall(r"^\| (\d) \| (.*?) \|", body, flags=re.MULTILINE)

    assert [int(code) for code, _ in rows] == [0, 2, 3, 4, 5, 6, 7]
    classes = {
        2: "invalid_request",
        3: "configuration_error",
        4: "internal_error",
        5: "authentication_error",
        6: "rate_limited",
        7: "service_unavailable",
    }
    meanings = {int(code): meaning for code, meaning in rows}
    for code, error_class in classes.items():
        assert f"`{error_class}`" in meanings[code]
    assert "without `error_class`" in meanings[0]


# Every item of the skill's prose that has the structure of an address or a path, per file. A
# host, a URL, an address, a home path or a drive path in the text is not in these sets.
ALLOWED_STRUCTURED_ITEMS = {
    "SKILL.md": {"/c", "references/commands.md", "references/workflow.md", "request.json"},
    "references/commands.md": {"10-K/A", "10-Q/A", "USD/shares"},
    "references/workflow.md": {"SKILL.md", "references/commands.md"},
}


def test_every_skill_file_has_an_exact_allowed_set_of_structured_items():
    assert set(ALLOWED_STRUCTURED_ITEMS) == SKILL_FILES


@pytest.mark.parametrize("name", sorted(SKILL_FILES))
def test_skill_files_name_only_the_allowed_addresses_and_paths(name):
    text = skill_documents()[name]

    assert structured_items(text) == ALLOWED_STRUCTURED_ITEMS[name]
    assert TOKEN not in text
