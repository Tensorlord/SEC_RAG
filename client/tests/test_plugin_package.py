"""Claude Code plugin and marketplace files, checked structurally and offline."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from conftest import TOKEN, structured_items

REPOSITORY = Path(__file__).resolve().parents[2]
CLIENT_SKILL = REPOSITORY / "client" / "skills" / "sec-rag"
MARKETPLACE_FILE = REPOSITORY / ".claude-plugin" / "marketplace.json"
PLUGIN_DIR = REPOSITORY / "plugins" / "sec-rag"
PLUGIN_FILE = PLUGIN_DIR / ".claude-plugin" / "plugin.json"
PLUGIN_SKILL = PLUGIN_DIR / "skills" / "sec-rag"

# Claude Code's rule for plugin and marketplace names: lowercase words joined by hyphens.
NAME_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
VERSION_PATTERN = re.compile(r"\d+\.\d+\.\d+")
DESCRIPTION = (
    "Skill for answering questions about SEC filings with cited passages and XBRL facts "
    "through the sec-rag command"
)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def files_under(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def frontmatter(skill_file: Path) -> dict[str, str]:
    text = skill_file.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    block = text.split("\n---\n", 1)[0].removeprefix("---\n")
    return dict(line.split(": ", 1) for line in block.splitlines())


def test_plugin_manifest_has_name_version_and_description():
    manifest = load(PLUGIN_FILE)
    assert manifest["name"] == "sec-rag"
    assert NAME_PATTERN.fullmatch(manifest["name"])
    assert VERSION_PATTERN.fullmatch(manifest["version"])
    assert manifest["description"].strip()


def test_plugin_declares_no_component_beyond_the_skill():
    # The skill is found by convention; the manifest must not add paths, hooks or servers, and the
    # plugin has no bin/ launcher (the pipx shim is found on PATH, see plugins/sec-rag/README.md).
    manifest = load(PLUGIN_FILE)
    assert set(manifest) <= {"name", "version", "description", "license", "keywords"}
    top_level = {path.name for path in PLUGIN_DIR.iterdir()}
    assert top_level == {".claude-plugin", "skills", "README.md"}
    assert {path.name for path in (PLUGIN_DIR / ".claude-plugin").iterdir()} == {"plugin.json"}
    assert {path.name for path in (PLUGIN_DIR / "skills").iterdir()} == {"sec-rag"}


def test_marketplace_lists_the_plugin_by_relative_path():
    marketplace = load(MARKETPLACE_FILE)
    assert NAME_PATTERN.fullmatch(marketplace["name"])
    assert marketplace["owner"]["name"].strip()
    assert len(marketplace["plugins"]) == 1
    entry = marketplace["plugins"][0]
    source = entry["source"]
    assert isinstance(source, str)
    assert source.startswith("./")
    assert ".." not in Path(source).parts
    assert (MARKETPLACE_FILE.parent.parent / source).resolve() == PLUGIN_DIR.resolve()
    # The install id is <entry name>@<marketplace>, and Claude Code requires the entry name to
    # equal the manifest name.
    assert entry["name"] == load(PLUGIN_FILE)["name"]


def test_marketplace_entry_version_equals_the_manifest_version():
    # Declared in both places so that neither is silently stale; they must not diverge, or
    # `claude plugin validate` reports a mismatch.
    entry = load(MARKETPLACE_FILE)["plugins"][0]
    assert VERSION_PATTERN.fullmatch(entry["version"])
    assert entry["version"] == load(PLUGIN_FILE)["version"]


def test_plugin_skill_is_a_byte_identical_copy_of_the_client_skill():
    assert files_under(PLUGIN_SKILL) == files_under(CLIENT_SKILL)


def test_plugin_skill_is_named_like_the_plugin():
    # Claude Code lists it as <plugin name>:<skill name>.
    assert frontmatter(PLUGIN_SKILL / "SKILL.md")["name"] == load(PLUGIN_FILE)["name"]


def test_tracked_plugin_and_marketplace_files_are_exactly_the_expected_set():
    skill_files = {f"skills/sec-rag/{name}" for name in files_under(CLIENT_SKILL)}
    assert set(files_under(PLUGIN_DIR)) == {".claude-plugin/plugin.json", "README.md"} | skill_files
    assert set(files_under(MARKETPLACE_FILE.parent)) == {"marketplace.json"}


def test_manifests_hold_exactly_the_expected_keys_and_values():
    manifest = load(PLUGIN_FILE)
    version = manifest.pop("version")
    assert VERSION_PATTERN.fullmatch(version)
    assert manifest == {
        "name": "sec-rag",
        "description": DESCRIPTION,
        "license": "MIT",
        "keywords": ["sec", "filings", "xbrl", "10-k", "10-q"],
    }
    marketplace = load(MARKETPLACE_FILE)
    entry_version = marketplace["plugins"][0].pop("version")
    assert VERSION_PATTERN.fullmatch(entry_version)
    assert marketplace == {
        "name": "sec-rag-marketplace",
        "description": "Claude Code plugins for the SEC RAG service",
        "owner": {"name": "SEC RAG maintainers"},
        "plugins": [{"name": "sec-rag", "source": "./plugins/sec-rag", "description": DESCRIPTION}],
    }


# Every item of the plugin README that has the structure of an address or a path. A host, a URL,
# an e-mail address, a home path or a drive path in the text is not in this set.
README_STRUCTURED_ITEMS = {
    "./plugins/sec-rag",
    ".claude-plugin/marketplace.json",
    ".claude/settings.json",
    ".cmd",
    "/plugin",
    "/reload-plugins",
    "Tensorlord/SEC_RAG",
    "Tensorlord/SEC_RAG#<tag>",
    "AGENTS.md",
    "CLAUDE.md",
    "bin/",
    "client/README.md",
    "client/skills/sec-rag/",
    "client/tests/test_plugin_package.py",
    "github.com",
    "owner/repo",
    "plugins/sec-rag/.claude-plugin/plugin.json",
    "plugins/sec-rag/skills/sec-rag/",
    "sec-rag.exe",
    "sec-rag:sec-rag",
    "sec-rag@inline",
    "sec-rag@sec-rag-marketplace",
    "~/.agents/skills",
    "~/.claude/settings.json",
    "~/.claude/skills",
}


def test_plugin_readme_names_only_the_allowed_addresses_and_paths():
    text = (PLUGIN_DIR / "README.md").read_text(encoding="utf-8")
    items = structured_items(text)
    assert items == README_STRUCTURED_ITEMS
    assert TOKEN not in text


@pytest.mark.parametrize(
    "fragment",
    [
        "claude --plugin-dir ./plugins/sec-rag",
        "claude plugin marketplace add Tensorlord/SEC_RAG --scope user",
        "claude plugin install sec-rag@sec-rag-marketplace --scope user",
        "#<ref>",
        "auto-update",
        "claude plugin marketplace remove sec-rag-marketplace",
    ],
)
def test_readme_documents_the_install_commands(fragment):
    readme = (PLUGIN_DIR / "README.md").read_text(encoding="utf-8")
    assert fragment in readme


def test_readme_install_id_matches_the_files():
    readme = (PLUGIN_DIR / "README.md").read_text(encoding="utf-8")
    entry = load(MARKETPLACE_FILE)["plugins"][0]
    install_id = f"{entry['name']}@{load(MARKETPLACE_FILE)['name']}"
    assert f"claude plugin install {install_id} --scope user" in readme
