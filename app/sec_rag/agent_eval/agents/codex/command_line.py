"""The options of an isolated Codex session on the command line."""

from __future__ import annotations

import json
from collections.abc import Sequence

APPROVAL_POLICY = "never"
FULL_ACCESS_SANDBOX = "danger-full-access"
# Commands run and nothing is written.
READ_ONLY_SANDBOX = "read-only"
# Features that add tools, load content of the user's account or start background processes.
_DISABLED_FEATURES = (
    "apps", "plugins", "remote_plugin", "multi_agent", "multi_agent_v2", "goals",
    "image_generation", "memories", "shell_snapshot", "computer_use", "browser_use",
    "in_app_browser", "daemon_auto_start",
)


def sandbox_mode(*, read_only: bool) -> str:
    return READ_ONLY_SANDBOX if read_only else FULL_ACCESS_SANDBOX


def session_options(*, reasoning_effort: str, read_only: bool) -> list[str]:
    """The options that hold for every Codex process of a session."""
    settings = [
        f'model_reasoning_effort="{reasoning_effort}"',
        "skills.bundled.enabled=false",
        "agents.enabled=false",
        f'approval_policy="{APPROVAL_POLICY}"',
        "allow_login_shell=false",
        "project_doc_max_bytes=0",
        # Hooks, not this setting, deny the web tool, so that an attempt is seen.
        'web_search="live"',
        "analytics.enabled=false",
        "check_for_update_on_startup=false",
        f'sandbox_mode="{sandbox_mode(read_only=read_only)}"',
    ]
    if read_only:
        # Without a Windows sandbox Codex rejects every command in the read-only mode.
        settings.append('windows.sandbox="unelevated"')
    options = [part for setting in settings for part in ("-c", setting)]
    return options + [part for feature in _DISABLED_FEATURES for part in ("--disable", feature)]


def disabled_skills_options(skill_files: Sequence[str]) -> list[str]:
    """The option that switches off the skills with these ``SKILL.md`` files."""
    entries = ",".join(
        f"{{path={json.dumps(path, ensure_ascii=False)}, enabled=false}}" for path in skill_files
    )
    return ["-c", f"skills.config=[{entries}]"]


def exec_arguments(options: Sequence[str], *, model: str, thread_id: str | None) -> list[str]:
    """The arguments of ``codex exec``, which reads the user message from stdin.

    With ``thread_id`` the process continues that thread, whose history the Codex home holds.
    """
    resume = [] if thread_id is None else ["resume"]
    thread = [] if thread_id is None else [thread_id]
    return [
        "exec", *resume, "--json", "--skip-git-repo-check", "--ignore-user-config",
        "--ignore-rules", "--dangerously-bypass-hook-trust", "-m", model, *options, *thread, "-",
    ]
