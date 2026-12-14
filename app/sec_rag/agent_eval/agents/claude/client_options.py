"""The options of the SDK client that keep a session to what its environment gives it.

None of them can carry a credential or change how the session authenticates: no settings
source, settings file, extra environment or command line option is given to the CLI.
"""

from __future__ import annotations

from typing import Any

from sec_rag.agent_eval.session_environment import SessionEnvironment

# The longest message of the CLI that the SDK accepts: a tool result with long passages.
_MAX_MESSAGE_BYTES = 20 * 1024 * 1024


def client_options(
    environment: SessionEnvironment, model: str, max_turns: int
) -> dict[str, Any]:
    """The options of the SDK client, as JSON data."""
    return {
        "model": model,
        "cwd": str(environment.working_directory),
        # Without a preset the SDK replaces the system prompt of Claude Code by nothing.
        "system_prompt": {"type": "preset", "preset": "claude_code"},
        "setting_sources": [],
        "strict_mcp_config": True,
        "plugins": [
            {"type": "local", "path": str(plugin.directory)} for plugin in environment.plugins
        ],
        "skills": sorted(skill.name for skill in environment.skills),
        "permission_mode": "default",
        "max_turns": max_turns,
        "max_buffer_size": _MAX_MESSAGE_BYTES,
    }
