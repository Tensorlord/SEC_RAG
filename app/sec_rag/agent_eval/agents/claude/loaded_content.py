"""What a Claude session reports at its start: its credential and everything it loaded.

Claude Code lists some built-in plugins, skills and agents also in an isolated session.
They belong to one release of the SDK, which the ``agent-eval`` extra pins; a new pin needs
these lists checked against a new session.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sec_rag.agent_eval.agents.session_types import HarnessFault
from sec_rag.agent_eval.trace import InitReport

# The release of claude-agent-sdk (its bundled CLI is 2.1.332) that the lists below are of.
PINNED_SDK_VERSION = "0.2.189"
BUILTIN_PLUGINS = frozenset(
    {
        "cc-plugin-agents-md@builtin",
        "cc-plugin-plugin-authoring@builtin",
        "cc-plugin-privacy@builtin",
        "cc-plugin-telemetry@builtin",
    }
)
BUILTIN_SKILLS = frozenset({"design", "doctor", "plugin-authoring"})
BUILTIN_AGENTS = frozenset(
    {"claude", "Explore", "general-purpose", "Plan", "statusline-setup"}
)
# The secret, and the environment variable, that holds the token of `claude setup-token`.
TOKEN_NAME = "CLAUDE_CODE_OAUTH_TOKEN"


@dataclass(frozen=True)
class ExpectedContent:
    plugins: frozenset[str]  # the names of the plugins the session is given
    skills: frozenset[str]  # their skills, as <plugin>:<skill>


def check_account(account: Any) -> str:
    """The authentication source in the account of the initialize response, which must be the
    subscription token; anything else is a :class:`HarnessFault`."""
    fields = account if isinstance(account, Mapping) else {}
    token_source = fields.get("tokenSource")
    provider = fields.get("apiProvider")
    key_source = fields.get("apiKeySource")
    if token_source != TOKEN_NAME or provider != "firstParty" or key_source is not None:
        raise HarnessFault(
            "the session does not authenticate with the subscription token: "
            f"tokenSource {token_source!r}, apiProvider {provider!r}, "
            f"apiKeySource {key_source!r}"
        )
    return token_source


def check_init(init: Mapping[str, Any], expected: ExpectedContent) -> None:
    """Refuse an ``init`` message that reports an API key, or anything loaded besides the
    given plugins, their skills and the built-ins, or that lacks one of the given ones."""
    problems = []
    if init.get("apiKeySource") != "none":
        problems.append(f"authentication source apiKeySource {init.get('apiKeySource')!r}")
    try:
        plugins = {plugin["source"] for plugin in init["plugins"]}
        skills = set(init["skills"])
        agents = set(init["agents"])
        mcp_servers = [server["name"] for server in init["mcp_servers"]]
    except (KeyError, TypeError):
        raise HarnessFault(
            "the init message does not list plugins, skills, agents and MCP servers"
        ) from None
    given = {f"{name}@inline" for name in expected.plugins}
    for label, found in (
        ("unexpected plugins", plugins - given - BUILTIN_PLUGINS),
        ("missing plugins", given - plugins),
        ("unexpected skills", skills - expected.skills - BUILTIN_SKILLS),
        ("missing skills", expected.skills - skills),
        ("unexpected agents", agents - BUILTIN_AGENTS),
        ("MCP servers", mcp_servers),
    ):
        if found:
            problems.append(f"{label}: {', '.join(sorted(found))}")
    if init.get("plugin_errors"):
        problems.append("plugin errors")
    if init.get("memory_paths"):
        problems.append("memory paths")
    if problems:
        raise HarnessFault(f"the session is not isolated: {'; '.join(problems)}")


def init_report(init: Mapping[str, Any], auth_source: str) -> InitReport:
    """The trace's record of a checked ``init`` message."""
    return InitReport(
        plugins=tuple(plugin["source"] for plugin in init["plugins"]),
        skills=tuple(init["skills"]),
        mcp_servers=tuple(server["name"] for server in init["mcp_servers"]),
        tools=tuple(init.get("tools", ())),
        auth_source=auth_source,
    )
