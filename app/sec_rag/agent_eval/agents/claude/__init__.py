"""Sessions of Claude Code through the Claude Agent SDK, on the user's subscription.

:func:`run_session` runs one session in the session environment it is given and returns its
trace. ``claude_agent_sdk`` is imported only in the process that runs a session.
"""

from sec_rag.agent_eval.agents.claude.loaded_content import PINNED_SDK_VERSION, TOKEN_NAME
from sec_rag.agent_eval.agents.claude.session import run_session

__all__ = ["PINNED_SDK_VERSION", "TOKEN_NAME", "run_session"]
