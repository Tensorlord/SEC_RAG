"""The contract of an agent session: what an adapter takes, returns and raises."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from sec_rag.agent_eval.settings import AgentConfiguration, Layer, SessionLimits
from sec_rag.agent_eval.trace import Trace, Turn
from sec_rag.errors import ConfigurationError


class HarnessFault(ConfigurationError):
    """The session could not be run: a fault of the harness or of the agent's start, which
    ends the run with exit 2. An agent that fails its task is not a fault; its trace says so.
    The text holds no secret."""


class UsageLimitReached(HarnessFault):
    """The subscription's usage limit: the run stops at once and keeps its results so far."""


@dataclass(frozen=True)
class SessionRequest:
    run_id: str
    case_id: str
    layer: Layer  # "trigger" stops at the first decisive event; the other layers run in full
    agent: AgentConfiguration
    run_index: int
    prompt: str
    limits: SessionLimits


@dataclass(frozen=True)
class FollowUp:
    # How the turn ended; None: it could not be classified, which fails the session.
    end: Literal["answer", "offer", "question", "announcement", "gave_up"] | None
    reply: str | None  # sent as the next user turn; None ends the session


class UserSide(Protocol):
    """The user of a full session. Both calls get every turn so far, and every turn after the
    first one is a reply already sent: a repeated session starts again with the first turn,
    so the number of replies must be taken from the turns, not counted in the object."""

    def follow_up(self, turns: tuple[Turn, ...]) -> FollowUp:
        """After the agent ended its turn: how it ended, and what the user says next."""
        ...

    def answer_questions(
        self, turns: tuple[Turn, ...], questions: tuple[str, ...]
    ) -> str | None:
        """The answer to every question of one ``ask_user`` call, or None, which ends the
        session. It is called while the agent waits, so it must return promptly."""
        ...


@dataclass(frozen=True)
class SessionOutcome:
    trace: Trace  # with the records of the sec-rag calls
    # What the assertion ``no_config_read`` compares the paths of the file tools with: the
    # files, and the directory the agent worked in. Both are removed when the session ends.
    config_paths: tuple[Path, ...]
    working_directory: Path
    attempts: int  # 2 when the session was repeated after a model-service failure
