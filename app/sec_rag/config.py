"""Typed settings for the SEC EDGAR RAG pipeline.

All configuration is loaded from environment variables (or a .env file).
Use `Settings()` to obtain a settings instance or `get_settings()` for a
cached singleton.

Example:
    from sec_rag.config import get_settings
    cfg = get_settings()
    print(cfg.OPENAI_API_KEY)
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Anchor .env to app/ (the directory containing the sec_rag package) so settings
# load regardless of the current working directory. Resolved from this module's location.
_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


class SecAccessSettings(BaseSettings):
    """What a process that loads SEC data into the database reads: the SEC contact and
    the database. The facts refresh starts with these alone (no provider key, no Qdrant).
    """

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # SEC EDGAR
    # ------------------------------------------------------------------ #
    SEC_USER_AGENT: str = Field(
        ...,
        description='Required by SEC fair-access policy. Format: "Name email@example.com".',
    )

    @field_validator("SEC_USER_AGENT")
    @classmethod
    def _validate_sec_user_agent(cls, v: str) -> str:
        """Enforce non-empty value containing an email-like token (SEC policy)."""
        v = v.strip()
        if not v:
            raise ValueError("SEC_USER_AGENT must not be empty.")
        # Must contain at least one token that looks like an email address.
        if not re.search(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}", v):
            raise ValueError(
                'SEC_USER_AGENT must contain an email address, e.g. "Your Name you@example.com".'
            )
        return v

    # ------------------------------------------------------------------ #
    # Database
    # ------------------------------------------------------------------ #
    # The engine is a SYNC create_engine with the postgresql+psycopg:// URL, for simplicity.
    DATABASE_URL: str = Field(
        ...,
        description=(
            "PostgreSQL connection string, e.g. "
            "postgresql+psycopg://<user>:<password>@<host>:5432/<database>"
        ),
    )


class Settings(SecAccessSettings):
    """Application-wide settings, loaded from environment / .env."""

    # ------------------------------------------------------------------ #
    # Provider secrets
    # ------------------------------------------------------------------ #
    OPENAI_API_KEY: str = Field(
        ...,
        description="OpenAI API key — used for both embeddings and generation.",
    )

    # ------------------------------------------------------------------ #
    # Vector store
    # ------------------------------------------------------------------ #
    QDRANT_URL: str = Field(..., description="Qdrant REST endpoint.")

    # ------------------------------------------------------------------ #
    # Models (configurable, not hardcoded in call sites)
    # ------------------------------------------------------------------ #
    GENERATION_MODEL: str = Field(
        default="gpt-5.4-mini",
        description="OpenAI model used for generation (gpt-5.4-mini by default).",
    )
    EMBEDDING_MODEL: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model.",
    )

    # ------------------------------------------------------------------ #
    # Retrieval hyper-parameters
    # ------------------------------------------------------------------ #
    TOP_K: int = Field(
        default=30,
        description="Number of candidates to retrieve before reranking.",
    )

    def print_resolved(self) -> None:
        """Print all resolved settings to stdout (masks secrets)."""
        data = self.model_dump()
        # Mask the OpenAI API key
        for key in ("OPENAI_API_KEY",):
            if data.get(key):
                data[key] = data[key][:6] + "..." + data[key][-4:]
        # Redact the password component from any URL-shaped field
        for key, val in data.items():
            if isinstance(val, str) and val.startswith(("postgresql", "postgres", "http", "https")):
                try:
                    parsed = urlparse(val)
                    if parsed.password:
                        # Replace password with asterisks
                        redacted = parsed._replace(
                            netloc=parsed.netloc.replace(f":{parsed.password}@", ":***@")
                        )
                        data[key] = urlunparse(redacted)
                except Exception:  # noqa: BLE001
                    pass
        for k, v in data.items():
            print(f"  {k} = {v!r}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()


if __name__ == "__main__":
    print("Resolved settings:")
    get_settings().print_resolved()
