"""Smoke tests — verify the package is importable and settings resolve correctly.

These tests run without a live database or API key by monkeypatching the
minimum required environment variables.
"""

from __future__ import annotations

import pytest


def test_import_sec_rag() -> None:
    """The top-level sec_rag package must be importable without side effects."""
    import sec_rag  # noqa: F401  (import-only, no assertions needed)


def test_get_settings_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_settings() must return a Settings instance when required env vars are present."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-testkey1234567890abcdef")
    monkeypatch.setenv("SEC_USER_AGENT", "Test User testuser@example.com")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv(
        "DATABASE_URL", "postgresql+psycopg://sec_user:devsecret@localhost:5432/sec_rag"
    )

    # Clear lru_cache so monkeypatched env is picked up
    from sec_rag.config import get_settings

    get_settings.cache_clear()

    cfg = get_settings()

    assert cfg.OPENAI_API_KEY == "sk-testkey1234567890abcdef"
    assert "example.com" in cfg.SEC_USER_AGENT
    assert cfg.GENERATION_MODEL == "gpt-5.4-mini"
    assert cfg.EMBEDDING_MODEL == "text-embedding-3-small"

    # Cleanup: reset cache so subsequent tests start fresh
    get_settings.cache_clear()


def test_print_resolved_redacts_db_password(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """print_resolved() must not expose the DATABASE_URL password in cleartext."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-testkey1234567890abcdef")
    monkeypatch.setenv("SEC_USER_AGENT", "Test User testuser@example.com")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg://sec_user:supersecretpassword@localhost:5432/sec_rag",
    )

    from sec_rag.config import get_settings

    get_settings.cache_clear()

    get_settings().print_resolved()
    get_settings.cache_clear()

    captured = capsys.readouterr()
    assert "supersecretpassword" not in captured.out


def test_env_file_is_absolute_and_anchored_to_app() -> None:
    """env_file must be an absolute path at app/.env, independent of the CWD."""
    from pathlib import Path

    from sec_rag.config import Settings

    env_file = Settings.model_config.get("env_file")
    assert env_file is not None, "env_file must be configured"
    path = Path(env_file)
    assert path.is_absolute(), f"env_file must be absolute (CWD-independent), got {path!r}"
    assert path.name == ".env"
    assert path.parent.name == "app", f"env_file must live in app/, got parent {path.parent!r}"


def test_sec_user_agent_rejects_missing_email(monkeypatch: pytest.MonkeyPatch) -> None:
    """SEC_USER_AGENT without an email-like token must raise ValidationError."""
    from pydantic import ValidationError

    from sec_rag.config import Settings, get_settings

    get_settings.cache_clear()

    monkeypatch.setenv("OPENAI_API_KEY", "sk-testkey1234567890abcdef")
    monkeypatch.setenv("SEC_USER_AGENT", "JustANameNoEmail")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://u:p@localhost/db")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")

    with pytest.raises(ValidationError, match="email"):
        Settings()

    get_settings.cache_clear()
