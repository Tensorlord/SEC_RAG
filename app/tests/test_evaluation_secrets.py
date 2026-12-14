"""Resolving the secrets of an evaluation from the environment or the secret store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sec_rag.evaluation_secrets import SecretsUnavailable, resolve_secrets


def test_secrets_come_from_the_process_environment_where_it_has_them(tmp_path):
    environment = {"FIRST_KEY": "one", "SECOND_KEY": "two"}

    values = resolve_secrets(
        ["FIRST_KEY", "SECOND_KEY"], environ=environment, config_directory=tmp_path
    )

    assert values == environment


@pytest.mark.parametrize("operator", [False, True], ids=["checkout", "operator-configuration"])
def test_a_missing_secret_is_named_with_the_file_that_names_its_store(tmp_path, operator):
    directory = tmp_path / ("operator" if operator else "checkout")
    directory.mkdir()
    (directory / "secrets.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "source": "environment",
                "bitwarden_project_id": "",
                "bitwarden_access_token_file": "",
                "process_secrets": [],
                "required_secrets": [],
            }
        ),
        encoding="utf-8",
    )
    environment = {"FIRST_KEY": "the-value-of-the-first", "SECOND_KEY": "  "}
    if operator:
        environment["SEC_RAG_CONFIG"] = str(directory / "service.json")

    with pytest.raises(SecretsUnavailable) as failed:
        resolve_secrets(
            ["FIRST_KEY", "SECOND_KEY"],
            environ=environment,
            config_directory=tmp_path / "checkout",
        )

    text = str(failed.value)
    assert "SECOND_KEY" in text and "FIRST_KEY" not in text
    assert str(Path(directory) / "secrets.json") in text
    assert "the-value-of-the-first" not in text
