"""The settings file of the pipeline evaluation."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from sec_rag.pipeline_eval.settings import (
    SETTINGS_PATH,
    SettingsError,
    load_deployment,
    load_settings,
)
from tests.pipeline_eval_service_support import deployment_document, write_deployment

REPOSITORY = Path(__file__).resolve().parents[2]


def write(tmp_path, **changes) -> Path:
    # Valid sections come from the checked-in file; each test changes one thing.
    document = json.loads(SETTINGS_PATH.read_text(encoding="utf-8")) | {
        "report_root": (tmp_path / "reports").as_posix(),
        "corpus_root": (tmp_path / "corpus").as_posix(),
    } | changes
    path = tmp_path / "pipeline_eval.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_the_checked_in_settings_name_directories_outside_every_repository():
    settings = load_settings(SETTINGS_PATH)

    for directory in (settings.report_root, settings.corpus_root):
        assert directory.is_absolute()
        assert REPOSITORY not in directory.parents


def test_valid_settings_load(tmp_path):
    settings = load_settings(write(tmp_path))

    assert settings.corpus_root == tmp_path / "corpus"
    assert settings.report_root == tmp_path / "reports"


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"surprise": 1}, "surprise"),
        ({"version": 2}, "version"),
        ({"report_root": "reports"}, "report_root"),
        ({"corpus_root": (REPOSITORY / "corpus").as_posix()}, "corpus_root"),
        ({"corpus_root": None}, "corpus_root"),
    ],
    ids=["unknown field", "other version", "relative path", "inside a repository", "no path"],
)
def test_settings_that_cannot_be_used_name_the_field(tmp_path, changes, field):
    with pytest.raises(SettingsError, match=field):
        load_settings(write(tmp_path, **changes))


def test_the_checked_in_settings_hold_the_service_measurements_and_the_dated_prices():
    settings = load_settings(SETTINGS_PATH)

    assert settings.service.repetitions >= 1
    assert 1 in settings.service.concurrency_levels
    assert settings.prices.read_on.isoformat() == "2026-12-09"
    assert settings.prices.embedding["openai/text-embedding-3-small"].input == 0.02
    assert settings.prices.rerank["voyage/rerank-3"].input == 0.05


@pytest.mark.parametrize(
    ("section", "change", "field"),
    [
        ("service", {"repetitions": 0}, "service.repetitions"),
        ("service", {"concurrency_levels": []}, "service.concurrency_levels"),
        ("service", {"concurrency_levels": [2, 2]}, "service.concurrency_levels"),
        ("service", {"extra": 1}, "service.extra"),
        ("prices", {"read_on": "yesterday"}, "prices.read_on"),
        ("prices", {"embedding": {"openai/m": {"input": -1, "source": "x"}}},
         "prices.embedding.openai/m.input"),
    ],
)
def test_a_section_that_cannot_be_used_names_its_field(tmp_path, section, change, field):
    document = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))

    with pytest.raises(SettingsError, match=field):
        load_settings(write(tmp_path, **{section: document[section] | change}))


def test_a_missing_key_is_refused(tmp_path):
    path = write(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["report_root"]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(SettingsError, match="report_root"):
        load_settings(path)


def test_the_checked_in_settings_hold_the_sweep_the_rule_and_the_thresholds():
    settings = load_settings(SETTINGS_PATH)

    # The configured evaluation: budget 12000, k 10, coverage 0.8; replicates 10000, confidence
    # 0.95; minimum improvement 0.05; the grids of stages A, B (with the 2.5 rerankers) and C
    # (seven embedding rows).
    assert (settings.retrieval.budget_characters, settings.retrieval.k,
            settings.retrieval.coverage_threshold) == (12000, 10, 0.8)
    assert (settings.statistics.bootstrap_replicates, settings.statistics.confidence) == (
        10000, 0.95)
    assert settings.decision_rule.min_improvement == 0.05
    assert settings.sweep.stage_a.max_characters == (600, 900, 1200, 1800, 2400)
    assert settings.sweep.stage_a.boundaries == ("fixed", "block")
    assert settings.sweep.stage_a.overlap_shares == (0.0, 0.15)
    assert settings.sweep.stage_b.candidate_pools == (10, 30, 50)
    assert set(settings.sweep.stage_b.rerankers) == {
        "rerank-3", "rerank-3-lite", "rerank-2.5", "rerank-2.5-lite", None}
    assert [(e.provider, e.model, e.dimensions) for e in settings.sweep.stage_c.embeddings] == [
        ("openai", "text-embedding-3-small", 1536), ("openai", "text-embedding-3-large", 3072),
        ("openai", "text-embedding-3-large", 1024), ("voyage", "voyage-4-lite", 1024),
        ("voyage", "voyage-4", 1024), ("voyage", "voyage-4-large", 1024),
        ("voyage", "voyage-finance-2", 1024)]
    # Every model of the grids has a dated price.
    assert {f"{e.provider}/{e.model}" for e in settings.sweep.stage_c.embeddings} <= set(
        settings.prices.embedding)
    assert {f"voyage/{m}" for m in settings.sweep.stage_b.rerankers if m} <= set(
        settings.prices.rerank)
    # The user's thresholds (2026-12-11) from the baseline gate run 20261211-120721-1879f0;
    # filings_pass_share from gate run 20261211-123127-6d84df after the fiscal-year fix.
    # All four are set, so the thresholds are no longer provisional.
    assert settings.thresholds.values() == {
        "evidence_recall_at_budget": 0.70, "facts_pass_share": 1.0,
        "filings_pass_share": 1.0, "companies_pass_share": 1.0}
    assert settings.thresholds.provisional is False
    assert settings.langfuse.host == "https://cloud.langfuse.com"


@pytest.mark.parametrize(
    ("section", "change", "field"),
    [
        ("retrieval", {"coverage_threshold": 0}, "retrieval.coverage_threshold"),
        ("statistics", {"confidence": 1.0}, "statistics.confidence"),
        ("decision_rule", {"min_improvement": 0}, "decision_rule.min_improvement"),
        ("thresholds", {"provisional": False, "filings_pass_share": None}, "thresholds"),
        ("thresholds", {"facts_pass_share": 1.5}, "thresholds.facts_pass_share"),
        ("langfuse", {"enabled": "yes"}, "langfuse.enabled"),
    ],
)
def test_a_new_section_that_cannot_be_used_names_its_field(tmp_path, section, change, field):
    document = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))

    with pytest.raises(SettingsError, match=field):
        load_settings(write(tmp_path, **{section: document[section] | change}))


def test_a_stage_c_row_the_embedder_refuses_is_refused(tmp_path):
    document = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    row = document["sweep"]["stage_c"]["embeddings"][3] | {"endpoint": None}
    sweep = document["sweep"] | {"stage_c": {"embeddings": [row]}}

    with pytest.raises(SettingsError, match="sweep.stage_c.embeddings"):
        load_settings(write(tmp_path, sweep=sweep))


# ---------------------------------------------------------------- the deployment file


def test_a_deployment_file_gives_the_caps_the_gateway_retries_and_the_journal(tmp_path):
    loaded = load_deployment(write_deployment(tmp_path))

    assert (loaded.caps.requests, loaded.caps.index_requests) == (500, 10)
    assert loaded.gateway_retry.statuses == (530,)
    assert loaded.journal.units == ("example-http.service", "example-worker.service")
    assert loaded.journal.command == "journalctl"


@pytest.mark.parametrize(
    ("section", "change", "field"),
    [
        ("caps", {"requests": 0}, "caps.requests"),
        ("caps", {"extra": 1}, "caps.extra"),
        ("gateway_retry", {"statuses": [200]}, "gateway_retry.statuses"),
        ("gateway_retry", {"attempts": 0}, "gateway_retry.attempts"),
        ("journal", {"units": ["example-http.service; reboot"]}, "journal.units"),
        ("journal", {"units": []}, "journal.units"),
        ("journal", {"command": " "}, "journal.command"),
        ("journal", {"timeout_seconds": 0}, "journal.timeout_seconds"),
        ("journal", {"read_attempts": 0}, "journal.read_attempts"),
        ("journal", {"read_delay_seconds": -1}, "journal.read_delay_seconds"),
    ],
)
def test_a_deployment_file_that_cannot_be_used_names_its_field(tmp_path, section, change, field):
    values = deployment_document(tmp_path)[section] | change

    # The message holds the file's path too, so the field is matched as it is reported.
    with pytest.raises(SettingsError, match=re.escape(field) + r"(\.\d+)?: "):
        load_deployment(write_deployment(tmp_path, **{section: values}))


@pytest.mark.parametrize("section", ["version", "caps", "gateway_retry", "journal"])
def test_a_deployment_file_without_a_section_is_refused(tmp_path, section):
    path = write_deployment(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    del document[section]
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(SettingsError, match=f"{section}: Field required"):
        load_deployment(path)


def test_a_deployment_file_inside_a_git_repository_is_refused(tmp_path):
    (tmp_path / "checkout" / ".git").mkdir(parents=True)
    path = write_deployment(tmp_path / "checkout")

    with pytest.raises(SettingsError, match="outside every git repository"):
        load_deployment(path)
