"""The report of a run: its fields, the redaction of secrets, the deltas against a
baseline and the reading of a baseline."""

from __future__ import annotations

import datetime
import json

import pytest

from sec_rag.pipeline_eval.gate import evaluate_gate
from sec_rag.pipeline_eval.report import (
    REPORT_DATA_FILE,
    REPORT_TEXT_FILE,
    ReportError,
    RunMetadata,
    build_report,
    gate_fields,
    load_baseline,
    retrieval_section,
    write_report,
)
from sec_rag.pipeline_eval.retrieval_summary import summarize_run
from sec_rag.pipeline_eval.settings import SETTINGS_PATH, load_settings
from sec_rag.pipeline_eval.variants import production_variant
from tests.pipeline_eval_run_support import retrieval, retrieval_run

SETTINGS = load_settings(SETTINGS_PATH)
PRODUCTION = production_variant()
SECRET = "sk-test-5bd1e0aa77"
CASES = [retrieval("R1", 1, language="en"), retrieval("R2", 2, language="pl")]
RUN_ID = "20261211-101500-abc123"
BASELINE_ID = "20261210-090000-def456"
WHEN = datetime.datetime(2026, 12, 11, 10, 15, tzinfo=datetime.UTC)


def metadata(run_id=RUN_ID) -> RunMetadata:
    return RunMetadata(
        run_id=run_id, profile="gate", started_at=WHEN,
        ended_at=WHEN + datetime.timedelta(minutes=3), git_commit="abc123", uncommitted_changes=False,
        configuration_digest="c" * 64, corpus_digest="d" * 64, parser_version="parser-1",
        prices_read_on=datetime.date(2026, 12, 9),
        cases={"retrieval": {"cases": 2, "approved": 2, "gating": 2}})


def report(score=0.5, run_id=RUN_ID, variant=PRODUCTION, warnings=(), baseline=None,
           thresholds=SETTINGS.thresholds):
    run = retrieval_run([variant], CASES, lambda *_: score)
    summaries = summarize_run(run, [variant], CASES, SETTINGS.prices)
    gate = evaluate_gate(retrieval=summaries[0], checks=(), checks_stopped=None,
                         thresholds=thresholds)
    fields = gate_fields(gate)
    return build_report(
        metadata(run_id), status=fields["status"], exit_code=fields["exit_code"],
        incomplete_reasons=fields["incomplete_reasons"], thresholds=fields["thresholds"],
        retrieval=retrieval_section(run, summaries, [variant]), warnings=warnings,
        baseline=baseline)


def test_a_report_has_exactly_the_fields_of_the_specification():
    data = report()

    assert set(data) == {
        "version", "run_id", "profile", "started_at", "ended_at", "git_commit",
        "uncommitted_changes", "configuration_digest", "corpus_digest", "parser_version",
        "prices_read_on", "cases", "status", "exit_code", "incomplete_reasons", "thresholds",
        "retrieval", "search_checks", "sweep", "service", "warnings", "baseline"}
    assert data["cases"] == {"retrieval": {"cases": 2, "approved": 2, "gating": 2}}
    assert data["prices_read_on"] == "2026-12-09"
    assert data["search_checks"] is None and data["sweep"] is None and data["service"] is None
    variant = data["retrieval"]["variants"][0]
    assert variant["metrics"]["evidence_recall_at_budget"] == 0.5
    assert set(variant["by_language"]) == {"en", "pl"}
    # 5 query embedding tokens and 100 rerank tokens per case at 0.02 and 0.05 per million.
    assert variant["costs"]["per_query"] == pytest.approx((5 * 0.02 + 100 * 0.05) / 1e6)
    assert variant["models"] == {"embedding": "openai/text-embedding-3-small/1536",
                                 "reranker": "voyage/rerank-3"}


def test_the_written_report_names_secrets_instead_of_their_values(tmp_path):
    data = report(warnings=[f"the provider answered with the key {SECRET} in its text"])
    data["retrieval"]["variants"][0]["reason"] = f"Bearer {SECRET}"

    document = write_report(tmp_path / RUN_ID, data, {"OPENAI_API_KEY": SECRET})

    written = json.loads((tmp_path / RUN_ID / REPORT_DATA_FILE).read_text(encoding="utf-8"))
    text = document.read_text(encoding="utf-8")
    assert document.name == REPORT_TEXT_FILE
    assert SECRET not in json.dumps(written) and SECRET not in text
    assert "OPENAI_API_KEY" in written["warnings"][0]
    assert "OPENAI_API_KEY" in text


def test_the_markdown_says_that_provisional_thresholds_are_not_applied(tmp_path):
    provisional = SETTINGS.thresholds.model_copy(update={"provisional": True})

    document = write_report(tmp_path / RUN_ID, report(thresholds=provisional), {})

    text = document.read_text(encoding="utf-8")
    assert "the thresholds are provisional" in text
    assert "none of them is applied" in text


def test_a_baseline_adds_deltas_of_the_figures_both_runs_hold():
    baseline = report(score=0.25, run_id=BASELINE_ID)
    data = report(score=0.75, baseline=baseline)

    deltas = data["baseline"]
    assert deltas["run_id"] == BASELINE_ID
    recall = deltas["variants"]["production"]["evidence_recall_at_budget"]
    assert recall == {"baseline": 0.25, "now": 0.75, "delta": 0.5}
    assert deltas["variants"]["production"]["model_change"] is False


def test_a_model_change_between_the_runs_is_marked():
    baseline = report(run_id=BASELINE_ID)
    other_reranker = PRODUCTION.model_copy(update={"query": PRODUCTION.query.model_copy(
        update={"reranker": PRODUCTION.query.reranker.model_copy(update={"model": "rerank-2.5"})})})

    data = report(variant=other_reranker, baseline=baseline)

    assert data["baseline"]["variants"]["production"]["model_change"] is True


def test_a_baseline_is_read_from_its_run_directory(tmp_path):
    write_report(tmp_path / BASELINE_ID, report(run_id=BASELINE_ID), {})

    assert load_baseline(tmp_path, BASELINE_ID)["run_id"] == BASELINE_ID


@pytest.mark.parametrize("run_id", ["20261209-000000-000000", "../escape", "latest"])
def test_a_baseline_that_cannot_be_used_is_refused(tmp_path, run_id):
    with pytest.raises(ReportError):
        load_baseline(tmp_path, run_id)


def test_a_baseline_of_another_run_is_refused(tmp_path):
    write_report(tmp_path / BASELINE_ID, report(run_id=RUN_ID), {})

    with pytest.raises(ReportError, match="not a report"):
        load_baseline(tmp_path, BASELINE_ID)
