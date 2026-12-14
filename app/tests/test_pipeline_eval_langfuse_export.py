"""The Langfuse export of the pipeline evaluation: one dataset run per variant
with per-item scores, the search checks as categorical scores, run-level scores, only approved
cases, secrets redacted, and a failure that becomes a warning.

A fake with the calls of the Langfuse API client records the payloads.
"""

from __future__ import annotations

import datetime
import json
from types import SimpleNamespace

from sec_rag.pipeline_eval.langfuse_export import (
    RETRIEVAL_DATASET,
    SEARCH_DATASET,
    RunInfo,
    VariantRun,
    export_run,
)
from sec_rag.pipeline_eval.search_checks import CheckResult, Mismatch
from sec_rag.pipeline_eval.variants import production_variant
from tests.pipeline_eval_run_support import companies, facts, retrieval, retrieval_run

PRODUCTION = production_variant()
OTHER = PRODUCTION.model_copy(update={
    "name": "c1200f0.p10-dense-none",
    "query": PRODUCTION.query.model_copy(update={"name": "p10-dense-none", "reranker": None})})
SECRETS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test-1", "LANGFUSE_SECRET_KEY": "sk-lf-test-2"}
INFO = RunInfo("20261211-101500-abc123", "gate", "abc123", "c" * 64, "d" * 64,
               datetime.datetime(2026, 12, 11, 10, 20, tzinfo=datetime.UTC))
CASES = [retrieval("R1", 1), retrieval("R2", 2), retrieval("R3", 3, approved=False)]
SEARCH = [facts("F1"), companies("C1"), facts("F2", approved=False)]


class FakeLangfuse:
    def __init__(self, failures=None):
        self.calls = []
        self.failures = failures or {}
        self.datasets = SimpleNamespace(create=self._call("datasets.create",
                                                           SimpleNamespace(id="dataset-id")))
        self.dataset_items = SimpleNamespace(create=self._call("dataset_items.create",
                                                                SimpleNamespace()))
        self.opentelemetry = SimpleNamespace(export_traces=self._call(
            "opentelemetry.export_traces", SimpleNamespace()))
        self.scores = SimpleNamespace(create=self._call("scores.create", SimpleNamespace()))

    def _call(self, name, answer):
        def call(**arguments):
            if name in self.failures:
                raise self.failures[name]
            self.calls.append((name, json.loads(json.dumps(arguments))))
            return answer
        return call

    def connect(self, host, public_key, secret_key):
        return self

    def sent(self, name):
        return [arguments for called, arguments in self.calls if called == name]

    def spans(self):
        return [span for request in self.sent("opentelemetry.export_traces")
                for span in request["resource_spans"][0]["scopeSpans"][0]["spans"]]

    def scores_sent(self):
        return [score for request in self.sent("scores.create") for score in request["request"]]


def attributes(span):
    return {entry["key"]: next(iter(entry["value"].values())) for entry in span["attributes"]}


def variant_runs():
    run = retrieval_run([PRODUCTION, OTHER], CASES, lambda name, _: 0.5)
    return [VariantRun("gate", PRODUCTION, run.variants[0], {"mean_evidence_recall_at_budget": 0.5}),
            VariantRun("gate", OTHER, run.variants[1], {})]


CHECKS = [CheckResult("F1", "facts", True, True, ()),
          CheckResult("C1", "companies", True, True,
                      (Mismatch("expected_cik", "0000000001", "no match"),)),
          CheckResult("F2", "facts", False, False, ())]


def export(fake, **overrides):
    arguments = {"host": "https://cloud.langfuse.com", "cases": CASES + SEARCH,
                 "variant_runs": variant_runs(), "checks": CHECKS, "secrets": SECRETS,
                 "connect": fake.connect} | overrides
    return export_run(INFO, **arguments)


def test_each_variant_is_one_dataset_run_with_one_trace_per_approved_case():
    fake = FakeLangfuse()
    result = export(fake)

    spans = [attributes(span) for span in fake.spans()]
    retrieval_spans = [s for s in spans if s["langfuse.experiment.item.id"].startswith(
        RETRIEVAL_DATASET)]
    runs = {}
    for span in retrieval_spans:
        runs.setdefault(span["langfuse.experiment.name"], []).append(span["langfuse.trace.name"])
    assert runs == {f"{INFO.run_id} production": ["R1", "R2"],
                    f"{INFO.run_id} c1200f0.p10-dense-none": ["R1", "R2"]}
    # One experiment id per run, the same on every item; each item once per run.
    ids = {span["langfuse.experiment.id"] for span in retrieval_spans}
    assert len(ids) == 2
    assert result.warnings == ()
    assert result.traces == 6  # 2 variants x 2 approved cases, plus 2 approved search cases


def test_items_mirror_only_the_approved_cases():
    fake = FakeLangfuse()
    export(fake)

    items = fake.sent("dataset_items.create")
    assert sorted(item["id"] for item in items) == [
        f"{RETRIEVAL_DATASET}:R1", f"{RETRIEVAL_DATASET}:R2", f"{SEARCH_DATASET}:C1",
        f"{SEARCH_DATASET}:F1"]
    assert [d["name"] for d in fake.sent("datasets.create")] == [RETRIEVAL_DATASET,
                                                                  SEARCH_DATASET]


def test_scores_per_item_per_search_check_and_per_run():
    fake = FakeLangfuse()
    export(fake)

    scores = fake.scores_sent()
    numeric = [s for s in scores if s["dataType"] == "NUMERIC" and "traceId" in s]
    assert {s["name"] for s in numeric} == {"evidence_recall_at_budget", "recall_at_k",
                                           "reciprocal_rank", "returned_characters"}
    assert len(numeric) == 4 * 2 * 2
    checks = {s.get("comment"): s["value"]
              for s in scores if s["name"] == "search_check"}
    assert checks == {None: "passed",
                      "expected_cik: expected 0000000001, got no match": "failed"}
    run_level = [s for s in scores if "datasetRunId" in s]
    assert [(s["name"], s["value"]) for s in run_level] == [
        ("mean_evidence_recall_at_budget", 0.5)]


def test_a_repeated_export_sends_the_same_ids():
    first, second = FakeLangfuse(), FakeLangfuse()
    export(first)
    export(second)

    assert [s["id"] for s in first.scores_sent()] == [s["id"] for s in second.scores_sent()]
    assert [s["traceId"] for s in first.spans()] == [s["traceId"] for s in second.spans()]


def test_no_passage_text_or_secret_leaves_the_machine():
    fake = FakeLangfuse()
    export(fake, secrets={**SECRETS, "OPENAI_API_KEY": "Question R1?"})

    text = json.dumps(fake.calls)
    assert "Question R1?" not in text  # redacted where it occurred: the question
    assert "OPENAI_API_KEY" in text
    assert "0123456789" not in text  # the quote of the evidence


def test_a_failed_export_is_a_warning():
    fake = FakeLangfuse(failures={"scores.create": ConnectionError("refused")})
    result = export(fake)

    assert len(result.warnings) == 1
    assert "ConnectionError" in result.warnings[0]


def test_missing_keys_are_a_warning_and_nothing_is_sent():
    fake = FakeLangfuse()
    result = export(fake, secrets={})

    assert fake.calls == []
    assert "LANGFUSE_PUBLIC_KEY" in result.warnings[0]
