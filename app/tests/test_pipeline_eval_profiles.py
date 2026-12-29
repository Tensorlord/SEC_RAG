"""``run --profile gate|sweep|service|deployed`` end to end over doubles: a fake local stack, the
in-memory chunk index with keyword embeddings, the in-memory HTTP service of the service runner's
tests, and a recorded export.

No test reaches Docker, a provider, the SEC, Langfuse or a deployed service.
"""

from __future__ import annotations

import datetime
import json
from contextlib import contextmanager

import pytest

from sec_rag.case_approval import content_sha256
from sec_rag.evaluation_secrets import SecretsUnavailable
from sec_rag.langfuse_client import ExportResult
from sec_rag.local_stack import STACK_SECRET_NAMES, LocalStack, StackError
from sec_rag.pipeline.chunk_index import InMemoryChunkIndex
from sec_rag.pipeline_eval.__main__ import main
from sec_rag.pipeline_eval.corpus import CorpusParser
from sec_rag.pipeline_eval.profiles import Dependencies
from sec_rag.pipeline_eval.retrieval_run import Components
from sec_rag.pipeline_eval.service_client import deployed_client
from sec_rag.pipeline_eval.variants import production_variant
from tests.pipeline_eval_service_support import (
    CIK_A,
    CIK_B,
    TOKEN,
    FakeClock,
    FakeEvents,
    FakeService,
    client_for,
    deployment_document,
    write_client_configuration,
    write_deployment,
)
from tests.pipeline_eval_support import (
    ACCESSION_A,
    ACCESSION_B,
    companies_case,
    facts_case,
    freeze_corpus,
    retrieval_case,
    span,
    write_cases,
    write_settings,
)
from tests.test_pipeline_eval_retrieval_run import KeywordEmbedder, ReversingReranker, SectionParser

ACCESSION_C = "0000000003-24-000003"
ACCESSION_D = "0000000004-24-000004"
CIK_C, CIK_D = "0000000003", "0000000004"
TEXTS = {
    ACCESSION_A: "Item 7. Revenue grew 5 percent to $200 million.\n",
    ACCESSION_B: "Item 1A. Supply of chips is limited.\n",
    ACCESSION_C: "Item 7. Cash was $40 million at year end.\n",
    ACCESSION_D: "Item 2. The company leases its headquarters.\n",
}
CIKS = {ACCESSION_A: CIK_A, ACCESSION_B: CIK_B, ACCESSION_C: CIK_C, ACCESSION_D: CIK_D}
SECRET_VALUES = {"OPENAI_API_KEY": "sk-test-openai-77", "VOYAGE_API_KEY": "pa-test-voyage-88",
                 "SEC_USER_AGENT": "Evaluation tester@example.com",
                 "LANGFUSE_PUBLIC_KEY": "pk-lf-1", "LANGFUSE_SECRET_KEY": "sk-lf-2"}
FACTS_CIKS = ["0000000001", "0000000002"]
RUN_ID = "20261211-101500-abc123"


def retrieval(case_id, accession, quote, split):
    return retrieval_case(id=case_id, filings=[accession], split=split,
                          evidence=[{"alternatives": [span(accession, TEXTS[accession], quote)]}])


CASES = {
    "retrieval": [retrieval("R1", ACCESSION_A, "Revenue grew 5 percent", "tuning"),
                  retrieval("R2", ACCESSION_B, "Supply of chips", "tuning"),
                  retrieval("R3", ACCESSION_C, "Cash was $40 million", "confirmation"),
                  retrieval("R4", ACCESSION_D, "leases its headquarters", "confirmation")],
    "facts": [facts_case()],
    "companies": [companies_case()],
}


@pytest.fixture
def workspace(tmp_path):
    cases, manifest, corpus_root, parser = freeze_corpus(
        tmp_path, TEXTS, CorpusParser(SectionParser(), "parser-1"))
    document = json.loads(manifest.read_text(encoding="utf-8"))
    for filing in document["filings"]:
        filing |= {"cik": CIKS[filing["accession"]], "period": "2024-12-31"}
    manifest.write_text(json.dumps(document), encoding="utf-8")
    approvals = {"version": 1, "approvals": {
        case["id"]: {"date": "2026-12-10", "content_sha256": content_sha256(case)}
        for items in CASES.values() for case in items}}
    write_cases(cases, approvals, **CASES)
    (cases / "facts_companies.json").write_text(json.dumps({"version": 1, "companies": [
        {"cik": cik, "name": "Acme"} for cik in FACTS_CIKS]}), encoding="utf-8")
    settings = write_settings(tmp_path / "pipeline_eval.json", tmp_path / "reports", corpus_root)
    return {"tmp": tmp_path, "cases": cases, "parser": parser, "settings": settings,
            "reports": tmp_path / "reports"}


class Doubles:
    """The doubles of one run and what they saw."""

    def __init__(self, tmp_path, *, stack_failure=None, export_warnings=(), missing=(),
                 failing_reranker=None, commit="abc123", code="code-1", journal=None):
        self.tmp_path = tmp_path
        # The number (from 1) of the reranker whose creation fails like a lost Qdrant.
        self.failing_reranker = failing_reranker
        self.rerankers = 0
        self.commit = commit
        self.code = code
        self.stack_calls = []
        self.secret_requests = []
        self.exports = []
        self.stack_failure = stack_failure
        self.export_warnings = export_warnings
        self.missing = set(missing)
        self.clock = FakeClock()
        self.events = FakeEvents()
        self.journal = journal or (lambda deployment: self.events)
        catalog = {CIK_C: [[ACCESSION_C]], CIK_D: [[ACCESSION_D]]}
        self.service = FakeService(self.clock, self.events, catalog=catalog)
        self.indexes = {}
        self.deployed_calls = 0

    def resolve(self, names):
        self.secret_requests.append(tuple(names))
        if self.missing & set(names):
            raise SecretsUnavailable(f"cannot read the secrets {', '.join(sorted(names))}")
        return {name: SECRET_VALUES[name] for name in names}

    @contextmanager
    def stack(self, settings, **arguments):
        self.stack_calls.append(arguments)
        arguments["work_dir"].mkdir(parents=True, exist_ok=True)
        if self.stack_failure:
            raise StackError(self.stack_failure)
        yield LocalStack("http://127.0.0.1:1", self.tmp_path / "token", self.tmp_path / "logs")

    def components(self, qdrant_url, secrets):
        self.qdrant_url = qdrant_url
        return Components(lambda variant: KeywordEmbedder(), self.reranker,
                          lambda name: self.indexes.setdefault(name, InMemoryChunkIndex()))

    def reranker(self, variant):
        self.rerankers += 1
        if self.rerankers == self.failing_reranker:
            raise ConnectionError("lost")
        return ReversingReranker()

    def client(self, *_):
        return client_for(self.service, self.clock, self.tmp_path)

    def deployed(self, deployment, accessions):
        """The real client of the deployed profile over the in-memory service."""
        self.deployed_calls += 1
        (self.tmp_path / "token").write_text(TOKEN + "\n", encoding="ascii")
        configuration = write_client_configuration(self.tmp_path)
        return deployed_client(
            deployment, accessions, environ={"SEC_RAG_CLIENT_CONFIG": str(configuration)},
            home=self.tmp_path, transport=self.service, clock=self.clock.time,
            monotonic=self.clock.monotonic, sleep=self.clock.sleep)

    def export(self, info, **arguments):
        self.exports.append((info, arguments))
        return ExportResult(traces=1, warnings=tuple(self.export_warnings))

    def dependencies(self):
        return Dependencies(
            resolve_secrets=self.resolve, local_stack=self.stack, components=self.components,
            service_client=self.client, stack_events=lambda stack: self.events,
            deployed_client=self.deployed, journal=self.journal,
            export=self.export, checkout=lambda: (self.commit, False),
            code_digest=lambda: self.code,
            clock=lambda: datetime.datetime(2026, 12, 11, 10, 15, tzinfo=datetime.UTC),
            run_suffix=lambda: "abc123", monotonic=self.clock.monotonic,
            sleep=self.clock.sleep)


def run(workspace, doubles, *argv, settings=None):
    return main(["run", *argv], settings_path=settings or workspace["settings"],
                cases_directory=workspace["cases"], parser=workspace["parser"],
                dependencies=doubles.dependencies())


def report_of(workspace):
    return json.loads((workspace["reports"] / RUN_ID / "report.json").read_text(encoding="utf-8"))


def settings_with(workspace, **sections):
    document = json.loads(workspace["settings"].read_text(encoding="utf-8"))
    for name, values in sections.items():
        document[name] = document[name] | values
    path = workspace["tmp"] / "changed.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


# ---------------------------------------------------------------- gate


def test_the_gate_runs_retrieval_in_process_and_the_checks_through_the_service(workspace,
                                                                                tmp_path):
    settings = settings_with(workspace, thresholds={"provisional": True})
    doubles = Doubles(tmp_path)
    code = run(workspace, doubles, "--profile", "gate", settings=settings)

    report = report_of(workspace)
    # Provisional thresholds: graded, exit 0.
    assert (code, report["status"]) == (0, "provisional")
    assert report["thresholds"]["provisional"] is True
    variant = report["retrieval"]["variants"][0]
    assert variant["name"] == "production" and variant["approved_cases"] == 4
    assert variant["metrics"]["evidence_recall_at_budget"] == 1.0
    assert [kind["passed"] for kind in report["search_checks"]["kinds"]] == [1, 0, 1]
    assert doubles.qdrant_url.startswith("http://127.0.0.1:")
    # The stack loads the facts of the listed companies, indexes nothing itself.
    (stack,) = doubles.stack_calls
    assert stack["facts_companies"] == tuple(FACTS_CIKS) and stack["filings"] == ()
    assert stack["work_dir"] == workspace["reports"] / RUN_ID / "stack"
    assert set(stack["secret_values"]) == set(STACK_SECRET_NAMES)
    assert (workspace["reports"] / RUN_ID / "report.md").exists()


def test_the_gate_exports_one_dataset_run_and_keeps_an_export_warning(workspace, tmp_path):
    doubles = Doubles(tmp_path, export_warnings=["The Langfuse export failed: ConnectionError."])
    code = run(workspace, doubles, "--profile", "gate")

    (info, arguments), = doubles.exports
    assert info.run_id == RUN_ID and info.profile == "gate"
    assert [r.variant.name for r in arguments["variant_runs"]] == ["production"]
    assert [c.case_id for c in arguments["checks"]] == ["F1", "C1"]
    assert set(arguments["secrets"]) == {"LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"}
    assert code == 0
    assert report_of(workspace)["warnings"] == ["The Langfuse export failed: ConnectionError."]


def test_no_langfuse_skips_the_export(workspace, tmp_path):
    doubles = Doubles(tmp_path)
    run(workspace, doubles, "--profile", "gate", "--no-langfuse")

    assert doubles.exports == []
    assert all("LANGFUSE_PUBLIC_KEY" not in names for names in doubles.secret_requests)


def test_a_failing_threshold_exits_1(workspace, tmp_path):
    settings = settings_with(workspace, thresholds={
        "provisional": False, "evidence_recall_at_budget": 0.5, "facts_pass_share": 1.0,
        "filings_pass_share": 1.0, "companies_pass_share": 1.0})
    doubles = Doubles(tmp_path)
    doubles.service.facts = {"facts": []}  # the fact is missing: F1 fails

    code = run(workspace, doubles, "--profile", "gate", settings=settings)

    report = report_of(workspace)
    assert (code, report["status"]) == (1, "failed")
    results = {r["name"]: r["met"] for r in report["thresholds"]["results"]}
    assert results == {"evidence_recall_at_budget": True, "facts_pass_share": False,
                       "filings_pass_share": None, "companies_pass_share": True}


def test_a_stack_failure_exits_2_with_a_report(workspace, tmp_path):
    doubles = Doubles(tmp_path, stack_failure="Docker is not running")
    code = run(workspace, doubles, "--profile", "gate")

    report = report_of(workspace)
    assert (code, report["status"]) == (2, "incomplete")
    assert report["incomplete_reasons"] == ["StackError: Docker is not running"]


def test_a_missing_secret_exits_2_before_anything_starts(workspace, tmp_path):
    doubles = Doubles(tmp_path, missing={"VOYAGE_API_KEY"})
    code = run(workspace, doubles, "--profile", "gate")

    assert code == 2
    assert doubles.stack_calls == []
    assert not (workspace["reports"] / RUN_ID).exists()


def test_chosen_cases_only_run(workspace, tmp_path):
    doubles = Doubles(tmp_path)
    run(workspace, doubles, "--profile", "gate", "--cases", "R1,C1")

    report = report_of(workspace)
    assert report["cases"]["retrieval"] == {"cases": 1, "approved": 1, "gating": 1}
    assert report["cases"]["facts"]["cases"] == 0
    # Without a facts case the stack loads no facts.
    assert doubles.stack_calls[0]["facts_companies"] == ()


def test_a_baseline_run_adds_deltas(workspace, tmp_path):
    run(workspace, Doubles(tmp_path), "--profile", "gate")
    first = workspace["reports"] / RUN_ID
    baseline_id = "20261210-090000-def456"
    first.rename(workspace["reports"] / baseline_id)
    report = json.loads((workspace["reports"] / baseline_id / "report.json").read_text())
    report["run_id"] = baseline_id
    report["retrieval"]["variants"][0]["metrics"]["evidence_recall_at_budget"] = 0.5
    (workspace["reports"] / baseline_id / "report.json").write_text(json.dumps(report))

    run(workspace, Doubles(tmp_path), "--profile", "gate", "--baseline", baseline_id)

    recall = report_of(workspace)["baseline"]["variants"]["production"][
        "evidence_recall_at_budget"]
    assert recall == {"baseline": 0.5, "now": 1.0, "delta": 0.5}


def test_an_unknown_baseline_exits_2_before_the_run(workspace, tmp_path):
    doubles = Doubles(tmp_path)
    code = run(workspace, doubles, "--profile", "gate", "--baseline", "20261201-000000-000000")

    assert code == 2 and doubles.stack_calls == []


# ---------------------------------------------------------------- sweep


def test_the_sweep_selects_on_tuning_and_decides_on_confirmation(workspace, tmp_path):
    production = production_variant()
    settings = settings_with(workspace, sweep={
        "stage_a": {"max_characters": [1200, 600], "boundaries": ["fixed"],
                    "overlap_shares": [0.0]},
        "stage_b": {"candidate_pools": [10], "lexical": [False], "rerankers": ["rerank-3"]},
        "stage_c": {"embeddings": [production.index.embedding.model_dump()]},
    }, statistics={"bootstrap_replicates": 100, "seed": 1, "confidence": 0.95})
    doubles = Doubles(tmp_path)

    code = run(workspace, doubles, "--profile", "sweep", settings=settings)

    report = report_of(workspace)
    sweep = report["sweep"]
    assert [stage["name"] for stage in sweep["stages"]] == ["stage_a", "stage_b", "stage_c"]
    assert all(stage["split"] == "tuning" for stage in sweep["stages"])
    # Only the tuning cases reached the stages; only the confirmation cases the decision.
    for stage in sweep["stages"]:
        assert {case["case_id"] for cases in stage["cases"].values() for case in cases} == {
            "R1", "R2"}
    assert [c["case_id"] for c in sweep["confirmation"]["cases"]["production"]] == ["R3", "R4"]
    assert sweep["decision"]["outcome"] in ("keep_production", "recommend_variant")
    assert {c["name"] for c in sweep["decision"]["conditions"]} == {
        "mean_improvement", "interval_lower_bound", "latency_p95_ratio", "query_cost_ratio",
        "index_cost_ratio"}
    assert (code, report["status"]) == (0, "decided")
    # The stack serves the Qdrant only: no facts.
    assert doubles.stack_calls[0]["facts_companies"] == ()


# ---------------------------------------------------------------- resuming a sweep


def small_sweep(workspace):
    """A sweep of two variants per tuning stage: two rerankers are made in stage A, the third
    in stage B."""
    production = production_variant()
    return settings_with(workspace, sweep={
        "stage_a": {"max_characters": [1200, 600], "boundaries": ["fixed"],
                    "overlap_shares": [0.0]},
        "stage_b": {"candidate_pools": [10], "lexical": [False], "rerankers": ["rerank-3"]},
        "stage_c": {"embeddings": [production.index.embedding.model_dump()]},
    }, statistics={"bootstrap_replicates": 100, "seed": 1, "confidence": 0.95})


def break_in_stage_b(workspace, tmp_path, settings):
    doubles = Doubles(tmp_path, failing_reranker=3)
    assert run(workspace, doubles, "--profile", "sweep", settings=settings) == 2
    return doubles


def stored_files(workspace):
    directory = workspace["reports"] / RUN_ID
    return {path.name: path.read_bytes() for path in directory.glob("stages/*.json")}


def comparable(sweep_section):
    """What of a sweep's report does not depend on the clock."""
    stages = [*sweep_section["stages"], sweep_section["confirmation"]]
    return (
        sorted(sweep_section), sweep_section["selected"], sweep_section["decision"]["outcome"],
        sweep_section["comparison"],
        [(stage["name"], stage["selected"],
          [(row["name"], row["status"], row["metrics"], row["costs"], row["interval"])
           for row in stage["variants"]]) for stage in stages],
    )


def test_a_broken_sweep_keeps_its_finished_stage_and_says_how_to_resume(workspace, tmp_path,
                                                                       capsys):
    break_in_stage_b(workspace, tmp_path, small_sweep(workspace))

    assert report_of(workspace)["incomplete_reasons"] == ["unexpected ConnectionError"]
    assert sorted(stored_files(workspace)) == ["stage_a.json"]
    assert f"run --profile sweep --resume {RUN_ID}" in capsys.readouterr().out


def test_resume_finishes_the_sweep_with_the_report_of_an_unbroken_one(workspace, tmp_path):
    settings = small_sweep(workspace)
    unbroken = Doubles(tmp_path)
    run(workspace, unbroken, "--profile", "sweep", settings=settings)
    expected = report_of(workspace)
    (workspace["reports"] / RUN_ID).rename(workspace["reports"] / "unbroken")
    broken = break_in_stage_b(workspace, tmp_path, settings)
    stage_a = stored_files(workspace)["stage_a.json"]

    resumed = Doubles(tmp_path)
    code = run(workspace, resumed, "--profile", "sweep", "--resume", RUN_ID, settings=settings)

    report = report_of(workspace)
    assert (code, report["status"], report["run_id"]) == (0, "decided", RUN_ID)
    assert sorted(report) == sorted(expected)
    assert comparable(report["sweep"]) == comparable(expected["sweep"])
    # Stage A's two variants were not run again.
    assert resumed.rerankers == unbroken.rerankers - 2
    assert stored_files(workspace)["stage_a.json"] == stage_a
    assert any("stage_a" in warning for warning in report["warnings"])
    (_, exported), = resumed.exports
    assert {r.phase for r in exported["variant_runs"]} == {
        "stage_a", "stage_b", "stage_c", "confirmation"}
    # The stack of the failed attempt may still hold its files.
    assert resumed.stack_calls[0]["work_dir"] != broken.stack_calls[0]["work_dir"]


def change_commit(workspace, settings):
    return {"commit": "def456"}, settings


def change_code(workspace, settings):
    return {"code": "code-2"}, settings


def change_configuration(workspace, settings):
    document = json.loads(settings.read_text(encoding="utf-8"))
    document["statistics"]["seed"] += 1
    settings.write_text(json.dumps(document), encoding="utf-8")
    return {}, settings


def change_case_set(workspace, settings):
    path = workspace["cases"] / "approvals.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["approvals"]["R2"]
    path.write_text(json.dumps(document), encoding="utf-8")
    return {}, settings


def change_corpus(workspace, settings):
    path = workspace["cases"] / "corpus.json"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    return {}, settings


@pytest.mark.parametrize("change, field", [
    (change_commit, "git_commit"),
    (change_code, "code_digest"),
    (change_configuration, "configuration_digest"),
    (change_case_set, "case_set_digest"),
    (change_corpus, "corpus_digest"),
])
def test_resume_refuses_stored_stages_of_other_inputs(workspace, tmp_path, capsys, change, field):
    settings = small_sweep(workspace)
    break_in_stage_b(workspace, tmp_path, settings)
    before, report = stored_files(workspace), report_of(workspace)
    arguments, settings = change(workspace, settings)
    doubles = Doubles(tmp_path, **arguments)
    capsys.readouterr()

    code = run(workspace, doubles, "--profile", "sweep", "--resume", RUN_ID, settings=settings)

    assert code == 2
    assert field in capsys.readouterr().err
    assert doubles.stack_calls == []
    assert stored_files(workspace) == before and report_of(workspace) == report


@pytest.mark.parametrize("arguments", [
    ["--profile", "sweep", "--resume", "20261201-000000-000000"],  # no such run
    ["--profile", "sweep", "--resume", "../elsewhere"],
    ["--profile", "gate", "--resume", RUN_ID],
])
def test_resume_without_a_stored_sweep_starts_nothing(workspace, tmp_path, arguments):
    doubles = Doubles(tmp_path)

    assert run(workspace, doubles, *arguments) == 2
    assert doubles.stack_calls == []


# ---------------------------------------------------------------- service profiles


def test_the_service_profile_indexes_the_corpus_and_times_the_searches(workspace, tmp_path):
    doubles = Doubles(tmp_path)
    code = run(workspace, doubles, "--profile", "service", "--no-langfuse")

    report = report_of(workspace)
    service = report["service"]
    assert (code, report["status"]) == (0, "complete")
    assert service["target"] == "local stack"
    assert service["indexing"]["indexed"] == 4
    commands = {block["command"] for block in service["search"]}
    assert commands == {"evidence search", "facts search", "companies search"}
    assert service["costs"]["price_date"] == "2026-12-09"
    assert service["costs"]["per_indexed_filing"] is not None


def test_the_service_profile_indexes_only_the_filings_of_chosen_cases(workspace, tmp_path):
    doubles = Doubles(tmp_path)
    run(workspace, doubles, "--profile", "service", "--cases", "R1")

    indexed = [request["accessions"] for command, request, _ in doubles.service.requests
               if command == "filings index"]
    assert indexed == [[ACCESSION_A]]


# ---------------------------------------------------------------- deployed


def run_deployed(workspace, doubles, *argv, deployment=None, settings=None):
    path = deployment or write_deployment(workspace["tmp"])
    return run(workspace, doubles, "--profile", "deployed", "--deployment", str(path), *argv,
               settings=settings)


def test_the_deployed_profile_starts_no_stack_and_needs_no_provider_secret(workspace, tmp_path):
    doubles = Doubles(tmp_path, missing=set(STACK_SECRET_NAMES))
    code = run_deployed(workspace, doubles, "--cases", "R1,C1")

    report = report_of(workspace)
    assert code == 0
    assert doubles.stack_calls == [] and doubles.deployed_calls == 1
    assert report["service"]["target"] == "deployed service"
    assert ACCESSION_B not in json.dumps(report["service"]["indexing_samples"])


def test_a_trial_indexes_one_filing_and_searches_three_cases_one_request_at_a_time(workspace,
                                                                                  tmp_path):
    settings = settings_with(workspace, service={"concurrency_levels": [1], "repetitions": 1})
    doubles = Doubles(tmp_path)

    code = run_deployed(workspace, doubles, "--cases", "R1,F1,C1", settings=settings)

    report = report_of(workspace)
    service = report["service"]
    assert (code, report["run_id"], report["profile"]) == (0, RUN_ID, "deployed")
    indexed = [request["accessions"] for command, request, _ in doubles.service.requests
               if command == "filings index"]
    assert indexed == [[ACCESSION_A]]
    blocks = {(block["command"], block["level"]): block for block in service["search"]}
    assert set(blocks) == {("evidence search", 1), ("facts search", 1), ("companies search", 1)}
    for block in blocks.values():
        assert block["requests"] == 1
        assert {"p50", "p95"} <= set(block["client"])
        assert {"p50", "p95"} <= set(block["stages"]["duration_seconds"])
    assert {"embed_seconds", "search_seconds", "rerank_seconds"} <= set(
        blocks[("evidence search", 1)]["stages"])
    assert service["costs"]["per_query"] is not None
    assert service["requests_sent"] == len(doubles.service.requests)
    assert [sample["waited_seconds"] for sample in service["indexing_samples"]] == [0]
    markdown = (workspace["reports"] / RUN_ID / "report.md").read_text(encoding="utf-8")
    assert "without the pacing wait before `filings index` and gateway retry delays" in markdown
    for name in ("report.json", "report.md"):
        assert TOKEN not in (workspace["reports"] / RUN_ID / name).read_text(encoding="utf-8")


def test_the_caps_of_the_deployment_file_stop_a_deployed_run_with_exit_2(workspace, tmp_path):
    caps = deployment_document(tmp_path)["caps"] | {"requests": 4}
    doubles = Doubles(tmp_path)

    code = run_deployed(workspace, doubles, "--cases", "R1,C1",
                        deployment=write_deployment(tmp_path, caps=caps))

    service = report_of(workspace)["service"]
    assert code == 2
    assert (service["stopped"], service["requests_sent"]) == ("requests", 4)
    assert len(doubles.service.requests) == 4


def test_a_deployed_run_without_a_usable_ssh_target_reports_client_times_and_warns(workspace,
                                                                                   tmp_path):
    # The journal source the run really uses, not the fake events.
    doubles = Doubles(tmp_path, journal=Dependencies(resolve_secrets=dict).journal)
    path = write_deployment(tmp_path)
    (tmp_path / "key").unlink()

    code = run_deployed(workspace, doubles, "--cases", "R1,C1", deployment=path)

    report = report_of(workspace)
    assert code == 0
    assert report["service"]["events_available"] is False
    assert [block["stages"] for block in report["service"]["search"]] == ["unavailable"] * len(
        report["service"]["search"])
    assert report["service"]["search"][0]["client"]["n"] > 0
    markdown = (workspace["reports"] / RUN_ID / "report.md").read_text(encoding="utf-8")
    assert "stage events unavailable." in markdown
    assert any("stage events unavailable" in warning and "journal.ssh.identity_file" in warning
               for warning in report["warnings"])
    assert "host.example.invalid" not in json.dumps(report)


def test_a_journal_that_fails_after_some_readings_is_reported_as_partly_unavailable(workspace,
                                                                                    tmp_path):
    doubles = Doubles(tmp_path)
    doubles.events.fails_from_reading = 3  # the index job and the first search block are read
    settings = settings_with(workspace, service={"concurrency_levels": [1], "repetitions": 1})

    code = run_deployed(workspace, doubles, "--cases", "R1,F1,C1", settings=settings)

    service = report_of(workspace)["service"]
    assert code == 0
    assert service["events_available"] is False
    assert service["indexing"]["stages"] != "unavailable"
    markdown = (workspace["reports"] / RUN_ID / "report.md").read_text(encoding="utf-8")
    assert "stage events partly unavailable." in markdown


def test_a_deployed_run_reads_late_events_as_often_as_the_deployment_file_says(workspace,
                                                                             tmp_path):
    journal = deployment_document(tmp_path)["journal"] | {"read_attempts": 2,
                                                          "read_delay_seconds": 7.0}
    doubles = Doubles(tmp_path)
    doubles.events.hidden_names = {"companies_search_finished"}
    settings = settings_with(workspace, service={"concurrency_levels": [1], "repetitions": 1})

    code = run_deployed(workspace, doubles, "--cases", "C1", settings=settings,
                        deployment=write_deployment(tmp_path, journal=journal))

    assert code == 0
    assert doubles.clock.sleeps.count(7.0) == 1  # two reads


@pytest.mark.parametrize("profile", ["deployed", "service"])
def test_the_deployment_file_goes_with_the_deployed_profile_and_only_with_it(
    workspace, tmp_path, capsys, profile,
):
    doubles = Doubles(tmp_path)
    option = () if profile == "deployed" else (
        "--deployment", str(write_deployment(tmp_path)))

    code = run(workspace, doubles, "--profile", profile, *option)

    assert code == 2
    assert "--deployment" in capsys.readouterr().err
    assert doubles.stack_calls == [] and doubles.service.requests == []
