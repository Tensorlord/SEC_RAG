"""The service runner: cold indexing, search latencies, refusals and the event source."""

from __future__ import annotations

import json

import pytest

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline_eval.service_client import OutsideCorpus
from sec_rag.pipeline_eval.service_run import Timing, run_service_measurements
from sec_rag.pipeline_eval.service_timings import joined_events
from tests.pipeline_eval_service_support import (
    ACCESSION_C,
    CIK_A,
    FakeClock,
    FakeEvents,
    FakeService,
    answer,
    client_for,
    corpus_filing,
    loaded_companies,
    loaded_facts,
    loaded_filings,
    loaded_retrieval,
)
from tests.pipeline_eval_support import ACCESSION_A, ACCESSION_B, TEXT_B, span

CORPUS = [corpus_filing(ACCESSION_A), corpus_filing(ACCESSION_B, cik="0000000002")]
TIMING = Timing(indexing_timeout_seconds=600.0, job_poll_seconds=3.0, event_read_attempts=2,
                event_read_delay_seconds=0.5)


def retrieval_cases():
    second = loaded_retrieval(
        id="R2", filings=[ACCESSION_B],
        evidence=[{"alternatives": [span(ACCESSION_B, TEXT_B, "Supply of chips is limited")]}])
    return [loaded_retrieval(), second]


def all_cases():
    return [loaded_facts(), loaded_facts(id="F2"), loaded_filings(), loaded_filings(id="G2"),
            loaded_companies(), loaded_companies(id="C2"), *retrieval_cases()]


def setup(tmp_path, *, events=None, indexable=True, **options):
    clock = FakeClock()
    events = events or FakeEvents()
    service = FakeService(clock, events, **options)
    client = client_for(
        service, clock, tmp_path, indexable={ACCESSION_A, ACCESSION_B} if indexable else None)
    return clock, events, service, client


def run(clock, events, client, *, cases=None, corpus=CORPUS, levels=(1,), repetitions=3,
        timing=TIMING):
    return run_service_measurements(
        client, events, corpus, all_cases() if cases is None else cases,
        repetitions=repetitions, concurrency_levels=levels, timing=timing,
        monotonic=clock.monotonic, sleep=clock.sleep)


def block(result, command, level=1):
    return next(b for b in result.blocks if b.command == command and b.level == level)


def summary(result, command, level=1):
    return next(s for s in result.search_summaries()
                if s.command == command and s.level == level)


# ---------------------------------------------------------------- a whole run


def test_a_run_indexes_the_corpus_cold_and_times_every_search_command(tmp_path):
    clock, events, service, client = setup(
        tmp_path, index_polls=2,
        durations={"facts search": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                   "filings index": [2.0], "jobs status": [1.0]})

    result = run(clock, events, client)

    assert result.exit_code == 0
    assert result.stopped is None
    assert [b.command for b in result.blocks] == [
        "evidence search", "facts search", "filings search", "companies search"]
    # Each filing: `filings index` takes 2 s, then two polls of 1 s, each after 3 s of waiting.
    assert [s.outcome for s in result.indexing] == ["ready", "ready"]
    assert [s.wall_seconds for s in result.indexing] == pytest.approx([10.0, 10.0])
    assert [s.accessions for s in result.indexing] == [(ACCESSION_A,), (ACCESSION_B,)]
    # Two cases, three repetitions: six requests of 0.1 ... 0.6 s. The median lies between the
    # third and the fourth (0.3 and 0.4); the 95th percentile at rank 4.75 of 0..5.
    facts = summary(result, "facts search")
    assert facts.client.n == 6
    assert facts.client.maximum == pytest.approx(0.6)
    assert facts.client.p50 == pytest.approx(0.35)
    assert facts.client.p95 == pytest.approx(0.575)
    # The service writes 80 percent of each request's time as the event's duration.
    assert facts.events == "joined"
    assert facts.explained_share == pytest.approx(0.8)
    assert facts.stages["duration_seconds"].maximum == pytest.approx(0.48)


def test_the_events_of_the_indexing_join_to_their_jobs_and_explain_half_the_wall_time(tmp_path):
    clock, events, service, client = setup(
        tmp_path, index_polls=2, durations={"filings index": [2.0], "jobs status": [1.0]})

    result = run(clock, events, client, cases=[])

    first = result.indexing[0]
    assert first.job_ids == (f"job-{ACCESSION_A}",)
    assert [e.fields["job_id"] for e in first.events] == [f"job-{ACCESSION_A}"]
    assert first.jobs_without_event == ()
    summary = result.indexing_summary()
    # The stages of a job add up to 5 s of the 10 s the client waited.
    assert summary.explained_share == pytest.approx(0.5)
    assert summary.stages["embed"].p50 == 2.0
    assert result.blocks == ()


def test_each_evidence_search_follows_a_search_that_opens_its_operation(tmp_path):
    clock, events, service, client = setup(tmp_path)

    result = run(clock, events, client, repetitions=2)

    searches = [(name, request) for name, request, _ in service.requests
                if name in ("evidence search", "filings search")]
    evidence = [(i, request) for i, (name, request) in enumerate(searches)
                if name == "evidence search"]
    assert len(evidence) == 4  # two cases, two repetitions
    for position, request in evidence:
        operation = searches[position - 1][1]
        assert operation == {"company": request_company(request, searches, position),
                             "period": "2024-12-31", "form": "10-K"}
        assert request["accessions"] in ([ACCESSION_A], [ACCESSION_B])
        assert request["operation_id"].startswith("op-")
    assert summary(result, "evidence search").requests == 4


def request_company(request, searches, position):
    return searches[position - 1][1]["company"]


def test_every_request_the_run_sent_is_counted(tmp_path):
    clock, events, service, client = setup(tmp_path)

    result = run(clock, events, client)

    assert result.requests_sent == len(service.requests)
    assert result.index_requests_sent == service.count("filings index") == 2
    # Discovery: 2 searches. Evidence: 2 cases x 3 repetitions x (search + evidence).
    assert service.count("evidence search") == 6
    assert service.count("filings search") == 2 + 6 + 6
    assert service.count("facts search") == service.count("companies search") == 6


def test_requests_at_several_levels_make_one_block_each_and_all_their_requests(tmp_path):
    clock, events, service, client = setup(tmp_path)

    result = run(clock, events, client, levels=(1, 2), repetitions=2)

    assert [(b.command, b.level) for b in result.blocks] == [
        (c, level) for level in (1, 2)
        for c in ("evidence search", "facts search", "filings search", "companies search")]
    concurrent = summary(result, "facts search", level=2)
    assert concurrent.requests == 4
    assert concurrent.events == "joined"
    assert concurrent.joined == 4
    assert len(block(result, "facts search", 2).samples) == 4


def test_requests_at_once_are_joined_to_their_own_events_whatever_order_the_events_come_in(
    tmp_path,
):
    # Every request takes a different time and its event is 80 percent of it; the source hands
    # each window's events over last first, so a join by position would pair them wrongly.
    clock, events, service, client = setup(
        tmp_path, events=FakeEvents(reversed_windows=True),
        durations={"facts search": [0.1 * n for n in range(1, 13)],
                   "evidence search": [0.5 * n for n in range(1, 13)]})

    result = run(clock, events, client, levels=(3,), repetitions=3)

    for command in ("evidence search", "facts search", "filings search", "companies search"):
        concurrent = block(result, command, level=3)
        pairs = joined_events(concurrent)
        assert summary(result, command, level=3).events == "joined"
        assert len(pairs) == len(concurrent.samples) == 6
        for sample, stage_event in pairs:
            assert stage_event.fields["request_id"] == sample.reply.request_id
            assert stage_event.number("duration_seconds") == pytest.approx(
                0.8 * service.seconds_by_request[sample.reply.request_id])
    facts = [e.number("duration_seconds") for _, e in joined_events(block(result, "facts search", 3))]
    assert sorted(facts) == pytest.approx([0.08 * n for n in range(1, 7)])


def test_a_retrieval_case_that_is_not_one_bundle_is_not_timed_and_the_run_says_so(tmp_path):
    clock, events, service, client = setup(tmp_path)
    both = loaded_retrieval(id="R9", filings=[ACCESSION_A, ACCESSION_B], evidence=[{
        "alternatives": [span(ACCESSION_A, "Item 7. Revenue grew 5 percent to $200 million.",
                              "Revenue grew")]}])

    result = run(clock, events, client, cases=[both, loaded_facts()])

    assert [b.command for b in result.blocks] == ["facts search"]
    assert any("R9" in warning for warning in result.warnings)
    assert result.exit_code == 0


def test_a_bundle_that_is_already_indexed_is_not_indexed_again(tmp_path):
    clock, events, service, client = setup(tmp_path, indexed={ACCESSION_A, ACCESSION_B})

    result = run(clock, events, client, cases=[loaded_facts()])

    assert service.count("filings index") == 0
    assert [(s.outcome, s.wall_seconds) for s in result.indexing] == [
        ("already_indexed", None)] * 2
    assert result.exit_code == 0


def test_a_catalog_that_asks_for_a_refresh_is_refreshed_before_the_filing_is_found(tmp_path):
    clock, events, service, client = setup(tmp_path)
    service.script["filings search"] = [
        lambda request: answer(200, refresh_required("op-7")), lambda request: None]

    result = run(clock, events, client, cases=[])

    names = [name for name, _, _ in service.requests][:3]
    assert names == ["filings search", "catalog refresh", "filings search"]
    assert [s.outcome for s in result.indexing] == ["ready", "ready"]


def refresh_required(operation_id):
    return json.dumps({"version": 1, "status": "refresh_required", "error_class": None,
                       "body": {"operation_id": operation_id}}).encode()


# ---------------------------------------------------------------- the corpus is the limit


def test_a_bundle_with_a_filing_outside_the_corpus_is_refused_before_anything_is_indexed(
    tmp_path,
):
    clock, events, service, client = setup(
        tmp_path, catalog={CIK_A: [[ACCESSION_A, ACCESSION_C]]})

    with pytest.raises(OutsideCorpus, match=ACCESSION_C):
        run(clock, events, client)

    assert service.count("filings index") == 0


def test_even_a_client_without_a_corpus_list_gets_no_index_request_for_such_a_bundle(tmp_path):
    clock, events, service, client = setup(
        tmp_path, indexable=False, catalog={CIK_A: [[ACCESSION_A, ACCESSION_C]]})

    with pytest.raises(OutsideCorpus):
        run(clock, events, client)

    assert service.count("filings index") == 0


def test_a_corpus_filing_without_a_period_cannot_be_found_and_is_reported(tmp_path):
    clock, events, service, client = setup(tmp_path)

    with pytest.raises(ConfigurationError, match=ACCESSION_A):
        run(clock, events, client, corpus=[corpus_filing(ACCESSION_A, period=None)])

    assert service.requests == []


def test_a_filing_that_is_not_in_the_catalog_ends_the_run_incomplete(tmp_path):
    clock, events, service, client = setup(tmp_path, catalog={CIK_A: []})

    result = run(clock, events, client, cases=[loaded_facts()])

    assert [s.outcome for s in result.indexing] == ["not_in_catalog", "ready"]
    assert result.exit_code == 2
    assert any(ACCESSION_A in warning for warning in result.warnings)


# ---------------------------------------------------------------- indexing that goes wrong


def test_a_job_that_fails_is_part_of_the_result_and_ends_it_incomplete(tmp_path):
    clock, events, service, client = setup(tmp_path, index_polls=2)
    failed = json.dumps({"version": 1, "status": "failed", "body": {}, "error_class": None})
    service.script["jobs status"] = [lambda request: answer(200, failed.encode())]

    result = run(clock, events, client, cases=[loaded_facts()])

    assert {s.outcome for s in result.indexing} == {"failed"}
    assert result.exit_code == 2
    assert result.indexing_summary().failed == 2


def test_indexing_that_does_not_finish_in_time_is_a_timeout(tmp_path):
    clock, events, service, client = setup(tmp_path, index_polls=1000)
    timing = Timing(indexing_timeout_seconds=7.0, job_poll_seconds=3.0, event_read_attempts=1,
                    event_read_delay_seconds=0.0)

    result = run(clock, events, client, cases=[], timing=timing)

    assert [s.outcome for s in result.indexing] == ["timeout", "timeout"]
    assert result.exit_code == 2


def test_a_job_whose_event_never_comes_is_listed_without_one_and_the_run_warns(tmp_path):
    events = FakeEvents()
    events.hidden_names = {"index_job_finished"}
    clock, events, service, client = setup(tmp_path, events=events)

    result = run(clock, events, client, cases=[])

    assert [s.jobs_without_event for s in result.indexing] == [
        (f"job-{ACCESSION_A}",), (f"job-{ACCESSION_B}",)]
    assert any("index_job_finished" in warning for warning in result.warnings)
    assert result.indexing_summary().explained_share is None
    assert result.exit_code == 0


# ---------------------------------------------------------------- the service's limits


def refusal():
    limited = json.dumps({"version": 1, "status": "rate_limited", "body": {},
                          "error_class": "rate_limited"}).encode()
    return lambda request: answer(429, limited)


def test_the_service_refusing_the_caller_ends_the_run_with_what_was_measured(tmp_path):
    clock, events, service, client = setup(tmp_path)
    service.script["facts search"] = [refusal()]

    result = run(clock, events, client)

    assert result.stopped == "rate_limited"
    assert result.exit_code == 2
    assert [b.command for b in result.blocks] == ["evidence search"]


def test_a_refusal_in_the_middle_of_indexing_marks_that_bundle_stopped(tmp_path):
    clock, events, service, client = setup(tmp_path)
    service.script["filings index"] = [lambda request: None, refusal()]

    result = run(clock, events, client)

    assert service.count("filings index") == 2
    assert result.stopped == "rate_limited"
    assert [s.outcome for s in result.indexing] == ["ready", "stopped"]
    assert result.blocks == ()
    assert result.exit_code == 2


# ---------------------------------------------------------------- the event source


def test_an_unreadable_event_source_leaves_client_times_and_marks_the_stages_unavailable(
    tmp_path,
):
    events = FakeEvents()
    events.available = False
    clock, events, service, client = setup(tmp_path, events=events)

    result = run(clock, events, client)

    assert result.exit_code == 0
    assert not result.events_available
    assert result.warnings == ("stage events unavailable: the log cannot be read",)
    facts = summary(result, "facts search")
    assert facts.stages == "unavailable"
    assert facts.events == "unavailable"
    assert facts.client.n == 6
    indexing = result.indexing_summary()
    assert indexing.stages == "unavailable"
    assert indexing.wall.n == 2
