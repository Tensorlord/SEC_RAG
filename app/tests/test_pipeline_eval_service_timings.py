"""Latency summaries, the join of stage events to requests, and the share they explain."""

from __future__ import annotations

import pytest

from sec_rag.pipeline_eval.service_client import Reply
from sec_rag.pipeline_eval.service_timings import (
    IndexSample,
    Sample,
    SearchBlock,
    join_index_events,
    joined_events,
    latency,
    missing_events,
    summarize_indexing,
    summarize_search_block,
)
from tests.pipeline_eval_service_support import event


def request_id(number: int) -> str:
    """The id the service gave a request: 32 hex digits."""
    return f"{number:032x}"


def reply(wall: float, *, started: float = 0.0, status: str = "ok", error_class=None,
          command: str = "facts search", request: str | None = None) -> Reply:
    return Reply(command, 200, status, {}, error_class, wall, started, started + wall, 1, request)


def sample(wall: float, started: float, *, command: str = "facts search", level: int = 1,
           case_id: str = "F1", number: int | None = None, **options) -> Sample:
    """A sample whose request has the id ``number`` (by default one made from ``started``)."""
    request = request_id(int(started * 10) if number is None else number)
    return Sample(command, case_id, level, 0, reply(wall, started=started, command=command,
                                                    request=request, **options))


def facts_event(seconds: float, number: int):
    return event("facts_search_finished", request_id=request_id(number), status="ok",
                 duration_seconds=seconds)


def block(samples, events, *, level: int = 1, available: bool = True,
          command: str = "facts search") -> SearchBlock:
    return SearchBlock(command, level, tuple(samples), tuple(events), available, 10.0)


# ---------------------------------------------------------------- percentiles


def test_percentiles_are_interpolated_between_the_neighbours_of_their_rank():
    # Five values: the median is the third; the 95th percentile lies at rank 3.8 of 0..4:
    # 4 + 0.8 * (10 - 4) = 8.8.
    summary = latency([10, 1, 4, 2, 3])
    assert (summary.n, summary.p50, summary.maximum) == (5, 3, 10)
    assert summary.p95 == pytest.approx(8.8)


def test_an_even_count_has_its_median_between_the_middle_values():
    summary = latency([1, 2, 3, 4])

    assert summary.p50 == 2.5
    assert summary.p95 == pytest.approx(3.85)  # rank 2.85: 3 + 0.85 * (4 - 3)


def test_no_value_has_no_summary():
    assert latency([]) is None


# ---------------------------------------------------------------- the join


def test_the_events_of_a_serial_block_join_to_their_requests_by_request_id():
    # The events come in another order than the requests: the id decides, not the order.
    samples = [sample(0.1, started=1.0, case_id="F1"), sample(0.2, started=5.0, case_id="F2"),
               sample(0.3, started=9.0, case_id="F3")]
    events = [facts_event(0.24, 90), facts_event(0.08, 10), facts_event(0.16, 50)]

    joined = joined_events(block(samples, events))

    assert [(s.case_id, e.number("duration_seconds")) for s, e in joined] == [
        ("F1", 0.08), ("F2", 0.16), ("F3", 0.24)]


def test_a_concurrent_block_whose_events_arrive_out_of_order_is_joined_per_request():
    # Four requests at once: they started in one order, finished in another, and their events
    # reached the log in a third. Each request's own event is 80 percent of its wall time.
    samples = [sample(0.5, 1.00, level=4, case_id="F1", number=1),
               sample(0.1, 1.01, level=4, case_id="F2", number=2),
               sample(0.3, 1.02, level=4, case_id="F3", number=3),
               sample(0.2, 1.03, level=4, case_id="F4", number=4)]
    events = [facts_event(0.08, 2), facts_event(0.16, 4), facts_event(0.40, 1),
              facts_event(0.24, 3)]
    concurrent = block(samples, events, level=4)

    joined = joined_events(concurrent)
    summary = summarize_search_block(concurrent)

    assert [(s.case_id, e.number("duration_seconds")) for s, e in joined] == [
        ("F1", 0.40), ("F2", 0.08), ("F3", 0.24), ("F4", 0.16)]
    assert summary.events == "joined"
    assert summary.joined == 4
    assert summary.explained_share == pytest.approx(0.88 / 1.1)
    assert summary.stages["duration_seconds"].maximum == pytest.approx(0.40)


def test_the_share_of_the_wall_time_the_events_explain_is_their_sum_over_the_walls():
    samples = [sample(0.1, 1.0), sample(0.2, 5.0), sample(0.3, 9.0)]
    events = [facts_event(0.08, 10), facts_event(0.16, 50), facts_event(0.24, 90)]

    summary = summarize_search_block(block(samples, events))

    # 0.48 s of events over 0.6 s of requests.
    assert summary.explained_share == pytest.approx(0.8)
    assert summary.events == "joined"
    assert summary.client.p50 == pytest.approx(0.2)
    assert summary.stages["duration_seconds"].p50 == pytest.approx(0.16)
    assert summary.requests == 3 and summary.errors == 0


def test_a_request_without_its_event_is_named_and_the_others_stay_joined():
    samples = [sample(0.1, 1.0), sample(0.2, 5.0)]
    block_with_one_event = block(samples, [facts_event(0.08, 10)])

    summary = summarize_search_block(block_with_one_event)

    assert missing_events(block_with_one_event) == (samples[1],)
    assert [s for s, _ in joined_events(block_with_one_event)] == [samples[0]]
    assert summary.events == "missing_events"
    assert summary.joined == 1
    assert summary.explained_share == pytest.approx(0.8)  # 0.08 s of the joined 0.1 s
    assert summary.stages["duration_seconds"].n == 1


def test_an_event_of_another_request_in_the_window_is_not_the_blocks():
    # Another caller's search (or the search that opens an evidence search's operation) wrote
    # an event of the same kind meanwhile.
    samples = [sample(0.1, 1.0)]
    events = [facts_event(5.0, 77), facts_event(0.08, 10)]

    summary = summarize_search_block(block(samples, events))

    assert summary.events == "joined"
    assert summary.stages["duration_seconds"].n == 1
    assert summary.explained_share == pytest.approx(0.8)


def test_without_a_request_id_nothing_is_joined_by_order():
    # An answer that named no id, and an event without one: neither is paired by position.
    unnamed = Sample("facts search", "F1", 1, 0, reply(0.1, started=1.0))
    events = [event("facts_search_finished", status="ok", duration_seconds=0.08)]
    without_id = block([unnamed], events)

    summary = summarize_search_block(without_id)

    assert joined_events(without_id) == ()
    assert summary.events == "missing_events"
    assert summary.explained_share is None
    assert summary.stages["duration_seconds"] is None


def test_an_evidence_search_that_timed_out_wrote_no_event_and_is_not_expected_to_have_one():
    samples = [sample(0.5, 1.0, command="evidence search"),
               sample(95.0, 2.0, command="evidence search", status="timeout")]
    events = [event("evidence_search_finished", request_id=request_id(10), status="ok",
                    duration_seconds=0.4, embed_seconds=0.1, search_seconds=0.1,
                    rerank_seconds=0.2)]

    summary = summarize_search_block(block(samples, events, command="evidence search"))

    assert summary.events == "joined"
    assert summary.explained_share == pytest.approx(0.4 / 0.5)
    assert set(summary.stages) == {"duration_seconds", "embed_seconds", "search_seconds",
                                   "rerank_seconds"}


def test_a_request_the_service_refused_is_an_error_and_not_a_latency():
    samples = [sample(0.1, 1.0), sample(0.01, 2.0, status="rate_limited",
                                        error_class="rate_limited")]

    summary = summarize_search_block(block(samples, [facts_event(0.08, 10)]))

    assert summary.errors == 1
    assert summary.client.n == 1
    assert summary.events == "joined"  # a refused request wrote no event


def test_without_events_the_stages_are_unavailable_and_the_client_times_remain():
    summary = summarize_search_block(block([sample(0.1, 1.0)], [], available=False))

    assert summary.stages == "unavailable"
    assert summary.events == "unavailable"
    assert summary.explained_share is None
    assert summary.client.n == 1


# ---------------------------------------------------------------- indexing


def index_event(job_id: str, **seconds):
    stages = {"fetch": 1.0, "parse": 0.5, "chunk": 0.25, "embed": 2.0, "write": 0.75,
              "verify": 0.25, "publish": 0.25} | seconds
    return event("index_job_finished", job_id=job_id, outcome="ready", chunk_count=100,
                 **{f"{stage}_seconds": value for stage, value in stages.items()})


def test_index_events_join_to_their_jobs_by_job_id_whatever_their_order():
    events = [index_event("job-b"), index_event("job-a"), index_event("job-other")]

    found, missing = join_index_events(["job-a", "job-b", "job-c"], events)

    assert [e.fields["job_id"] for e in found] == ["job-a", "job-b"]
    assert missing == ("job-c",)


def indexed(wall: float, job_id: str, *events) -> IndexSample:
    found, missing = join_index_events([job_id], events)
    return IndexSample((f"acc-{job_id}",), "ready", wall, (job_id,), found, missing)


def test_indexing_reports_the_wall_time_per_bundle_the_stages_and_the_explained_share():
    # The stages of index_event add up to 5.0 s; the first bundle took 6.25 s, the second 8.75 s
    # (embedding 5.0 s instead of 2.0 s, so its stages add up to 8.0 s).
    samples = [indexed(6.25, "a", index_event("a")),
               indexed(8.75, "b", index_event("b", embed=5.0))]

    summary = summarize_indexing(samples, events_available=True)

    assert (summary.bundles, summary.indexed, summary.failed) == (2, 2, 0)
    assert summary.wall.p50 == pytest.approx(7.5)
    assert summary.stages["embed"].p50 == pytest.approx(3.5)
    assert summary.stages["fetch"].maximum == 1.0
    assert summary.explained_share == pytest.approx((5.0 + 8.0) / (6.25 + 8.75))


def test_a_bundle_already_indexed_has_no_time_and_a_failed_one_is_counted():
    samples = [IndexSample(("a",), "already_indexed", None, (), (), ()),
               IndexSample(("b",), "failed", None, ("job-b",), (), ("job-b",)),
               indexed(5.0, "c", index_event("c"))]

    summary = summarize_indexing(samples, events_available=True)

    assert (summary.bundles, summary.indexed, summary.failed) == (3, 1, 1)
    assert summary.wall.n == 1


def test_a_bundle_with_a_job_without_event_is_left_out_of_the_stage_figures():
    samples = [indexed(5.0, "a", index_event("a")), indexed(5.0, "b")]

    summary = summarize_indexing(samples, events_available=True)

    assert summary.stages["fetch"].n == 1
    assert summary.explained_share == pytest.approx(1.0)
    assert summary.wall.n == 2


def test_indexing_without_events_keeps_the_wall_time():
    summary = summarize_indexing([indexed(5.0, "a")], events_available=False)

    assert summary.stages == "unavailable"
    assert summary.explained_share is None
    assert summary.wall.p50 == 5.0
