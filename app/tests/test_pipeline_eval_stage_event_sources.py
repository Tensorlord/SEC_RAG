"""Stage events read from the local stack's logs."""

from __future__ import annotations

import pytest

from sec_rag.pipeline.stage_events import stage_event_line
from sec_rag.pipeline_eval.stage_event_records import LogFileSource, parse_event_line

FACTS = {"request_id": "5f0c9a1e2b3d4c5e6f708192a3b4c5d6", "status": "ok",
         "duration_seconds": 0.25}
FACTS_LINE = stage_event_line("facts_search_finished", FACTS)


# ---------------------------------------------------------------- one line


def test_a_line_that_is_exactly_one_event_is_read():
    event = parse_event_line(FACTS_LINE)

    assert event.name == "facts_search_finished"
    assert dict(event.fields) == {"event": "facts_search_finished", **FACTS}
    assert event.number("duration_seconds") == 0.25


@pytest.mark.parametrize(
    "line",
    [
        "INFO sec_rag started",
        '{"event":"facts_search_finished","request_id":null,"status":"ok"}',  # a field is missing
        '{"event":"facts_search_finished","request_id":null,"status":"ok","duration_seconds":1,'
        '"question":"x"}',
        # the field set before search events carried the request id: not read, never joined
        '{"event":"facts_search_finished","status":"ok","duration_seconds":1}',
        '{"event":"unknown_event","status":"ok"}',
        '{"status":"ok"}',
        "[1, 2]",
        "{not json",
    ],
    ids=["log text", "missing field", "extra field", "without request id", "unknown event",
         "no event", "array", "broken json"],
)
def test_any_other_line_is_not_an_event(line):
    assert parse_event_line(line) is None


# ---------------------------------------------------------------- log files


def test_a_log_source_reads_only_what_was_written_between_two_marks(tmp_path):
    service, worker = tmp_path / "service.log", tmp_path / "worker.log"
    service.write_text("log text\n" + FACTS_LINE + "\n", encoding="utf-8")
    worker.write_text("", encoding="utf-8")
    source = LogFileSource([service, worker])
    first = source.mark()
    with service.open("a", encoding="utf-8") as handle:
        handle.write(stage_event_line("facts_search_finished", FACTS | {"status": "no_match"}) + "\n")
        handle.write("other text\n")
    with worker.open("a", encoding="utf-8") as handle:
        handle.write(stage_event_line("companies_search_finished", FACTS) + "\n")
    second = source.mark()
    with service.open("a", encoding="utf-8") as handle:
        handle.write(FACTS_LINE + "\n")

    reading = source.events_between(first, second)

    assert reading.available
    assert sorted((e.name, e.fields["status"]) for e in reading.events) == [
        ("companies_search_finished", "ok"), ("facts_search_finished", "no_match")]
    assert source.events_between(source.mark(), source.mark()).events == ()


def test_a_line_half_written_at_a_mark_belongs_to_the_next_window_whole(tmp_path):
    log = tmp_path / "service.log"
    log.write_text(FACTS_LINE[:20], encoding="utf-8")  # the service is writing this line
    source = LogFileSource([log])
    first = source.mark()
    with log.open("a", encoding="utf-8") as handle:
        handle.write(FACTS_LINE[20:] + "\n")
    second = source.mark()

    assert source.events_between(first, second).events[0].number("duration_seconds") == 0.25
    assert source.events_between({log: 0}, first).events == ()


def test_a_log_source_tolerates_a_log_that_does_not_exist_yet(tmp_path):
    source = LogFileSource([tmp_path / "worker.log"])

    assert source.events_between(source.mark(), source.mark()).events == ()
