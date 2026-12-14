"""Per-attempt stage telemetry; all scenarios and expectations come from a named JSON fixture."""

import copy
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from tests.test_bulk_runner import FIXTURE, Dependencies, Interrupted

TELEMETRY = json.loads((Path(__file__).parent / "fixtures/runner_telemetry.v1.json").read_text())


class FakeClock:
    """Adapters advance this clock by fixture costs; time never really elapses."""

    def __init__(self, spec):
        self.mono = spec["monotonic_start"]
        self.wall0 = spec["wall_start"]
        self.mono0 = spec["monotonic_start"]

    def monotonic(self):
        return self.mono

    def wall(self):
        return self.wall0 + (self.mono - self.mono0)

    def sleep(self, seconds):
        self.mono += seconds

    def advance(self, seconds):
        self.mono += seconds


class TelemetryDependencies(Dependencies):
    def __init__(self, case, scenario, clock):
        super().__init__(case, scenario)
        self.clock = clock
        self.costs = TELEMETRY["costs"]
        self.verify_result = None

    def get(self, url):
        self.clock.advance(self.costs["sec_get"])
        return super().get(url)

    def drain_telemetry(self):
        return copy.deepcopy(TELEMETRY["sec_telemetry"])

    def parse(self, raw, metadata):
        self.clock.advance(self.costs["parse"])
        return super().parse(raw, metadata)

    def embed_documents(self, texts):
        self.clock.advance(self.costs["embed_batch"])
        return super().embed_documents(texts)

    def upsert(self, points):
        self.clock.advance(self.costs["upsert_batch"])
        super().upsert(points)

    def verify(self, accession, points):
        self.clock.advance(self.costs["verify"])
        if self.verify_result is not None:
            return self.verify_result
        return super().verify(accession, points)

    def delete_accession(self, accession):
        self.clock.advance(self.costs["delete"])
        return super().delete_accession(accession)

    def runner(self, boundary=None):
        from sec_rag.bulk.runner import BulkRunner

        parser = _TelemetryParser(self.parse, TELEMETRY["parser_telemetry"])
        return BulkRunner(
            self.case["config"], sec=self, parser=parser, embedder=self, store=self,
            boundary=boundary, clock=self.clock,
            memory_probe=lambda: copy.deepcopy(TELEMETRY["memory_probe"]),
            session_info=TELEMETRY["session_info"],
        )


class _TelemetryParser:
    def __init__(self, parse, telemetry):
        self.parse = parse
        self.telemetry = telemetry

    def __call__(self, raw, metadata):
        return self.parse(raw, metadata)

    def drain_telemetry(self):
        return copy.deepcopy(self.telemetry)


def setup_telemetry_case(scenario_name):
    scenario = TELEMETRY["scenarios"][scenario_name]
    case = copy.deepcopy(FIXTURE)
    case["config"].update(TELEMETRY["config_additions"])
    case["config"]["root"] = str(Path(case["config"]["root"]) / str(uuid4()))
    for chunk, counts in zip(case["chunks"], TELEMETRY["chunk_token_counts"], strict=True):
        chunk["token_counts"] = counts
    clock = FakeClock(TELEMETRY["clock"])
    deps = TelemetryDependencies(case, scenario["base_scenario"], clock)
    if scenario.get("variant"):
        deps.verify_result = case["variants"][scenario["variant"]]["verify_result"]
    return case, deps, scenario


def assert_row(actual, expected, clock_spec):
    for key, value in expected.items():
        if key == "metrics":
            metrics = {k: v for k, v in actual["metrics"].items() if k != "memory"}
            assert metrics == value, (actual["stage"], actual["attempt"])
            continue
        assert actual[key] == value, (actual["stage"], actual["attempt"], key)
    if expected.get("start_monotonic") is not None:
        wall = clock_spec["wall_start"] + (expected["start_monotonic"] - clock_spec["monotonic_start"])
        assert actual["start_wall"] == wall


def table_rows(runner):
    return runner.stage_table()["rows"]


@pytest.mark.parametrize("scenario_name", ["success", "transient", "permanent", "unavailable", "exhausted"])
def test_every_attempt_records_timing_outcome_and_error_class(scenario_name):
    case, deps, scenario = setup_telemetry_case(scenario_name)
    runner = deps.runner()
    runner.run(case["manifest"])
    rows = table_rows(runner)
    assert len(rows) == len(scenario["rows"])
    for actual, expected in zip(rows, scenario["rows"], strict=True):
        assert_row(actual, expected, TELEMETRY["clock"])
        assert actual["accession"] == case["manifest"][0]["accession"]
        assert actual["session_id"]


def test_attempt_metrics_include_sampled_process_memory_when_probe_supplied():
    case, deps, _ = setup_telemetry_case("success")
    runner = deps.runner()
    runner.run(case["manifest"])
    for row in table_rows(runner):
        assert row["metrics"]["memory"] == {
            "start": TELEMETRY["memory_probe"], "end": TELEMETRY["memory_probe"]
        }


def test_interrupted_attempt_and_resumed_session_are_visible_in_the_raw_table():
    case, deps, scenario = setup_telemetry_case("interrupted")

    def interrupt(name, accession):
        if name == scenario["interrupt_boundary"]:
            raise Interrupted()

    with pytest.raises(Interrupted):
        deps.runner(interrupt).run(case["manifest"])
    runner = deps.runner()
    for actual, expected in zip(table_rows(runner), scenario["first_session_rows"], strict=True):
        assert_row(actual, expected, TELEMETRY["clock"])
    runner.run(case["manifest"])
    table = runner.stage_table()
    expected_rows = scenario["first_session_rows"][:1] + scenario["first_session_rows"][1:] + scenario["resumed_rows"]
    assert [(r["stage"], r["attempt"], r["result"]) for r in table["rows"]] == [
        (r["stage"], r["attempt"], r["result"]) for r in expected_rows
    ]
    for actual, expected in zip(table["rows"][2:], scenario["resumed_rows"], strict=True):
        assert_row(actual, expected, TELEMETRY["clock"])
    first, second = table["sessions"]
    assert first["exit_state"] == scenario["first_session_exit_state"]
    assert second["exit_state"] == scenario["resumed_session_exit_state"]
    assert first["pid"] == second["pid"] == os.getpid()
    assert first["session_id"] != second["session_id"]
    accession = case["manifest"][0]["accession"]
    assert second["start_state"][accession] == scenario["resumed_session_start_state"]
    assert {row["session_id"] for row in table["rows"]} == {first["session_id"], second["session_id"]}


def test_failed_verification_records_reupsert_and_reverify_timings():
    case, deps, scenario = setup_telemetry_case("verification_never_passes")
    runner = deps.runner()
    runner.run(case["manifest"])
    rows = [r for r in table_rows(runner) if r["stage"] == "upserted"]
    assert_row(rows[0], scenario["first_upserted_row"], TELEMETRY["clock"])
    counts = {}
    for row in rows:
        counts[row["result"]] = counts.get(row["result"], 0) + 1
    assert counts == scenario["result_counts"]


def test_raw_table_is_json_serializable_schema_versioned_and_report_writes_it():
    case, deps, _ = setup_telemetry_case("success")
    runner = deps.runner()
    runner.run(case["manifest"])
    destination = Path(case["config"]["root"]) / "table.json"
    report = runner.report(Path(case["config"]["root"]) / "report.json", table_destination=destination)
    saved = json.loads(destination.read_text())
    assert saved["schema_version"] == 1
    assert saved["kind"] == "bulk_runner_stage_table"
    assert saved["telemetry_enabled"] is True
    assert saved["collection"] == case["config"]["collection"]
    assert len(saved["rows"]) == len(TELEMETRY["scenarios"]["success"]["rows"])
    assert report["telemetry"]["stage_runs"] == len(saved["rows"])
    assert saved["accessions"][0]["outcome"] == "ready"
    assert [session["info"] for session in saved["sessions"]] == [TELEMETRY["session_info"]]


def test_profile_without_telemetry_block_keeps_previous_behavior_and_has_empty_table():
    case, deps, _ = setup_telemetry_case("success")
    for key in ("telemetry", "embed_batch_size", "embedding_token_counter"):
        case["config"].pop(key)
    runner = deps.runner()
    runner.run(case["manifest"])
    table = runner.stage_table()
    expected = TELEMETRY["v1_profile_without_telemetry"]
    assert len(table["rows"]) == expected["expected_rows"]
    assert table["telemetry_enabled"] is expected["expected_telemetry_enabled"]
