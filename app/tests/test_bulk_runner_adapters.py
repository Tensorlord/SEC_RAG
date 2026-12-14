"""Adapter-side telemetry: SEC HTTP counts, parse/chunk timings, process memory."""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from sec_rag.bulk.sec_http import SecHttpClient

FIXTURES = Path(__file__).parent / "fixtures"
ADAPTERS = json.loads((FIXTURES / "runner_adapter_telemetry.v1.json").read_text())


def sec_client(folder, responses, identity_fixture):
    config = identity_fixture["config"].copy()
    config["budget_database"] = str(Path(folder) / config["budget_database"])
    queue = iter(responses)

    def respond(request):
        scenario = next(queue)
        return httpx.Response(
            scenario["status"], headers=scenario["headers"], content=scenario["body"].encode()
        )

    environment = {config["identity_environment_variable"]: identity_fixture["identity"]}
    return config, environment, httpx.MockTransport(respond)


def test_sec_source_reports_http_requests_retries_redirects_and_statuses():
    from sec_rag.bulk.runner_cli import SecSource

    spec = ADAPTERS["sec_source"]
    http = json.loads((FIXTURES / spec["http_fixture"]).read_text())
    with tempfile.TemporaryDirectory() as folder:
        config, environment, transport = sec_client(folder, http["responses"], http)
        with patch.dict(os.environ, environment), SecHttpClient(config, transport=transport) as client:
            source = SecSource(client, "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_compact}/{accession}-index.html")
            source.get(http["url"])
            telemetry = source.drain_telemetry()
            for key in spec["timing_keys"]:
                value = telemetry.pop(key)
                assert isinstance(value, float) and value >= 0
            assert telemetry == spec["expected"]
            assert source.drain_telemetry() == {
                **spec["second_drain_expected"],
                **{key: 0.0 for key in spec["timing_keys"]},
            }


def test_sec_source_counts_a_terminal_denial_before_raising():
    from sec_rag.bulk.runner_cli import SecSource

    spec = ADAPTERS["sec_source"]
    http = json.loads((FIXTURES / spec["http_fixture"]).read_text())
    denied = [{"status": spec["denied"]["status"], "headers": {}, "body": ""}]
    with tempfile.TemporaryDirectory() as folder:
        config, environment, transport = sec_client(folder, denied, http)
        with patch.dict(os.environ, environment), SecHttpClient(config, transport=transport) as client:
            source = SecSource(client, "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_compact}/{accession}-index.html")
            with pytest.raises(httpx.HTTPStatusError):
                source.get(http["url"])
            telemetry = source.drain_telemetry()
            for key in spec["timing_keys"]:
                telemetry.pop(key)
            assert telemetry == spec["denied"]["expected"]


class FakeClock:
    def __init__(self, start):
        self.now = start

    def __call__(self):
        return self.now


@dataclass
class Document:
    text: str


@dataclass
class Chunk:
    chunk_id: str


def test_instrumented_parse_separates_parse_chunk_and_token_counter_time():
    from sec_rag.bulk.runner_cli import InstrumentedParse

    spec = ADAPTERS["parse_stage"]
    clock = FakeClock(spec["clock_start"])
    seen = {}

    def parse_fn(raw, metadata):
        seen["metadata"] = metadata
        clock.now += spec["costs"]["parse"]
        return Document(raw.decode())

    def chunk_fn(document, counters):
        clock.now += spec["costs"]["chunk_overhead"]
        assert set(counters) == set(spec["counters"])
        chunks = []
        for index in range(spec["chunks"]):
            for counter in counters.values():
                counter("text")
            chunks.append(Chunk(f"chunk-{index}"))
        return chunks

    def counter(text):
        clock.now += spec["costs"]["token_counter_call"]
        return 1

    stage = InstrumentedParse(parse_fn, chunk_fn, {name: counter for name in spec["counters"]}, clock=clock)
    document, chunks = stage(b"body", spec["manifest"])
    assert document == {"text": "body"}
    assert [chunk["chunk_id"] for chunk in chunks] == [f"chunk-{i}" for i in range(spec["chunks"])]
    assert seen["metadata"]["form_type"] == spec["expected_metadata_form_type"]
    assert stage.drain_telemetry() == spec["expected_telemetry"]
    assert stage.drain_telemetry() == spec["expected_after_drain"]


def test_process_memory_probe_reports_positive_resident_and_peak_bytes():
    from sec_rag.bulk.process_memory import process_memory

    sample = process_memory()
    minimum = ADAPTERS["process_memory"]["minimum_bytes"]
    assert sample["rss_bytes"] >= minimum
    assert sample["peak_rss_bytes"] >= sample["rss_bytes"]
