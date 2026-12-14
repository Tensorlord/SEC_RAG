"""Hermetic lifecycle checks, all scenario data selected from a named fixture."""

import atexit
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from sec_rag.bulk.runner import BulkRunner, RetryableError, UnavailablePrimary

FIXTURE = json.loads((Path(__file__).parent / "fixtures/bulk_runner.v1.json").read_text())
# The runner writes real archives, checkpoints and readiness files under its root and requires
# the root's drive to be the configured one. Tests run under a temporary directory on whatever
# drive the temporary directory is on, not under the fixture's placeholder root.
TEST_RUN_ROOT = Path(tempfile.mkdtemp(prefix="bulk-runner-tests-"))
atexit.register(shutil.rmtree, TEST_RUN_ROOT, ignore_errors=True)
FIXTURE["config"]["root"] = str(TEST_RUN_ROOT)
FIXTURE["config"]["required_drive"] = PureWindowsPath(TEST_RUN_ROOT).drive
ADAPTER_FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/runner_adapters.v1.json").read_text()
)


def setup_case(scenario="success"):
    case = copy.deepcopy(FIXTURE)
    config = case["config"]
    config["root"] = str(Path(config["root"]) / str(uuid4()))
    return case, Dependencies(case, scenario)


class Dependencies:
    def __init__(self, case, scenario):
        self.case = case
        self.scenario = case["scenarios"][scenario]
        self.downloads = 0
        self.verified = False
        self.failed_store = False
        self.points = {}

    def get(self, url):
        self.downloads += 1
        failure_accession = self.scenario.get("failure_accession")
        should_fail = self.downloads <= self.scenario["sec_failures"]
        if failure_accession:
            failed_row = next(row for row in self.case["manifest"]
                              if row["accession"] == failure_accession)
            should_fail = url == failed_row["primary_document_url"]
        if should_fail:
            if self.scenario["unavailable"]:
                raise UnavailablePrimary(self.case["errors"]["unavailable"])
            if self.scenario["permanent"]:
                raise ValueError(self.case["errors"]["permanent"])
            raise RetryableError(self.case["errors"]["transient"])
        raw = self.case["raw"].encode()
        return SimpleNamespace(content=raw, url=url, retrieved_at=self.case["manifest"][0]["filed_date"],
                               status_code=200, sha256=hashlib.sha256(raw).hexdigest())

    def parse(self, raw, metadata):
        assert raw == self.case["raw"].encode()
        assert metadata["accession"] in {row["accession"] for row in self.case["manifest"]}
        return self.case["document"], self.case["chunks"]

    def embed_documents(self, texts):
        chunks = self.case["chunks"]
        start = next(i for i, chunk in enumerate(chunks) if chunk["text"] == texts[0])
        assert texts == [chunk["text"] for chunk in chunks[start:start + len(texts)]]
        return self.case["vectors"][start:start + len(texts)]

    def upsert(self, points):
        for point in points:
            self.points[point["id"]] = point
        if self.scenario["partial_store_failure"] and not self.failed_store:
            self.failed_store = True
            raise RetryableError(self.case["errors"]["transient"])

    def verify(self, accession, points):
        selected = {point_id: point for point_id, point in self.points.items()
                    if point["payload"]["accession"] == accession}
        self.verified = len(selected) == len(points) and all(
            selected.get(point["id"]) == point for point in points
        )
        return self.verified

    def delete_accession(self, accession):
        for point_id, point in list(self.points.items()):
            if point["payload"]["accession"] == accession:
                del self.points[point_id]
        return not any(point["payload"]["accession"] == accession for point in self.points.values())

    def runner(self, boundary=None):
        return BulkRunner(self.case["config"], sec=self, parser=self.parse,
                          embedder=self, store=self, boundary=boundary)


def test_success_is_verified_before_ready():
    case, deps = setup_case()
    runner = deps.runner()
    report = runner.run(case["manifest"])
    assert report["complete"] == case["expected"]["complete"]
    assert report["outcomes"]["ready"] == case["expected"]["ready"]
    assert deps.verified
    assert len(deps.points) == case["expected"]["point_count"]
    readiness = json.loads((Path(case["config"]["root"]) / case["config"]["readiness_filename"]).read_text())
    assert readiness["point_count"] == case["expected"]["point_count"]
    assert readiness["ready_accessions"][case["manifest"][0]["accession"]] == [
        chunk["chunk_id"] for chunk in case["chunks"]
    ]
    runner.run(case["manifest"])
    assert deps.downloads == case["expected"]["download_calls"]
    assert len(deps.points) == case["expected"]["point_count"]


@pytest.mark.parametrize("scenario", ["transient", "permanent", "exhausted", "unavailable", "partial_write"])
def test_terminal_outcomes_and_bounded_retries(scenario):
    case, deps = setup_case(scenario)
    report = deps.runner().run(case["manifest"])
    assert report["complete"] == case["expected"]["complete"]
    if scenario in ("transient", "partial_write"):
        assert report["outcomes"]["ready"] == case["expected"]["ready"]
        assert len(deps.points) == case["expected"]["point_count"]
    elif scenario == "unavailable":
        assert report["outcomes"]["unavailable"] == case["expected"]["unavailable"]
    else:
        assert report["outcomes"]["failed"] == case["expected"]["terminal_failed"]
    if scenario in ("transient", "exhausted"):
        assert deps.downloads == case["expected"]["retry_calls"]


class Interrupted(BaseException):
    pass


@pytest.mark.parametrize("boundary", FIXTURE["boundaries"])
def test_resume_at_every_boundary(boundary):
    case, deps = setup_case()

    def interrupt(name, accession):
        if name == boundary:
            raise Interrupted()

    with pytest.raises(Interrupted):
        deps.runner(interrupt).run(case["manifest"])
    readiness = json.loads((Path(case["config"]["root"]) / case["config"]["readiness_filename"]).read_text())
    assert readiness["unresolved_accessions"] == [row["accession"] for row in case["manifest"]]
    assert not readiness["ready_accessions"]
    report = deps.runner().run(case["manifest"])
    assert report["outcomes"]["ready"] == case["expected"]["ready"]
    assert report["complete"] == case["expected"]["complete"]
    assert len(deps.points) == case["expected"]["point_count"]
    assert deps.verified


@pytest.mark.parametrize("boundary,points_live", [
    ("downloaded", False), ("upsert_batch", True), ("upserted", True),
    ("verified", True), ("ready", True),
])
def test_corrupt_archive_fails_closed(boundary, points_live):
    """An integrity failure on resume removes live points, whichever stage had written them."""
    case, deps = setup_case()

    def interrupt(name, accession):
        if name == boundary:
            raise Interrupted()

    with pytest.raises(Interrupted):
        deps.runner(interrupt).run(case["manifest"])
    assert bool(deps.points) == points_live
    path = next(Path(case["config"]["root"]).rglob("primary.raw"))
    path.write_bytes(case["document"]["text"].encode())
    report = deps.runner().run(case["manifest"])
    assert report["outcomes"]["failed"] == case["expected"]["terminal_failed"]
    assert case["errors"]["hash"] in report["accessions"][0]["reason"]
    assert not deps.points
    readiness = json.loads((Path(case["config"]["root"]) / case["config"]["readiness_filename"]).read_text())
    assert readiness["point_count"] == 0
    assert not readiness["ready_accessions"]
    assert readiness["failed_accessions"] == [row["accession"] for row in case["manifest"]]


def test_process_exit_then_restart():
    case, _ = setup_case()
    root = Path(case["config"]["root"])
    root.mkdir(parents=True)
    config_path = root / case["process"]["config_file"]
    config_path.write_text(json.dumps(case), encoding="utf-8")
    helper = Path(__file__).parent / "bulk_runner_process.py"
    first = subprocess.run([sys.executable, str(helper), str(config_path), "interrupt"], check=False)
    assert first.returncode == case["process"]["exit_code"]
    second = subprocess.run([sys.executable, str(helper), str(config_path), "resume"],
                            check=True, capture_output=True, text=True)
    report = json.loads(second.stdout)
    assert report["outcomes"]["ready"] == case["expected"]["ready"]
    saved = json.loads((root / case["process"]["state_file"]).read_text())
    assert len(saved["points"]) == case["expected"]["point_count"]
    assert saved["downloads"] == case["process"]["first_downloads"]


def test_full_verification_required_for_readiness():
    case, deps = setup_case()
    variant = case["variants"]["verification_never_passes"]
    deps.verify = lambda accession, points: variant["verify_result"]
    report = deps.runner().run(case["manifest"])
    assert report["outcomes"]["ready"] == variant["expected_ready"]
    assert report["outcomes"]["failed"] == variant["expected_failed"]
    assert report["complete"] == variant["expected_complete"]
    marker = json.loads((Path(case["config"]["root"]) / case["config"]["readiness_filename"]).read_text())
    assert not marker["ready_accessions"]
    assert not deps.points


def test_explicit_resume_rechecks_and_repairs_live_index():
    case, deps = setup_case()
    runner = deps.runner()
    runner.run(case["manifest"])
    deps.points.clear()
    report = runner.run(case["manifest"])
    assert report["outcomes"]["ready"] == case["expected"]["ready"]
    assert len(deps.points) == case["expected"]["point_count"]
    assert deps.downloads == case["expected"]["download_calls"]


def test_manifest_drift_and_duplicate_accessions_rejected():
    case, deps = setup_case()
    runner = deps.runner()
    runner.run(case["manifest"])
    variant = case["variants"]["manifest_drift"]
    case["manifest"][0]["filed_date"] = variant["filed_date"]
    with pytest.raises(ValueError, match=variant["expected_error"]):
        runner.run(case["manifest"])
    variant = case["variants"]["duplicate_accession"]
    with pytest.raises(ValueError, match=variant["expected_error"]):
        runner.run(case["manifest"] + case["manifest"])


def test_failed_accession_does_not_stop_later_manifest_rows():
    case, deps = setup_case("mixed_accessions")
    variant = case["variants"]["mixed_accessions"]
    case["manifest"] = variant["manifest"]
    deps.case["manifest"] = variant["manifest"]
    deps.scenario = variant["scenario"]
    report = deps.runner().run(case["manifest"])
    marker = json.loads((Path(case["config"]["root"]) / case["config"]["readiness_filename"]).read_text())
    failed, ready = variant["expected"]["failed_accession"], variant["expected"]["ready_accession"]
    assert report["complete"] == variant["expected"]["complete"]
    assert report["outcomes"]["failed"] == 1
    assert report["outcomes"]["ready"] == 1
    assert marker["failed_accessions"] == [failed]
    assert list(marker["ready_accessions"]) == [ready]
    assert marker["point_count"] == variant["expected"]["point_count"]


def test_wrong_storage_drive_rejected():
    case, deps = setup_case()
    variant = case["variants"]["wrong_drive"]
    case["config"]["root"] = variant["root"]
    with pytest.raises(ValueError, match=variant["expected_error"]):
        deps.runner()


def test_qdrant_adapter_verifies_actual_payload_vectors_and_exact_count():
    from qdrant_client import QdrantClient, models

    from sec_rag.bulk.runner_cli import QdrantStore

    case, deps = setup_case()
    client = QdrantClient(location=case["qdrant"]["location"])
    config = {**case["config"], **case["qdrant"]}
    store = QdrantStore(config, client=client)
    runner = BulkRunner(config, sec=deps, parser=deps.parse, embedder=deps, store=store)
    report = runner.run(case["manifest"])
    assert report["outcomes"]["ready"] == case["expected"]["ready"]
    path = next(Path(config["root"]).rglob("vectors.json"))
    points = json.loads(path.read_text())
    accession = case["manifest"][0]["accession"]
    payload = points[0]["payload"]
    for field in case["query_payload_contract"]["required_fields"]:
        assert field in payload
    for field in case["query_payload_contract"]["absent_fields"]:
        assert field not in payload
    assert payload["form_type"] == case["manifest"][0]["form"]
    assert payload["cik"] == case["manifest"][0]["cik"]
    variant = case["variants"]["wrong_payload"]
    client.set_payload(config["collection"], payload={"text":variant["text"]}, points=[points[0]["id"]])
    assert store.verify(accession, points) == variant["expected_verification"]
    store.upsert(points)
    variant = case["variants"]["wrong_vector"]
    client.update_vectors(config["collection"], points=[models.PointVectors(
        id=points[0]["id"], vector={"dense":variant["vector"]}
    )])
    assert store.verify(accession, points) == variant["expected_verification"]
    store.upsert(points)
    assert store.verify(accession, points)
    assert store.delete_accession(accession)
    assert not store.verify(accession, points)
    assert client.count(config["collection"], count_filter=store._filter(accession), exact=True).count == 0
    client.close()


@pytest.mark.parametrize("case", ADAPTER_FIXTURE["http_status_cases"])
def test_sec_source_classifies_provider_http_failures(case):
    from sec_rag.bulk.runner_cli import SecSource

    class Client:
        def get(self, url):
            request = httpx.Request("GET", url)
            response = httpx.Response(case["status"], request=request)
            raise httpx.HTTPStatusError("fixture response", request=request, response=response)

    source = SecSource(Client(), FIXTURE["config"]["filing_index_url_template"])
    expected_error = {"unavailable": UnavailablePrimary, "retryable": RetryableError,
                      "permanent": httpx.HTTPStatusError}[case["expected"]]
    with pytest.raises(expected_error):
        source.get(ADAPTER_FIXTURE["request_url"])


def test_sec_source_resolves_the_filing_primary_with_frozen_population_parser():
    from sec_rag.bulk.runner_cli import SecSource

    filing = json.loads(
        (Path(__file__).parent / "fixtures/bulk/primary_resolution.v1.json").read_text()
    )
    calls = []

    class Client:
        def get(self, url):
            calls.append(url)
            return SimpleNamespace(content=filing["html"].encode())

    route = json.loads((Path(__file__).parent / "fixtures/bulk/filing_index_url_accession_directory.v1.json").read_text())
    resolved = SecSource(Client(), route["template"]).resolve_primary(filing["filing"])
    assert resolved == filing["expected"]["primary_document_url"]
    assert calls == [filing["expected_index_url"]]


def test_sec_source_fetches_configured_accession_directory_alias_for_unresolved_primary():
    from sec_rag.bulk.runner_cli import SecSource

    route = json.loads((Path(__file__).parent / "fixtures/bulk/runner_source_routes.v1.json").read_text())
    case = route["third_party_filer"]
    calls = []

    class Client:
        def get(self, url):
            calls.append(url)
            assert url == case["expected_index_url"]
            return SimpleNamespace(content=case["index_html"].encode())

    resolved = SecSource(Client(), route["filing_index_url_template"]).resolve_primary(case["filing"])
    assert calls == [case["expected_index_url"]]
    assert resolved == case["expected_primary_document_url"]


def test_runner_config_rejects_malformed_index_route_before_provider_calls():
    from sec_rag.bulk.runner import validate_config

    case, deps = setup_case()
    variant = case["variants"]["malformed_index_route"]
    case["config"]["filing_index_url_template"] = variant["template"]
    with pytest.raises(ValueError, match=variant["expected_error"]):
        validate_config(case["config"])
    assert deps.downloads == 0


def test_cli_assembly_passes_configured_index_route_to_production_source(tmp_path, monkeypatch, capsys):
    import sec_rag.bulk.runner_cli as cli

    profile = {**FIXTURE["config"], **FIXTURE["cli_assembly"]["profile"]}
    profile["root"] = str(TEST_RUN_ROOT / "runner-cli-route")
    config_path = tmp_path / "runner.json"
    config_path.write_text(json.dumps(profile), encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(json.dumps(FIXTURE["manifest"][0]), encoding="utf-8")
    captured = {}

    class HttpClient:
        def __init__(self, access):
            self.access = access

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Runner:
        def __init__(self, config, **adapters):
            captured["sec"] = adapters["sec"]

        def run(self, manifest):
            captured["manifest"] = manifest
            return {"complete": True, "route": captured["sec"].filing_index_url_template}

    monkeypatch.setattr(cli, "assemble", lambda config, base: (config, None, None))
    monkeypatch.setattr(cli, "QdrantStore", lambda config: object())
    monkeypatch.setattr(cli, "BulkRunner", Runner)
    monkeypatch.setattr(cli, "atomic_write", lambda *args: None)
    from sec_rag.bulk import sec_http

    monkeypatch.setattr(sec_http, "SecHttpClient", HttpClient)
    monkeypatch.setattr(sec_http, "load_access_config", lambda path: {})

    result = cli.main(["run", "--config", str(config_path), "--manifest", str(manifest_path)])
    assert result == 0
    assert captured["sec"].filing_index_url_template == FIXTURE["cli_assembly"]["expected_template"]
    assert captured["manifest"] == [FIXTURE["manifest"][0]]
    assert json.loads(capsys.readouterr().out)["route"] == FIXTURE["cli_assembly"]["expected_template"]
