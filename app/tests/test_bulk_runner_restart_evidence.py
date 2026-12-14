"""Restart evidence driver over the real runner CLI; scenarios come from a named fixture."""

import copy
import json
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest

from sec_rag.bulk.runner_restart_evidence import (
    QdrantEvidenceReader,
    RestartEvidenceDriver,
    kill_process_tree,
    load_driver_config,
    point_id,
    process_alive,
)
from tests.restart_evidence_isolation import isolate_run_state, validate_shipped_profile
from tests.test_bulk_runner import FIXTURE

SPEC = json.loads((Path(__file__).parent / "fixtures/restart_evidence.v1.json").read_text())
APP = Path(__file__).resolve().parents[1]
HELPER = Path(__file__).parent / "bulk_runner_cli_process.py"


class StateFileReader:
    """Fake Qdrant client adapter: reads the points the fake store persisted."""

    def __init__(self, state_path, mutation=None):
        self.state_path = state_path
        self.mutation = mutation

    def _points(self):
        return list(json.loads(self.state_path.read_text())["points"].values())

    def collection_count(self, collection):
        return len(self._points())

    def accession_points(self, collection, accession):
        found = [{"id": point["id"], "chunk_id": point["payload"]["chunk_id"],
                  "accession": point["payload"]["accession"],
                  "index_fingerprint": point["payload"]["index_fingerprint"]}
                 for point in self._points() if point["payload"]["accession"] == accession]
        if self.mutation == "duplicate_first_id" and found:
            found = found + [found[0]]
        if self.mutation == "drop_first_point" and found:
            found = found[1:]
        return found


def workspace(tmp_path, *, sequence=None, profile_patch=None, mutation=None):
    root = Path(FIXTURE["config"]["root"]) / str(uuid4())
    case = copy.deepcopy(FIXTURE)
    case["manifest"] = case["variants"][SPEC["manifest_variant"]]["manifest"]
    profile = {**FIXTURE["config"], **SPEC["runner_profile_additions"], "root": str(root),
               **(profile_patch or {})}
    state_file = root / "fake-store.json"
    files = {
        "runner": (tmp_path / "runner.json", profile),
        "faults": (tmp_path / "faults.json", SPEC["fault_profile"]),
        "case": (tmp_path / "case.json", {"case": case, "state_file": str(state_file)}),
    }
    for path, content in files.values():
        path.write_text(json.dumps(content), encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in case["manifest"]), encoding="utf-8")
    driver = copy.deepcopy(SPEC["driver"])
    driver.update({
        "python_executable": sys.executable, "app_directory": str(APP),
        "runner_config": str(files["runner"][0]), "manifest": str(manifest),
        "fault_profile": str(files["faults"][0]), "evidence_output": str(root / "evidence.json"),
        "variables": {"helper": str(HELPER), "case_file": str(files["case"][0])},
    })
    if sequence is not None:
        driver["sequence"] = sequence
    driver_path = tmp_path / "driver.json"
    driver_path.write_text(json.dumps(driver), encoding="utf-8")
    reader = StateFileReader(state_file, mutation)
    return RestartEvidenceDriver(load_driver_config(driver_path), reader=reader), root, state_file


def failed_checks(evidence):
    return [item["name"] for item in evidence["checks"] if not item["passed"]]


def test_every_boundary_is_stopped_resumed_and_independently_verified(tmp_path):
    driver, root, state_file = workspace(tmp_path)
    evidence = driver.run()
    expected = SPEC["expected"]
    assert evidence["passed"], failed_checks(evidence)
    assert len(evidence["launches"]) == expected["launches"]
    stops = evidence["launches"][:len(expected["step_markers"])]
    assert [launch["marker"]["fault"] for launch in stops] == expected["step_markers"]
    assert {launch["marker"]["fault"] for launch in stops if launch["killed_by"] == "driver"} == set(
        expected["externally_killed"])
    state = json.loads(state_file.read_text())
    assert len(state["points"]) == expected["total_points"]
    assert state["downloads"] == expected["downloads"]
    for stored in state["points"].values():
        payload = stored["payload"]
        assert stored["id"] == point_id(FIXTURE["config"]["index_fingerprint"],
                                        payload["accession"], payload["chunk_id"])
    table = json.loads((root / SPEC["driver"]["table_output"]).read_text())
    interrupted = {}
    for row in table["rows"]:
        if row["result"] == "interrupted":
            entry = interrupted.setdefault(row["accession"], {})
            entry[row["stage"]] = entry.get(row["stage"], 0) + 1
    assert interrupted == expected["interrupted_attempts"]
    assert sum(item["exit_state"] is None for item in table["sessions"]) == expected["crashed_sessions"]
    assert json.loads((root / "evidence.json").read_text())["passed"] is True
    sidecar = json.loads((root / FIXTURE["config"]["readiness_filename"]).read_text())
    assert sidecar["point_count"] == expected["total_points"]
    assert not sidecar["unresolved_accessions"]


@pytest.mark.parametrize("negative", SPEC["negatives"], ids=lambda item: item["name"])
def test_independent_verifier_fails_when_live_points_disagree_with_readiness(tmp_path, negative):
    driver, _, _ = workspace(tmp_path, sequence=SPEC["negative_sequence"],
                             mutation=negative["mutation"])
    evidence = driver.run()
    assert evidence["passed"] is False
    assert any(name.startswith(negative["failing_check_prefix"]) for name in failed_checks(evidence))


def test_a_fault_that_never_fires_aborts_the_sequence_and_fails_the_evidence(tmp_path):
    driver, _, _ = workspace(tmp_path, sequence=SPEC["unfired_sequence"])
    evidence = driver.run()
    expected = SPEC["unfired_expected"]
    assert evidence["passed"] is False
    assert evidence["aborted_at_fault"] == expected["aborted_at_fault"]
    assert expected["failing_check"] in failed_checks(evidence)
    assert len(evidence["launches"]) == 1


def test_driver_refuses_an_existing_run_root(tmp_path):
    driver, root, _ = workspace(tmp_path)
    root.mkdir(parents=True)
    (root / "checkpoints.sqlite3").write_bytes(b"")
    with pytest.raises(ValueError, match=SPEC["existing_root"]["expected_error"]):
        driver.run()


def test_driver_refuses_a_stale_fault_marker(tmp_path):
    case = SPEC["stale_marker"]
    driver, root, _ = workspace(tmp_path)
    marker = root / SPEC["fault_profile"]["marker_directory"] / f"{case['fault']}.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=case["expected_error"]):
        driver.run()
    assert not driver.launches


def test_driver_refuses_a_plan_that_exhausts_the_attempt_budget(tmp_path):
    case = SPEC["attempt_budget"]
    driver, _, _ = workspace(tmp_path, sequence=case["sequence"], profile_patch=case["profile_patch"])
    with pytest.raises(ValueError, match=case["expected_error"]):
        driver.run()
    assert not driver.launches


def test_qdrant_reader_pages_through_one_accession_and_reports_missing_collections():
    from qdrant_client import QdrantClient, models

    case = SPEC["reader_case"]
    client = QdrantClient(location=":memory:")
    client.create_collection(case["collection"], vectors_config=models.VectorParams(
        size=case["vector_size"], distance=models.Distance.COSINE))
    client.upsert(case["collection"], points=[models.PointStruct(
        id=item["id"], vector=[1.0] * case["vector_size"],
        payload={"accession": item["accession"], "chunk_id": item["chunk_id"],
                 "index_fingerprint": case["index_fingerprint"], "text": "ignored"})
        for item in case["points"]], wait=True)
    reader = QdrantEvidenceReader(page_size=case["page_size"], client=client)
    for accession, ids in case["expected_ids"].items():
        found = reader.accession_points(case["collection"], accession)
        assert sorted(item["id"] for item in found) == sorted(ids)
        assert all(item["index_fingerprint"] == case["index_fingerprint"] for item in found)
    assert reader.collection_count(case["collection"]) == case["expected_total"]
    assert reader.collection_count(case["missing_collection"]) is None
    assert reader.accession_points(case["missing_collection"], "any") == []
    client.close()


def test_shipped_restart_evidence_configs_are_mutually_consistent(tmp_path):
    from sec_rag.bulk.runner import BOUNDARIES, validate_config

    config_directory = APP / "config/bulk"
    driver_config = load_driver_config(config_directory / SPEC["pilot_driver_config"])
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        "\n".join(json.dumps({**FIXTURE["manifest"][0], "accession": item})
                  for item in SPEC["pilot_accessions"]),
        encoding="utf-8",
    )
    driver_config["manifest"] = str(manifest)
    shipped_profile = json.loads(
        (config_directory / driver_config["runner_config"]).read_text(encoding="utf-8"))
    shipped_root = shipped_profile["root"]
    expected = SPEC["pilot_profile_expected"]
    assert shipped_profile["required_drive"] == expected["required_drive"]
    validate_shipped_profile(
        {
            **shipped_profile,
            "dimensions": 1,
            "collection": "c",
            "index_fingerprint": "f",
            "embed_batch_size": 1,
        }
    )
    isolate_run_state(driver_config, tmp_path)
    driver = RestartEvidenceDriver(driver_config, reader=object())
    driver.preflight()
    assert driver.root.is_relative_to(tmp_path)
    assert set(driver_config["boundary_interrupts_stage"]) == set(BOUNDARIES)
    assert {step["fault"] for step in driver_config["sequence"]} <= set(driver.faults)
    profile = driver.profile
    resolved = {**profile, "dimensions": 1, "collection": "c", "index_fingerprint": "f",
                "embed_batch_size": 1}
    validate_config(resolved)
    assert profile["required_drive"] == Path(tmp_path).drive
    assert profile["telemetry"]["schema_version"] == 1
    assert profile["embed_batch_size"] == expected["embed_batch_size"]
    assert shipped_root != json.loads((config_directory / "runner.v2.json").read_text())["root"]
    assert driver_config["qdrant"]["collection_dedicated"] is False


def test_kill_process_tree_ends_the_launcher_and_the_interpreter_it_spawned():
    case = SPEC["process_tree"]
    probe = Path(__file__).parent / "bulk_process_tree_probe.py"
    parent = subprocess.Popen([sys.executable, str(probe), str(case["idle_seconds"])],
                              stdout=subprocess.PIPE, text=True,
                              start_new_session=sys.platform != "win32")
    child_pid = int(parent.stdout.readline())
    assert process_alive(parent.pid) and process_alive(child_pid)
    kill_process_tree(parent)
    parent.wait(timeout=case["gone_within_seconds"])
    deadline = time.monotonic() + case["gone_within_seconds"]
    while process_alive(child_pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not process_alive(child_pid)
    assert not process_alive(parent.pid)
    parent.stdout.close()
