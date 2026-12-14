"""Behavioral checks for the replicate-aware capacity report builder (v2).

Inputs are named JSON/JSONL fixture worlds under fixtures/capacity_report_v2 (two replicates of one
model derived from the v1 known4 world, a stale-storage replicate, a missing replicate and error
worlds). The expected values in scenarios.v1.json were computed by hand from those worlds and are
compared with the report the public CLI writes; nothing is computed by the code under test. No GPU,
SEC, network, Qdrant or model is involved.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "capacity_report_v2"
SCENARIOS = json.loads((FIXTURES / "scenarios.v1.json").read_text(encoding="utf-8"))
APPROX = SCENARIOS["approx"]
ERROR_PREFIX = "CAPACITY_REPORT_ERROR="
WARNING_PREFIX = "CAPACITY_REPORT_WARNING="


def _run(config: str, tmp_path: Path, tag: str = "out"):
    out_json, out_md = tmp_path / f"{tag}.json", tmp_path / f"{tag}.md"
    command = [
        sys.executable,
        "-B",
        "-m",
        "sec_rag.bulk.capacity_report_v2",
        "--config",
        str(FIXTURES / config),
        "--output-json",
        str(out_json),
        "--output-md",
        str(out_md),
    ]
    process = subprocess.run(command, cwd=APP, capture_output=True, text=True, check=False)
    return process, out_json, out_md


def _get(document, dotted: str):
    for token in dotted.split("."):
        match = re.fullmatch(r"(.+?)\[(\d+)\]", token)
        key, index = (match.group(1), int(match.group(2))) if match else (token, None)
        document = document[key]
        if index is not None:
            document = document[index]
    return document


def _assert_value(actual, expected, where: str) -> None:
    if isinstance(expected, dict):
        if expected["op"] == "len":
            assert len(actual) == expected["value"], where
        elif expected["op"] == "ids":
            assert [item["id"] for item in actual] == expected["value"], where
        elif expected["op"] == "contains":
            assert expected["value"] in actual, f"{where}: {actual!r}"
        else:  # pragma: no cover - fixture authoring error
            raise AssertionError(f"unknown op in {where}")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert actual == expected and type(actual) is type(expected), f"{where}: {actual!r}"
    elif isinstance(expected, float):
        assert actual is not None and math.isclose(
            actual, expected, rel_tol=APPROX["relative"], abs_tol=APPROX["absolute"]
        ), f"{where}: {actual!r} != {expected!r}"
    else:
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"


def _warning_flag_ids(stderr: str) -> list[str]:
    return [
        json.loads(line[len(WARNING_PREFIX) :])["id"]
        for line in stderr.splitlines()
        if line.startswith(WARNING_PREFIX)
    ]


@pytest.mark.parametrize("case", SCENARIOS["scenarios"], ids=lambda c: c["name"])
def test_report_matches_hand_computed_expectations(case, tmp_path: Path) -> None:
    process, out_json, out_md = _run(case["config"], tmp_path)
    assert process.returncode == 0, process.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    for dotted, expected in case["expect"].items():
        _assert_value(_get(report, dotted), expected, dotted)
    if "expect_stderr_flags" in case:
        assert _warning_flag_ids(process.stderr) == case["expect_stderr_flags"]
    if "expect_markdown_lines" in case:
        lines = out_md.read_text(encoding="utf-8").splitlines()
        for line in case["expect_markdown_lines"]:
            assert line in lines, line
    if case.get("deterministic"):
        again, second_json, second_md = _run(case["config"], tmp_path, tag="again")
        assert again.returncode == 0
        assert second_json.read_bytes() == out_json.read_bytes()
        assert second_md.read_bytes() == out_md.read_bytes()


@pytest.mark.parametrize("case", SCENARIOS["error_scenarios"], ids=lambda c: c["name"])
def test_invalid_inputs_fail_with_a_structured_error(case, tmp_path: Path) -> None:
    process, out_json, out_md = _run(case["config"], tmp_path)
    assert process.returncode == 4
    marker = [line for line in process.stderr.splitlines() if line.startswith(ERROR_PREFIX)]
    assert json.loads(marker[-1][len(ERROR_PREFIX) :])["code"] == case["expected_code"]
    assert not out_json.exists() and not out_md.exists()  # outputs are written only on success


def test_inputs_are_hashed_once_and_confounder_notes_are_listed_with_their_hash(
    tmp_path: Path,
) -> None:
    process, out_json, _ = _run("config_two_replicates.json", tmp_path)
    assert process.returncode == 0, process.stderr
    report = json.loads(out_json.read_text(encoding="utf-8"))
    keys = [(item["role"], item["model"], item["path"]) for item in report["inputs"]]
    assert len(keys) == len(set(keys)), "an input read by both replicates is listed once"
    assert [k for k in keys if k[0] == "embedding_config"] == [
        ("embedding_config", "m1", "../capacity_report/known4/design/embeddings_m1.json")
    ]
    by_key = {(item["role"], item["path"]): item for item in report["inputs"]}
    table = FIXTURES / "worlds/r2/stage_table.json"
    entry = by_key[("stage_table", "worlds/r2/stage_table.json")]
    assert entry["sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    notes = FIXTURES / "notes/ATTEMPT_NOTES.md"
    assert report["confounder_notes"][0]["sha256"] == hashlib.sha256(notes.read_bytes()).hexdigest()
    assert not any("failed_attempt" in item["path"] for item in report["inputs"])


def test_a_replicate_report_never_claims_per_process_vram_when_the_driver_hides_it(
    tmp_path: Path,
) -> None:
    process, out_json, _ = _run("config_two_replicates.json", tmp_path)
    report = json.loads(out_json.read_text(encoding="utf-8"))
    hidden = report["models"]["m1"]["replicates"]["replicate_1_confounded"]["gpu_processes"]
    assert hidden["per_process_vram_observable"] is False
    assert all(item["peak_used_memory_mib"] is None for item in hidden["processes"])
