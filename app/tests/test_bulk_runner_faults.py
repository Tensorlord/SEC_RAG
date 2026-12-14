"""Config-driven stop points; scenario and expected results come from a named fixture."""

import copy
import json
from pathlib import Path

import pytest

from sec_rag.bulk.runner_faults import build_fault_boundary, load_fault_profile

SPEC = json.loads((Path(__file__).parent / "fixtures/runner_faults.v1.json").read_text())


class Exited(BaseException):
    def __init__(self, code):
        self.code = code


def raise_exit(code):
    raise Exited(code)


def profile_file(tmp_path, profile=None):
    path = tmp_path / "faults.json"
    path.write_text(json.dumps(profile or SPEC["profile"]), encoding="utf-8")
    return path


def build(tmp_path, fault, **hooks):
    profile = load_fault_profile(profile_file(tmp_path))
    return build_fault_boundary(
        profile, fault, SPEC["accessions"], tmp_path,
        exit_process=hooks.get("exit_process", raise_exit),
        sleep=hooks.get("sleep", lambda seconds: None),
        monotonic=hooks.get("monotonic", lambda: 0.0),
        wall=hooks.get("wall", lambda: SPEC["exit_case"]["expected_marker"]["wall_time"]),
        pid=hooks.get("pid", lambda: SPEC["exit_case"]["expected_marker"]["pid"]),
    )


def test_exit_fault_fires_on_the_configured_nth_boundary_of_the_targeted_accession(tmp_path):
    case = SPEC["exit_case"]
    hook = build(tmp_path, case["fault"])
    for call in case["calls"]:
        accession = SPEC["accessions"][call["accession_ordinal"]]
        if call["expect_exit"]:
            with pytest.raises(Exited) as stopped:
                hook(call["boundary"], accession)
            assert stopped.value.code == case["expected_exit_code"]
        else:
            hook(call["boundary"], accession)
    marker = json.loads((tmp_path / SPEC["profile"]["marker_directory"] / f"{case['fault']}.json").read_text())
    expected = dict(case["expected_marker"])
    expected["accession"] = SPEC["accessions"][expected.pop("accession_ordinal")]
    assert marker == expected


def test_a_fired_fault_is_one_shot_across_process_launches(tmp_path):
    case = SPEC["exit_case"]
    first = build(tmp_path, case["fault"])
    with pytest.raises(Exited):
        for _ in range(case["expected_marker"]["occurrence"]):
            first("embed_batch", SPEC["accessions"][0])
    again = build(tmp_path, case["fault"])
    for _ in range(SPEC["one_shot_case"]["calls_after_marker_exists"]):
        again("embed_batch", SPEC["accessions"][0])


def test_hold_fault_waits_for_an_external_kill_then_exits_after_the_timeout(tmp_path):
    case = SPEC["hold_case"]
    now = {"value": case["clock_start"]}
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now["value"] += seconds

    hook = build(tmp_path, case["fault"], sleep=sleep, monotonic=lambda: now["value"],
                 wall=lambda: case["wall_time"], pid=lambda: case["pid"])
    marker_path = tmp_path / SPEC["profile"]["marker_directory"] / f"{case['fault']}.json"
    with pytest.raises(Exited) as stopped:
        hook("upsert_batch", SPEC["accessions"][1])
    assert stopped.value.code == case["expected_exit_code"]
    assert len(sleeps) == case["expected_sleeps"]
    assert set(sleeps) == {SPEC["profile"]["hold_poll_seconds"]}
    marker = json.loads(marker_path.read_text())
    assert (marker["pid"], marker["wall_time"], marker["action"]) == (case["pid"], case["wall_time"], "hold")


@pytest.mark.parametrize("variant", SPEC["invalid_profiles"], ids=lambda v: v["name"])
def test_invalid_profiles_are_rejected_before_any_run(tmp_path, variant):
    profile = copy.deepcopy(SPEC["profile"])
    profile.update(variant["patch"])
    with pytest.raises(ValueError, match=variant["expected_error"]):
        load_fault_profile(profile_file(tmp_path, profile))


def test_unknown_fault_and_out_of_range_ordinal_are_rejected(tmp_path):
    with pytest.raises(ValueError, match=SPEC["unknown_fault"]["expected_error"]):
        build(tmp_path, SPEC["unknown_fault"]["name"])
    case = SPEC["ordinal_out_of_range"]
    profile = load_fault_profile(profile_file(tmp_path))
    with pytest.raises(ValueError, match=case["expected_error"]):
        build_fault_boundary(profile, case["fault"], case["accessions"], tmp_path)
