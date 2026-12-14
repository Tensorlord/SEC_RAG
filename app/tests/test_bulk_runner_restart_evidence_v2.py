"""Shipped v2 restart-evidence configs: endpoint, launch, SEC identity, manifest order."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from sec_rag.bulk.runner_restart_evidence import RestartEvidenceDriver, load_driver_config
from tests.eol_tolerant_hash import matches_pin
from tests.restart_evidence_isolation import isolate_run_state, validate_shipped_profile
from tests.test_bulk_runner import FIXTURE

SPEC = json.loads((Path(__file__).parent / "fixtures/restart_evidence_pilot_v2.v1.json").read_text())
SHIPPED = SPEC["shipped"]
APP = Path(__file__).resolve().parents[1]
CONFIGS = APP / "config/bulk"


def manifest_rows(accessions, drop_field=None):
    rows = []
    for accession in accessions:
        row = copy.deepcopy(FIXTURE["manifest"][0])
        row["accession"] = accession
        rows.append(row)
    if drop_field is not None:
        del rows[0][drop_field]
    return rows


def write_manifest(path, drop_field=None):
    path.write_text(
        "\n".join(json.dumps(row) for row in manifest_rows(SHIPPED["pilot_accessions"], drop_field)),
        encoding="utf-8",
    )
    return path


def shipped_driver_config(tmp_path, *, drop_field=None, patch=None, runner_patch=None):
    """The shipped v2 driver config with every filesystem path rebound under tmp_path.

    Run root, runner profile, manifest and evidence output never name the shipped
    directories, so the result does not depend on whether a real run has happened.
    """
    config = load_driver_config(CONFIGS / SHIPPED["driver_config"])
    config["manifest"] = write_manifest(tmp_path / "manifest.jsonl", drop_field).as_posix()
    config["python_executable"] = sys.executable
    isolate_run_state(config, tmp_path, runner_patch=runner_patch)
    config.update(patch or {})
    return config


def test_shipped_v2_configs_target_the_dedicated_instance_and_a_named_fresh_root():
    config = load_driver_config(CONFIGS / SHIPPED["driver_config"])
    profile = json.loads((CONFIGS / SHIPPED["runner_config"]).read_text(encoding="utf-8"))
    assert config["runner_config"] == SHIPPED["runner_config"]
    assert profile["qdrant_url"] == SHIPPED["qdrant_url"] == config["qdrant"]["url"]
    assert config["qdrant"]["collection_dedicated"] is SHIPPED["collection_dedicated"]
    assert profile["root"] == SHIPPED["run_root"]
    assert config["manifest"] == SHIPPED["manifest"]
    assert config["evidence_output"] == SHIPPED["evidence_output"]
    assert config["fault_profile"] == SHIPPED["fault_profile"]
    assert config["allow_existing_root"] is False
    assert Path(config["evidence_output"]).parent == Path(profile["root"])
    assert "PYTHONPATH" not in config["environment"]
    v1 = load_driver_config(CONFIGS / "restart_evidence.pilot.v1.json")
    assert config["sequence"] == v1["sequence"]
    assert config["boundary_interrupts_stage"] == v1["boundary_interrupts_stage"]
    validate_shipped_profile({**profile, "dimensions": 1, "collection": "c", "index_fingerprint": "f",
                     "embed_batch_size": 1})


def test_shipped_v2_preflight_accepts_a_fresh_run_root_isolated_under_tmp_path(tmp_path, monkeypatch):
    monkeypatch.setenv(SHIPPED["sec_identity_variable"], SPEC["identity"]["value"])
    shipped = json.loads((CONFIGS / SHIPPED["runner_config"]).read_text(encoding="utf-8"))
    driver = RestartEvidenceDriver(shipped_driver_config(tmp_path), reader=object())
    driver.preflight()
    assert driver.root.is_relative_to(tmp_path)
    assert driver.output.is_relative_to(driver.root)
    assert str(driver.root) != str(Path(SHIPPED["run_root"]))
    assert shipped[SHIPPED["drive_bound_profile_field"]] == SHIPPED["required_drive"]
    assert driver.profile[SHIPPED["drive_bound_profile_field"]] == Path(tmp_path).drive
    changed = {key for key in shipped if driver.profile[key] != shipped[key]}
    isolated = set(SHIPPED["isolated_profile_fields"])
    assert changed - {SHIPPED["drive_bound_profile_field"]} == isolated


def test_isolation_ignores_a_checkpoint_database_in_the_shipped_run_root(tmp_path):
    stale = SPEC["stale_root"]
    shipped_dir = tmp_path / "synthetic-shipped"
    shipped_dir.mkdir()
    stale_root = shipped_dir / stale["directory_name"]
    stale_root.mkdir()
    checkpoint = stale_root / stale["checkpoint_file"]
    checkpoint.write_text(stale["checkpoint_content"], encoding="utf-8")
    profile = json.loads((CONFIGS / SHIPPED["runner_config"]).read_text(encoding="utf-8"))
    profile["root"] = stale_root.as_posix()
    profile["sec_access_config"] = (CONFIGS / profile["sec_access_config"]).as_posix()
    (shipped_dir / "runner.json").write_text(json.dumps(profile), encoding="utf-8")
    driver_config = json.loads((CONFIGS / SHIPPED["driver_config"]).read_text(encoding="utf-8"))
    driver_config.update({
        "runner_config": "runner.json", "check_sec_identity": False,
        "fault_profile": (CONFIGS / SHIPPED["fault_profile"]).as_posix(),
        "manifest": write_manifest(tmp_path / "manifest.jsonl").as_posix(),
        "evidence_output": (stale_root / "restart_evidence.json").as_posix(),
    })
    (shipped_dir / "driver.json").write_text(json.dumps(driver_config), encoding="utf-8")

    unisolated = load_driver_config(shipped_dir / "driver.json")
    with pytest.raises(ValueError, match=stale["error"]):
        RestartEvidenceDriver(unisolated, reader=object()).preflight()

    isolated_dir = tmp_path / "isolated"
    isolated_dir.mkdir()
    isolated = isolate_run_state(load_driver_config(shipped_dir / "driver.json"), isolated_dir)
    driver = RestartEvidenceDriver(isolated, reader=object())
    driver.preflight()
    assert driver.root.is_relative_to(isolated_dir)
    assert driver.output.is_relative_to(isolated_dir)
    assert sorted(path.name for path in shipped_dir.rglob("*") if path.is_file()) == sorted(
        ["driver.json", "runner.json", checkpoint.name])
    assert checkpoint.read_text(encoding="utf-8") == stale["checkpoint_content"]


def test_evidence_v1_configs_are_not_edited():
    for name, expected in SPEC["evidence_v1_sha256"].items():
        # live-file pin: a git line-ending conversion of the checkout is tolerated
        assert matches_pin(CONFIGS / name, expected), name


def test_shipped_v2_files_are_utf8_without_a_byte_order_mark():
    for name in (SHIPPED["driver_config"], SHIPPED["runner_config"]):
        data = (CONFIGS / name).read_bytes()
        assert not data.startswith(b"\xef\xbb\xbf")
        json.loads(data.decode("utf-8"))


def test_launch_command_starts_the_cli_and_keeps_fallback_packages_behind_the_interpreters(tmp_path):
    case = SPEC["launch"]
    fallback = tmp_path / case["fallback_directory_name"]
    fallback.mkdir()
    (fallback / f"{case['shadow_module']}.py").write_text(case["shadow_source"], encoding="utf-8")
    config = shipped_driver_config(tmp_path, patch={"fallback_site_packages": [fallback.as_posix()]})
    driver = RestartEvidenceDriver(config, reader=object())
    for action in ("run", "resume"):
        command = driver.command_for(action) + [case["help_argument"]]
        assert command[0] == sys.executable
        done = subprocess.run(command, cwd=APP, capture_output=True, text=True, timeout=120,
                              env={**os.environ, **config["environment"]}, check=False)
        assert done.returncode == 0, done.stderr
        assert case["expected_output_fragment"] in done.stdout
    report = driver.command_for("report") + [case["help_argument"]]
    done = subprocess.run(report, cwd=APP, capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert case["expected_output_fragment"] in done.stdout


def test_driver_appends_its_fallback_packages_after_the_interpreters_own(tmp_path, monkeypatch):
    original = list(sys.path)
    monkeypatch.setattr(sys, "path", list(original))
    fallback = (tmp_path / SPEC["launch"]["fallback_directory_name"]).as_posix()
    config = shipped_driver_config(tmp_path, patch={"fallback_site_packages": [fallback]})
    RestartEvidenceDriver(config, reader=object())
    RestartEvidenceDriver(config, reader=object())
    assert sys.path == original + [fallback]


@pytest.mark.parametrize("case", SPEC["identity"]["cases"], ids=lambda item: item["name"])
def test_preflight_requires_a_resolvable_sec_identity_without_exposing_it(
        tmp_path, monkeypatch, case):
    identity = SPEC["identity"]
    variable = identity["variable"]
    env_file = tmp_path / "identity.env"
    env_file.write_text(f"{variable}={identity['value']}\n" if case["in_env_file"] else "",
                        encoding="utf-8")
    access = tmp_path / "access.json"
    access.write_text(json.dumps({"identity_environment_variable": variable,
                                  "identity_env_file": env_file.as_posix()}), encoding="utf-8")
    monkeypatch.delenv(variable, raising=False)
    if case["in_environment"]:
        monkeypatch.setenv(variable, identity["value"])
    config = shipped_driver_config(tmp_path, runner_patch={"sec_access_config": access.as_posix()})
    driver = RestartEvidenceDriver(config, reader=object())
    if case["accepted"]:
        driver.preflight()
        return
    with pytest.raises(ValueError, match=identity["error"]) as raised:
        driver.preflight()
    assert identity["value"] not in str(raised.value)
    assert not driver.launches


def test_preflight_skips_the_identity_check_when_the_config_does_not_request_it(tmp_path):
    config = shipped_driver_config(tmp_path, patch={"check_sec_identity": False})
    RestartEvidenceDriver(config, reader=object()).preflight()


def test_shipped_v2_identity_check_reads_the_same_secret_source_as_the_runner(tmp_path):
    config = load_driver_config(CONFIGS / SHIPPED["driver_config"])
    profile = json.loads((CONFIGS / SHIPPED["runner_config"]).read_text(encoding="utf-8"))
    access = json.loads((CONFIGS / profile["sec_access_config"]).read_text(encoding="utf-8"))
    assert config["check_sec_identity"] is True
    assert access["identity_environment_variable"] == SHIPPED["sec_identity_variable"]


def test_driver_rejects_an_unusable_manifest_before_launching_anything(tmp_path):
    case = SPEC["bad_manifest"]
    config = shipped_driver_config(tmp_path, drop_field=case["drop_field"])
    with pytest.raises(ValueError, match=case["error"]):
        RestartEvidenceDriver(config, reader=object())
