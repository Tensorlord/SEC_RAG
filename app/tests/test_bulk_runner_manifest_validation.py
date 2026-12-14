"""A rejected manifest must be refused before any store, model or SEC side effect."""

import copy
import json
from pathlib import Path
from uuid import uuid4

import pytest

from tests.test_bulk_runner import FIXTURE

SPEC = json.loads(
    (Path(__file__).parent / "fixtures/bulk_runner_manifest_validation.v1.json").read_text()
)


def rows_for(names, drop_field=None):
    rows = [copy.deepcopy(SPEC["rows"][name]) for name in names]
    if drop_field is not None:
        del rows[0][drop_field]
    return rows


@pytest.mark.parametrize("case", SPEC["rejected"], ids=lambda item: item["name"])
def test_cli_rejects_a_bad_manifest_before_any_side_effect(tmp_path, monkeypatch, case):
    import sec_rag.bulk.runner_cli as cli
    from sec_rag.bulk import sec_http

    root = Path(FIXTURE["config"]["root"]) / str(uuid4())
    profile = {**FIXTURE["config"], **SPEC["cli_profile_additions"], "root": str(root),
               "max_accessions": case["max_accessions"]}
    config_path = tmp_path / "runner.json"
    config_path.write_text(json.dumps(profile), encoding="utf-8")
    manifest_path = tmp_path / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(row) for row in rows_for(case["rows"], case["drop_field_from_first"])),
        encoding="utf-8",
    )
    side_effects = []

    class Client:
        def __init__(self, access):
            side_effects.append("sec_client")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def assemble(config, base):
        side_effects.append("assemble")
        return config, None, None

    def store(config):
        side_effects.append("store")
        return object()

    monkeypatch.setattr(cli, "assemble", assemble)
    monkeypatch.setattr(cli, "QdrantStore", store)
    monkeypatch.setattr(sec_http, "SecHttpClient", Client)
    monkeypatch.setattr(sec_http, "load_access_config", lambda path: {})

    with pytest.raises(ValueError, match=case["expected_error"]):
        cli.main(["run", "--config", str(config_path), "--manifest", str(manifest_path)])
    assert side_effects == []
    assert not root.exists()


@pytest.mark.parametrize("case", SPEC["rejected"], ids=lambda item: item["name"])
def test_public_validation_and_run_reject_the_same_manifests(case):
    from sec_rag.bulk.runner import validate_manifest
    from tests.test_bulk_runner import setup_case

    rows = rows_for(case["rows"], case["drop_field_from_first"])
    config = {**FIXTURE["config"], "max_accessions": case["max_accessions"]}
    with pytest.raises(ValueError, match=case["expected_error"]):
        validate_manifest(rows, config)
    _, deps = setup_case()
    runner = deps.runner()
    runner.config["max_accessions"] = case["max_accessions"]
    with pytest.raises(ValueError, match=case["expected_error"]):
        runner.run(rows)
    assert deps.downloads == 0
    assert not (Path(runner.root) / "checkpoints.sqlite3").exists()


def test_public_validation_accepts_a_valid_manifest_unchanged():
    from sec_rag.bulk.runner import validate_manifest

    accepted = SPEC["accepted"]
    rows = rows_for(accepted["rows"])
    config = {**FIXTURE["config"], "max_accessions": accepted["max_accessions"]}
    result = validate_manifest(iter(rows), config)
    assert result == rows
    assert [row["accession"] for row in result] == accepted["expected_accessions"]
