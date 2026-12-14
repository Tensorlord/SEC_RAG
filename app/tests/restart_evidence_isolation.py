"""Test-side isolation for shipped restart-evidence configs.

The shipped restart-evidence configs name fixed filesystem paths (run root, manifest,
evidence output). A real run leaves a checkpoint database in its root, so a test that
preflights the shipped paths would depend on mutable run state. ``isolate_run_state`` rebinds
those paths to a caller-owned temporary directory in memory (plus one temporary runner
profile copy); the shipped files themselves are only ever read.
"""

import json
from pathlib import Path, PureWindowsPath
from unittest import mock

from sec_rag.bulk import runner

ISOLATED_ROOT_NAME = "isolated-run-root"
ISOLATED_PROFILE_NAME = "isolated-runner.json"


def validate_shipped_profile(profile):
    """Run ``validate_config`` on a shipped runner profile under Windows path rules.

    The shipped runner profiles bind their run root to a drive (``required_drive``), so they
    run only on Windows. Under POSIX path rules a drive root such as ``X:/...`` is a relative
    path and the validator rejects it there. The validator is therefore run with Windows path
    semantics, which on a Windows host are the semantics it has anyway; every rule it applies
    stays the validator's own.
    """
    with mock.patch.object(runner, "Path", PureWindowsPath):
        return runner.validate_config(profile)


def isolate_run_state(config, tmp_path, *, runner_patch=None):
    """Return ``config`` with run root, runner profile and evidence output under ``tmp_path``.

    ``config`` is a loaded driver config (``load_driver_config``). Its runner profile is
    copied with ``root`` rebound and ``required_drive`` rebound to the drive of that new
    root (the runner validator compares the two), so the isolated copy is valid wherever
    ``tmp_path`` lives; the profile's ``sec_access_config`` is made absolute so it still
    resolves to the shipped file from the copy's new location. The shipped profile's own
    ``required_drive`` is not changed here and must be asserted on the shipped file.
    """
    tmp_path = Path(tmp_path)
    shipped_profile = Path(config["_directory"]) / config["runner_config"]
    profile = json.loads(shipped_profile.read_text(encoding="utf-8"))
    root = tmp_path / ISOLATED_ROOT_NAME
    profile["root"] = root.as_posix()
    profile["required_drive"] = PureWindowsPath(root.as_posix()).drive
    profile["sec_access_config"] = (
        shipped_profile.parent / profile["sec_access_config"]
    ).as_posix()
    profile.update(runner_patch or {})
    isolated_profile = tmp_path / ISOLATED_PROFILE_NAME
    isolated_profile.write_text(json.dumps(profile), encoding="utf-8")
    config["runner_config"] = isolated_profile.as_posix()
    config["evidence_output"] = (root / Path(config["evidence_output"]).name).as_posix()
    return config
