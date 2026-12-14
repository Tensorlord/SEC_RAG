"""Restart evidence driver: stop the runner CLI at named boundaries, resume, verify.

Launches the runner CLI as an owned subprocess for each fault in the configured
sequence, stops it at the boundary (``exit`` faults end themselves with
``os._exit``; ``hold`` faults are killed externally by this driver), snapshots
checkpoint and Qdrant state, then resumes. After the last fault it resumes to
completion, emits the raw stage table through the CLI ``report`` command and
independently re-derives the exact expected point set from the readiness sidecar
and the full index fingerprint to compare with live Qdrant contents. Every
configurable value lives in the driver config (JSON); see
``config/bulk/restart_evidence.pilot.v2.json``.

    python -m sec_rag.bulk.runner_restart_evidence --config <driver config>
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

from sec_rag.bulk.runner import BulkRunner, atomic_write, load_config, validate_manifest
from sec_rag.bulk.runner_faults import load_fault_profile

# Runner config keys that size the batches a mid-phase boundary iterates over.
BATCH_SIZE_KEYS = {"embed_batch": "embed_batch_size", "upsert_batch": "upsert_batch_size"}
POINT_MODES = ("none", "partial", "all")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def point_id(fingerprint, accession: str, chunk_id: str) -> str:
    """Independent restatement of the runner's deterministic point identity."""
    name = json.dumps([fingerprint, accession, chunk_id], sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, name))


def process_alive(pid: int) -> bool:
    """True while ``pid`` names a running process (never signals the process)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def kill_process_tree(process) -> None:
    """Kill the launcher and any interpreter it spawned (venv launchers fork a child)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       capture_output=True, check=False)
    else:
        import signal

        with contextlib.suppress(OSError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    if process.poll() is None:
        process.kill()


class QdrantEvidenceReader:
    """Read-only view of live points: ids and identity payload fields only."""

    def __init__(self, url=None, timeout=None, page_size=None, client=None):
        from qdrant_client import QdrantClient

        self.page_size = page_size
        self.client = client if client is not None else QdrantClient(url=url, timeout=timeout)

    def collection_count(self, collection):
        if not self.client.collection_exists(collection):
            return None
        return self.client.count(collection, exact=True).count

    def accession_points(self, collection, accession):
        from qdrant_client import models

        if not self.client.collection_exists(collection):
            return []
        selector = models.Filter(must=[models.FieldCondition(
            key="accession", match=models.MatchValue(value=accession))])
        points, offset = [], None
        while True:
            records, offset = self.client.scroll(
                collection, scroll_filter=selector, limit=self.page_size, offset=offset,
                with_payload=["chunk_id", "accession", "index_fingerprint"], with_vectors=False,
            )
            points += [{"id": str(record.id), **{
                key: record.payload.get(key) for key in ("chunk_id", "accession", "index_fingerprint")
            }} for record in records]
            if offset is None:
                return points


def load_driver_config(path) -> dict:
    path = Path(path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("unsupported restart evidence config schema")
    if not config["sequence"]:
        raise ValueError("restart evidence requires at least one fault")
    names = [step["fault"] for step in config["sequence"]]
    if len(set(names)) != len(names):
        raise ValueError("restart evidence faults must be unique")
    for step in config["sequence"]:
        mode = step["expect"].get("points")
        if mode not in POINT_MODES:
            raise ValueError(f"expect.points must be one of {POINT_MODES}")
    config["_directory"] = str(path.resolve().parent)
    return config


class RestartEvidenceDriver:
    def __init__(self, config, *, reader=None, popen=subprocess.Popen, sleep=time.sleep,
                 monotonic=time.monotonic, wall=time.time):
        self.cfg = config
        self.base = Path(config["_directory"])
        self.reader = reader
        self.popen = popen
        self._sleep = sleep
        self._mono = monotonic
        self._wall = wall
        self.runner_config = self._path(config["runner_config"])
        self.profile = json.loads(self.runner_config.read_text(encoding="utf-8"))
        self.root = Path(self.profile["root"])
        self.manifest_path = self._path(config["manifest"])
        self.fault_profile_path = self._path(config["fault_profile"])
        self.app_directory = self._path(config["app_directory"])
        self.output = self._path(config["evidence_output"])
        # Packages missing from the interpreter's environment resolve from these
        # directories, searched after the environment's own (never via PYTHONPATH).
        self.fallback_site_packages = list(config.get("fallback_site_packages", []))
        for directory in self.fallback_site_packages:
            if directory not in sys.path:
                sys.path.append(directory)
        rows = validate_manifest(
            [json.loads(line)
             for line in self.manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()],
            self.profile,
        )
        self.accessions = sorted(row["accession"] for row in rows)
        self.fault_profile = load_fault_profile(self.fault_profile_path)
        self.faults = {fault["name"]: fault for fault in self.fault_profile["faults"]}
        self.launches, self.snapshots, self.checks = [], [], []

    def _path(self, value) -> Path:
        path = Path(value)
        return path if path.is_absolute() else (self.base / path).resolve()

    def _check(self, name, passed, detail=None):
        self.checks.append({"name": name, "passed": bool(passed), "detail": detail})
        return bool(passed)

    # -- preconditions -------------------------------------------------------

    def preflight(self):
        if (self.root / "checkpoints.sqlite3").exists() and not self.cfg["allow_existing_root"]:
            raise ValueError("restart evidence requires a fresh run root (no checkpoint database)")
        planned = {}
        for step in self.cfg["sequence"]:
            fault = self.faults.get(step["fault"])
            if fault is None:
                raise ValueError(f"fault is not in the fault profile: {step['fault']}")
            marker = self.root / self.fault_profile["marker_directory"] / f"{step['fault']}.json"
            if marker.exists() and not self.cfg["allow_existing_root"]:
                raise ValueError(f"stale fault marker would disable the fault: {marker}")
            if fault["accession_ordinal"] >= len(self.accessions):
                raise ValueError("fault accession_ordinal is outside the manifest")
            stage = self.cfg["boundary_interrupts_stage"][fault["boundary"]]
            if stage is not None:
                key = (fault["accession_ordinal"], stage)
                planned[key] = planned.get(key, 0) + 1
        for (ordinal, stage), count in planned.items():
            if count > self.profile["max_attempts"] - 1:
                raise ValueError(
                    f"planned interruptions of {self.accessions[ordinal]} stage {stage} "
                    "exhaust the attempt budget"
                )
        if self.cfg.get("check_sec_identity", False):
            self._require_sec_identity()

    def _require_sec_identity(self):
        """Fail before the first launch if the runner could not find the SEC identity.

        Mirrors the lookup in ``sec_http``: the named variable in the child
        environment, then the configured env file. Only presence is checked; the
        value is never read into a message.
        """
        access = json.loads((self.runner_config.parent / self.profile["sec_access_config"])
                            .read_text(encoding="utf-8"))
        variable, env_file = access["identity_environment_variable"], access["identity_env_file"]
        if {**os.environ, **self.cfg.get("environment", {})}.get(variable):
            return
        if env_file:
            from dotenv import dotenv_values

            if dotenv_values(env_file).get(variable):
                return
        raise ValueError(
            f"SEC identity {variable} is not available to the runner "
            f"(environment or {env_file}); supply it before the evidence run"
        )

    # -- launching -----------------------------------------------------------

    def _variables(self, **extra):
        values = {
            "python": self.cfg["python_executable"], "runner_config": str(self.runner_config),
            "manifest": str(self.manifest_path), "fault_profile": str(self.fault_profile_path),
            "app_directory_repr": repr(self.app_directory.as_posix()),
            "fallback_site_packages_repr": repr(self.fallback_site_packages),
            **self.cfg.get("variables", {}), **extra,
        }
        return values

    def _expand(self, template, variables):
        return [item.format(**variables) for item in template]

    def command_for(self, action, fault=None):
        """The exact argument vector for one launch of the runner CLI."""
        variables = self._variables(
            action=action, fault=fault or "",
            report_output=str(self.root / self.cfg["report_output"]),
            table_output=str(self.root / self.cfg["table_output"]),
        )
        command = self._expand(
            self.cfg["commands"]["report" if action == "report" else "runner"], variables
        )
        if fault:
            command += self._expand(self.cfg["fault_arguments"], variables)
        return command

    def _launch(self, action, *, fault=None):
        command = self.command_for(action, fault)
        logs = self.root / self.cfg["log_directory"]
        logs.mkdir(parents=True, exist_ok=True)
        label = f"{len(self.launches):02d}-{action}" + (f"-{fault}" if fault else "")
        started_wall, started = self._wall(), self._mono()
        marker = self.root / self.fault_profile["marker_directory"] / f"{fault}.json" if fault else None
        killed_by, timed_out = None, False
        with (logs / f"{label}.stdout.txt").open("wb") as out, \
                (logs / f"{label}.stderr.txt").open("wb") as err:
            process = self.popen(
                command, cwd=str(self.app_directory), stdout=out, stderr=err,
                env={**os.environ, **self.cfg.get("environment", {})},
                start_new_session=os.name != "nt",
            )
            limit = self.cfg["fault_wait_timeout_seconds" if fault else "resume_timeout_seconds"]
            holds = fault is not None and self.faults[fault]["action"] == "hold"
            while process.poll() is None:
                if holds and marker.exists():
                    kill_process_tree(process)
                    killed_by = "driver"
                    break
                if self._mono() - started > limit:
                    kill_process_tree(process)
                    timed_out = True
                    break
                self._sleep(self.cfg["poll_seconds"])
            returncode = process.wait()
        marker_data = json.loads(marker.read_text()) if marker is not None and marker.exists() else None
        runner_pid = marker_data["pid"] if marker_data else None
        gone = True
        if runner_pid is not None:
            deadline = self._mono() + self.cfg["process_exit_wait_seconds"]
            while process_alive(runner_pid) and self._mono() < deadline:
                self._sleep(self.cfg["poll_seconds"])
            gone = not process_alive(runner_pid)
        record = {
            "index": len(self.launches), "action": action, "fault": fault, "command": command,
            "pid": process.pid, "started_wall": started_wall, "ended_wall": self._wall(),
            "wall_seconds": self._wall() - started_wall, "monotonic_seconds": self._mono() - started,
            "returncode": returncode, "killed_by": killed_by, "timed_out": timed_out,
            "marker": marker_data, "runner_pid": runner_pid, "runner_process_gone": gone,
            "stdout_log": str(logs / f"{label}.stdout.txt"),
            "stderr_log": str(logs / f"{label}.stderr.txt"),
        }
        self.launches.append(record)
        return record

    # -- observation -----------------------------------------------------------

    def _resolved_runner(self):
        resolved = load_config(self.root / self.profile["resolved_config_filename"])
        return resolved, BulkRunner(resolved, sec=None, parser=None, embedder=None, store=None)

    def _reader(self, resolved):
        if self.reader is None:
            qdrant = self.cfg["qdrant"]
            self.reader = QdrantEvidenceReader(
                qdrant["url"] or resolved["qdrant_url"], qdrant["timeout_seconds"],
                qdrant["scroll_page_size"],
            )
        return self.reader

    def _snapshot(self, label):
        resolved, runner = self._resolved_runner()
        status = runner.status()
        sidecar_path = self.root / resolved["readiness_filename"]
        sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.exists() else None
        collection = sidecar["collection_name"] if sidecar else resolved["collection"]
        reader = self._reader(resolved)
        points = {accession: reader.accession_points(collection, accession)
                  for accession in self.accessions}
        snapshot = {
            "label": label, "wall_time": self._wall(), "collection": collection,
            "accessions": {row["accession"]: {"stage": row["stage"], "outcome": row["outcome"],
                                              "attempts": row["attempts"]}
                           for row in status["accessions"]},
            "readiness": None if sidecar is None else {
                key: sidecar[key] for key in ("point_count", "unresolved_accessions",
                                              "failed_accessions", "unavailable_accessions")
            } | {"ready_accessions": sorted(sidecar["ready_accessions"])},
            "qdrant": {accession: {"count": len(items), "ids": sorted(item["id"] for item in items)}
                       for accession, items in points.items()},
            "qdrant_collection_total": reader.collection_count(collection),
        }
        self.snapshots.append(snapshot)
        return snapshot

    # -- verification ----------------------------------------------------------

    def _verify_final(self, resolved, runner):
        sidecar = json.loads((self.root / resolved["readiness_filename"]).read_text())
        reader = self._reader(resolved)
        collection = sidecar["collection_name"]
        fingerprint = sidecar["index_fingerprint"]
        ready = sidecar["ready_accessions"]
        expected_ready = (self.accessions if self.cfg["expected"]["all_ready"]
                          else self.cfg["expected"]["ready_accessions"])
        self._check("sidecar_schema_and_identity",
                    sidecar["schema_version"] == 1 and fingerprint == resolved["index_fingerprint"]
                    and collection == resolved["collection"],
                    {"collection": collection})
        self._check("sidecar_ready_accessions_exact", sorted(ready) == sorted(expected_ready),
                    {"ready": sorted(ready), "expected": sorted(expected_ready)})
        self._check("sidecar_has_no_unresolved",
                    not sidecar["unresolved_accessions"],
                    sidecar["unresolved_accessions"])
        self._check("sidecar_point_count_is_sum_of_ready_chunks",
                    sidecar["point_count"] == sum(len(ids) for ids in ready.values()),
                    {"point_count": sidecar["point_count"]})
        expected_all = {}
        for accession in self.accessions:
            live = reader.accession_points(collection, accession)
            ids = [item["id"] for item in live]
            expected = {point_id(fingerprint, accession, chunk_id): chunk_id
                        for chunk_id in ready.get(accession, [])}
            expected_all[accession] = set(expected)
            self._check(f"qdrant_no_duplicate_ids[{accession}]", len(ids) == len(set(ids)),
                        {"count": len(ids), "unique": len(set(ids))})
            self._check(f"qdrant_exact_ids[{accession}]", set(ids) == set(expected),
                        {"live": len(set(ids)), "expected": len(expected),
                         "missing": sorted(set(expected) - set(ids))[:5],
                         "unexpected": sorted(set(ids) - set(expected))[:5]})
            self._check(f"qdrant_payload_identity[{accession}]",
                        all(item["accession"] == accession
                            and item["index_fingerprint"] == fingerprint
                            and expected.get(item["id"]) == item["chunk_id"] for item in live),
                        None)
        total = reader.collection_count(collection)
        if self.cfg["qdrant"]["collection_dedicated"]:
            self._check("qdrant_collection_total_equals_sidecar_point_count",
                        total == sidecar["point_count"],
                        {"collection_total": total, "point_count": sidecar["point_count"]})
        table = runner.stage_table()
        self._check_attempts(table)
        return expected_all, table, sidecar

    def _check_attempts(self, table):
        sessions, rows = table["sessions"], table["rows"]
        crashed = [item for item in sessions if item["exit_state"] is None]
        self._check("crashed_sessions_equal_planned_stops",
                    len(crashed) == len(self.cfg["sequence"]),
                    {"crashed": len(crashed), "planned": len(self.cfg["sequence"])})
        planned = {}
        for step in self.cfg["sequence"]:
            fault = self.faults[step["fault"]]
            stage = self.cfg["boundary_interrupts_stage"][fault["boundary"]]
            if stage is not None:
                key = (self.accessions[fault["accession_ordinal"]], stage)
                planned[key] = planned.get(key, 0) + 1
        for accession in self.accessions:
            reverify = sum(1 for session in sessions
                           if session["start_state"].get(accession, {}).get("outcome") == "ready")
            for stage in ("pending", "downloaded", "parsed", "embedded", "upserted"):
                mine = [row for row in rows if row["accession"] == accession and row["stage"] == stage]
                ok = sum(row["result"] == "ok" for row in mine)
                interrupted = sum(row["result"] == "interrupted" for row in mine)
                expected_ok = 1 + (reverify if stage == "upserted" else 0)
                self._check(f"stage_completed_once[{accession}:{stage}]", ok == expected_ok,
                            {"ok": ok, "expected": expected_ok})
                self._check(f"interrupted_attempts_match_plan[{accession}:{stage}]",
                            interrupted == planned.get((accession, stage), 0),
                            {"interrupted": interrupted,
                             "planned": planned.get((accession, stage), 0)})

    def _verify_steps(self, resolved, sidecar, expected_all):
        for step, launch, snapshot in zip(
            self.cfg["sequence"], self.step_launches, self.step_snapshots, strict=True
        ):
            name = step["fault"]
            fault = self.faults[name]
            accession = self.accessions[fault["accession_ordinal"]]
            expect = step["expect"]
            self._check(f"fault_fired[{name}]", launch["marker"] is not None and not launch["timed_out"],
                        {"returncode": launch["returncode"], "timed_out": launch["timed_out"]})
            self._check(f"runner_process_gone[{name}]", launch["runner_process_gone"],
                        {"runner_pid": launch["runner_pid"]})
            if fault["action"] == "exit":
                self._check(f"exit_code[{name}]", launch["returncode"] == fault["exit_code"],
                            {"returncode": launch["returncode"], "expected": fault["exit_code"]})
            else:
                self._check(f"killed_externally[{name}]", launch["killed_by"] == "driver", None)
            state = snapshot["accessions"][accession]
            self._check(f"stage_after_stop[{name}]", state["stage"] in expect["stage"],
                        {"stage": state["stage"], "allowed": expect["stage"]})
            chunks = len(sidecar["ready_accessions"].get(accession, []))
            count = snapshot["qdrant"][accession]["count"]
            wanted = {"none": count == 0, "partial": 0 < count < chunks, "all": count == chunks}
            self._check(f"qdrant_points_after_stop[{name}]", wanted[expect["points"]],
                        {"count": count, "chunks": chunks, "mode": expect["points"]})
            key = BATCH_SIZE_KEYS.get(fault["boundary"])
            if key is not None:
                batches = math.ceil(chunks / resolved[key])
                self._check(f"stopped_mid_phase[{name}]", fault["occurrence"] < batches,
                            {"occurrence": fault["occurrence"], "batches": batches})
            if expect.get("readiness_unresolved"):
                readiness = snapshot["readiness"]
                self._check(f"readiness_unresolved_after_stop[{name}]",
                            readiness is not None and not readiness["ready_accessions"]
                            and accession in readiness["unresolved_accessions"],
                            readiness)
            self._check(f"no_duplicates_or_foreign_points[{name}]", all(
                len(item["ids"]) == len(set(item["ids"])) and set(item["ids"]) <= expected_all[acc]
                for acc, item in snapshot["qdrant"].items()), None)

    # -- run ---------------------------------------------------------------------

    def run(self):
        self.preflight()
        self.step_launches, self.step_snapshots = [], []
        aborted = None
        for index, step in enumerate(self.cfg["sequence"]):
            launch = self._launch("run" if index == 0 else "resume", fault=step["fault"])
            self.step_launches.append(launch)
            if launch["marker"] is None or launch["timed_out"]:
                aborted = step["fault"]
                self._check(f"fault_fired[{step['fault']}]", False,
                            {"returncode": launch["returncode"], "timed_out": launch["timed_out"]})
                break
            self.step_snapshots.append(self._snapshot(f"after-stop:{step['fault']}"))
        evidence_files = {}
        if aborted is None:
            final = self._launch("resume")
            self._check("final_resume_completes",
                        final["returncode"] == 0 and not final["timed_out"],
                        {"returncode": final["returncode"]})
            report = self._launch("report")
            self._check("report_command_succeeds", report["returncode"] == 0, None)
            evidence_files = {
                "report": str(self.root / self.cfg["report_output"]),
                "stage_table": str(self.root / self.cfg["table_output"]),
            }
            resolved, runner = self._resolved_runner()
            final_snapshot = self._snapshot("after-final-resume")
            expected_all, table, sidecar = self._verify_final(resolved, runner)
            self._verify_steps(resolved, sidecar, expected_all)
            if self.cfg["idempotent_rerun"]:
                before = {a: set(item["ids"]) for a, item in final_snapshot["qdrant"].items()}
                rerun = self._launch("resume")
                again = self._snapshot("after-idempotent-rerun")
                self._check("idempotent_rerun_keeps_exact_points",
                            rerun["returncode"] == 0
                            and {a: set(item["ids"]) for a, item in again["qdrant"].items()} == before
                            and all(len(item["ids"]) == item["count"]
                                    for item in again["qdrant"].values()), None)
            evidence_files["stage_table_rows"] = len(table["rows"])
        evidence = {
            "schema_version": 1, "kind": "bulk_runner_restart_evidence",
            "name": self.cfg["name"], "passed": all(item["passed"] for item in self.checks),
            "aborted_at_fault": aborted, "inputs": {
                "runner_config": {"path": str(self.runner_config),
                                  "sha256": file_sha256(self.runner_config)},
                "manifest": {"path": str(self.manifest_path), "sha256": file_sha256(self.manifest_path)},
                "fault_profile": {"path": str(self.fault_profile_path),
                                  "sha256": file_sha256(self.fault_profile_path)},
                "accessions": self.accessions,
            }, "launches": self.launches, "snapshots": self.snapshots, "checks": self.checks,
            "outputs": evidence_files, "python": sys.version.split()[0],
        }
        atomic_write(self.output, json.dumps(evidence, sort_keys=True, indent=1).encode())
        return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    driver = RestartEvidenceDriver(load_driver_config(args.config))
    evidence = driver.run()
    failed = [item["name"] for item in evidence["checks"] if not item["passed"]]
    print(json.dumps({"passed": evidence["passed"], "failed_checks": failed,
                      "evidence": str(driver.output)}, sort_keys=True))
    return 0 if evidence["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
