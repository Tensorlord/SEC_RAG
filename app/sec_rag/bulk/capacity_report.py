"""Deterministic capacity report builder for the pilot bulk-indexing measurement.

Input is raw captured data only (named in the JSON configuration): the runner's
stage table per model (kind ``bulk_runner_stage_table``), the launcher's launch
record / process samples / stdout events, the host sampler's JSONL, and the
frozen sample design. Every constant (stage-to-phase mapping, metric paths,
throughput definitions, bootstrap settings, resource groups, population counts)
comes from the configuration; this module holds only the estimator logic and the
output protocol. Same inputs and configuration always produce byte-identical
output (no clock, no randomness beyond a seeded, order-stable generator).

Usage:
    python -m sec_rag.bulk.capacity_report --config CONFIG [--base-dir DIR]
        --output-json REPORT.json [--output-md REPORT.md] [--template TEMPLATE.json]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import random
import re
import sys
import traceback
from collections import Counter
from pathlib import Path, PureWindowsPath

ERROR_PREFIX = "CAPACITY_REPORT_ERROR="
ERROR_EXIT = 4
SCHEMA_VERSION = 1
STAGE_TABLE_KIND = "bulk_runner_stage_table"
STAGE_PREFIX = "CAPACITY_STAGE="  # launcher/bootstrap stage-event protocol token
RESULTS = ("ok", "retry", "terminal", "interrupted")
OUTCOMES = ("ready", "failed", "unavailable", "unresolved", "not_run")
REDUCERS = ("sum_ok", "sum_all", "max_ok", "max_all", "last_ok")
PATH_TOKEN = re.compile(r"^(?P<key>[^\[\]]+)(?P<star>\[\*\])?$")


class CapacityReportError(Exception):
    def __init__(self, code: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def _fail(code: str, message: str, **details: object) -> None:
    raise CapacityReportError(code, message, **details)


# --------------------------------------------------------------- statistics


def _percentile(sorted_values: list[float], percent: float) -> float:
    """Linear interpolation between closest ranks (position = (n - 1) * p / 100)."""
    position = (len(sorted_values) - 1) * percent / 100.0
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def _percentile_key(percent: float) -> str:
    return "p" + format(percent, "g")


def distribution(
    values: list[float], labels: list[str], *, percentiles: list[float], tail_count: int
) -> dict:
    """n, sum, mean, min, max, median, configured percentiles and the largest values."""
    pairs = sorted(zip(values, labels, strict=True), key=lambda pair: (-pair[0], pair[1]))
    ordered = sorted(values)
    keys = [_percentile_key(p) for p in percentiles]
    if not ordered:
        return {
            "n": 0,
            "sum": None,
            "mean": None,
            "min": None,
            "max": None,
            "median": None,
            "percentiles": dict.fromkeys(keys),
            "tails": [],
        }
    total = math.fsum(ordered)
    return {
        "n": len(ordered),
        "sum": total,
        "mean": total / len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "median": _percentile(ordered, 50),
        "percentiles": {
            key: _percentile(ordered, p) for key, p in zip(keys, percentiles, strict=True)
        },
        "tails": [{"accession": label, "value": value} for value, label in pairs[:tail_count]],
    }


# ------------------------------------------------------------------ config


def _need(parent: object, keys: set[str], where: str, optional: set[str] | None = None) -> dict:
    if not isinstance(parent, dict):
        _fail("invalid_config", f"{where} must be an object", field=where)
    optional = optional or set()
    unknown, missing = sorted(set(parent) - keys - optional), sorted(keys - set(parent))
    if unknown or missing:
        _fail(
            "invalid_config",
            f"{where} keys mismatch: unknown={unknown} missing={missing}",
            field=where,
        )
    return parent


def _listed(parent: dict, key: str, where: str) -> list:
    value = parent.get(key)
    if not isinstance(value, list) or not value:
        _fail("invalid_config", f"{where}.{key} must be a non-empty list", field=f"{where}.{key}")
    return value


def _text(parent: dict, key: str, where: str) -> str:
    value = parent.get(key)
    if not isinstance(value, str) or not value:
        _fail("invalid_config", f"{where}.{key} must be a non-empty string", field=f"{where}.{key}")
    return value


def _number(
    parent: dict, key: str, where: str, *, minimum: float = 0.0, integer: bool = False
) -> float:
    value = parent.get(key)
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value > minimum
    if integer:
        ok = ok and isinstance(value, int)
    if not ok:
        _fail(
            "invalid_config",
            f"{where}.{key} must be a number greater than {minimum}",
            field=f"{where}.{key}",
        )
    return value


def validate_config(config: object) -> dict:
    top = {
        "schema_version",
        "report_name",
        "contract",
        "design",
        "population",
        "models",
        "excluded_attempts",
        "measured_run",
        "phases",
        "fetch_phase",
        "sec_request_metric",
        "metrics",
        "throughputs",
        "estimation",
        "storage",
        "resources",
        "resource_groups",
        "reliability",
        "statistics",
        "interval_statements",
        "assumptions",
        "limitations",
        "output",
    }
    _need(config, top, "config")
    if config["schema_version"] != SCHEMA_VERSION:
        _fail("invalid_config", "unsupported report configuration schema", field="schema_version")
    _text(config, "report_name", "config")
    _need(config["contract"], {"name", "path"}, "contract")
    _need(
        config["design"],
        {
            "sample",
            "selection",
            "runner_manifest",
            "sec_access",
            "parsing_config",
            "chunking_config",
        },
        "design",
        {"parser_module"},
    )
    population = _need(
        config["population"],
        {
            "historical_index_rows",
            "unique_accessions",
            "registrant_alias_rows",
            "supplemental_documents",
        },
        "population",
    )
    _need(
        population["supplemental_documents"],
        {"count", "status", "reason"},
        "population.supplemental_documents",
    )
    for model in _listed(config, "models", "config"):
        _need(
            model, {"name", "embedding_config", "token_counter", "run_root", "inputs"}, "models[]"
        )
        _need(
            model["inputs"], {"stage_table"}, "models[].inputs", {"launch_record", "host_samples"}
        )
    names = [model["name"] for model in config["models"]]
    if len(set(names)) != len(names):
        _fail("invalid_config", "model names must be unique", field="models")
    for entry in config["excluded_attempts"]:
        _need(entry, {"path", "reason"}, "excluded_attempts[]")
    _need(
        config["measured_run"],
        {"accession_concurrency", "stage_overlap", "description"},
        "measured_run",
    )
    phases = _listed(config, "phases", "config")
    for phase in phases:
        _need(phase, {"name", "stage", "resource"}, "phases[]")
    phase_names = [phase["name"] for phase in phases]
    if len(set(phase_names)) != len(phase_names) or config["fetch_phase"] not in phase_names:
        _fail(
            "invalid_config", "phase names must be unique and include fetch_phase", field="phases"
        )
    resources = set(config["resource_groups"])
    if not {phase["resource"] for phase in phases} <= resources:
        _fail(
            "invalid_config",
            "every phase resource must be a declared resource group",
            field="resource_groups",
        )
    metric_names = []
    for metric in _listed(config, "metrics", "config"):
        _need(metric, {"name", "stage", "path", "reduce"}, "metrics[]", {"missing_as_zero"})
        if metric["reduce"] not in REDUCERS:
            _fail("invalid_config", f"metric reducer must be one of {REDUCERS}", field="metrics")
        metric_names.append(metric["name"])
    if config["sec_request_metric"] not in metric_names:
        _fail("invalid_config", "sec_request_metric must name a metric", field="sec_request_metric")
    for throughput in _listed(config, "throughputs", "config"):
        _need(throughput, {"name", "numerator", "denominator", "scale", "unit"}, "throughputs[]")
    _need(config["estimation"], {"outcomes"}, "estimation")
    storage = _need(
        config["storage"],
        {"artifact_groups", "vector_element_bytes", "points_variable", "qdrant"},
        "storage",
    )
    _need(
        storage["qdrant"],
        {
            "du_command",
            "vhdx_file",
            "tmp_tree",
            "run_tree",
            "collection_http",
            "points_value",
            "volume",
        },
        "storage.qdrant",
        {"rss_command"},
    )
    _need(config["resources"], {"gpu_device_index"}, "resources")
    _need(config["reliability"], {"http_stage", "http_path"}, "reliability")
    stats = _need(
        config["statistics"],
        {
            "percentile_method",
            "percentiles",
            "tail_count",
            "min_documents_for_interval",
            "bootstrap",
        },
        "statistics",
    )
    if stats["percentile_method"] != "linear":
        _fail(
            "invalid_config", "only the linear percentile method is implemented", field="statistics"
        )
    _need(stats["bootstrap"], {"replicates", "confidence_level", "seed"}, "statistics.bootstrap")
    _number(stats["bootstrap"], "replicates", "statistics.bootstrap", integer=True)
    level = stats["bootstrap"]["confidence_level"]
    if not isinstance(level, float) or not 0.0 < level < 1.0:
        _fail(
            "invalid_config",
            "confidence_level must be a float in (0, 1)",
            field="statistics.bootstrap",
        )
    _number(stats, "min_documents_for_interval", "statistics", integer=True)
    _need(config["interval_statements"], {"covers", "does_not_cover"}, "interval_statements")
    for item in config["assumptions"]:
        _need(item, {"id", "text"}, "assumptions[]")
    _need(config["output"], {"markdown_template"}, "output")
    return config


def load_config(path: str | Path, *, base_dir: str | Path | None = None) -> dict:
    """Load and structurally validate the configuration; no input file is opened."""
    try:
        raw = Path(path).read_bytes()
        config = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as error:
        raise CapacityReportError(
            "unreadable_config", f"cannot load configuration {path}: {error}"
        ) from error
    return validate_config(config)


# ----------------------------------------------------------------- readers


class Workspace:
    """Resolves configured paths, hashes every input once, and refuses forbidden locations."""

    def __init__(self, base_dir: Path, excluded: list[dict]) -> None:
        self.base_dir = base_dir
        self.excluded = [(entry, self.resolve(entry["path"])) for entry in excluded]
        self.inputs: list[dict] = []

    def resolve(self, value: str) -> Path:
        path = Path(value)
        return (path if path.is_absolute() else self.base_dir / path).resolve()

    def guard(self, role: str, value: str, run_root: Path | None) -> Path:
        path = self.resolve(value)
        for entry, excluded in self.excluded:
            if path == excluded or path.is_relative_to(excluded):
                _fail(
                    "input_in_excluded_attempt",
                    f"{role} {value} lies inside excluded attempt {entry['path']}",
                )
        if run_root is not None and not path.is_relative_to(run_root):
            _fail("input_outside_run_root", f"{role} {value} is outside the measurement run root")
        return path

    def read(
        self, role: str, value: str, model: str | None = None, run_root: Path | None = None
    ) -> bytes:
        path = self.guard(role, value, run_root)
        try:
            data = path.read_bytes()
        except OSError as error:
            raise CapacityReportError(
                "missing_input", f"cannot read {role} {value}: {error}"
            ) from error
        self.inputs.append(
            {
                "role": role,
                "model": model,
                "path": value.replace("\\", "/"),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
        )
        return data

    def json(
        self, role: str, value: str, model: str | None = None, run_root: Path | None = None
    ) -> dict:
        data = self.read(role, value, model, run_root)
        try:
            document = json.loads(data.decode("utf-8-sig"))
        except ValueError as error:
            raise CapacityReportError(
                "invalid_json", f"{role} {value} is not valid JSON: {error}"
            ) from error
        if not isinstance(document, dict):
            _fail("invalid_json", f"{role} {value} must contain a JSON object")
        return document

    def jsonl(
        self, role: str, value: str, model: str | None = None, run_root: Path | None = None
    ) -> list[dict]:
        text = self.read(role, value, model, run_root).decode("utf-8-sig")
        try:
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        except ValueError as error:
            raise CapacityReportError(
                "invalid_json", f"{role} {value} contains an invalid JSONL line: {error}"
            ) from error


def _utc(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value)


def _epoch(value: float) -> dt.datetime:
    return dt.datetime.fromtimestamp(value, dt.UTC)


def _number_or_none(value: object) -> float | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# ------------------------------------------------------------ metric access


def _extract(metrics: object, path: str) -> object:
    """Dotted path with an optional ``[*]`` suffix that sums a list of numbers (None if any is missing)."""
    current = metrics
    tokens = path.split(".")
    for position, token in enumerate(tokens):
        match = PATH_TOKEN.match(token)
        if not isinstance(current, dict) or match is None or match.group("key") not in current:
            return None
        current = current[match.group("key")]
        if match.group("star"):
            if not isinstance(current, list):
                return None
            rest = ".".join(tokens[position + 1 :])
            items = [_extract(item, rest) if rest else item for item in current]
            numbers = [_number_or_none(item) for item in items]
            return None if None in numbers else math.fsum(numbers)
    return current


def _reduce(spec: dict, rows: list[dict], counter: str) -> float | None:
    path = spec["path"].replace("{counter}", counter)
    ok_only = spec["reduce"].endswith("_ok")
    candidates = [
        row
        for row in rows
        if (spec["stage"] == "*" or row["stage"] == spec["stage"])
        and (not ok_only or row["result"] == "ok")
    ]
    values = [_number_or_none(_extract(row["metrics"], path)) for row in candidates]
    present = [value for value in values if value is not None]
    if not present:
        return 0.0 if spec.get("missing_as_zero") and candidates else None
    kind = spec["reduce"].split("_")[0]
    if kind == "sum":
        return math.fsum(present)
    if kind == "max":
        return max(present)
    return present[-1]


# ------------------------------------------------------------------- model


def _max_concurrency(rows: list[dict]) -> int:
    events = []
    for row in rows:
        if (
            _number_or_none(row.get("start_wall")) is not None
            and _number_or_none(row.get("end_wall")) is not None
        ):
            events.append((row["start_wall"], 1))
            events.append((row["end_wall"], -1))
    events.sort(key=lambda event: (event[0], event[1]))  # ends before starts at equal instants
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


class ModelData:
    """Per-model parsed inputs and per-accession variables."""

    def __init__(self, config: dict, spec: dict, design: dict, workspace: Workspace) -> None:
        self.spec = spec
        self.name = spec["name"]
        self.config = config
        run_root = workspace.resolve(spec["run_root"])
        for entry, excluded in workspace.excluded:
            if run_root == excluded or run_root.is_relative_to(excluded):
                _fail(
                    "run_root_in_excluded_attempt",
                    f"run root of {self.name} lies inside {entry['path']}",
                )
        self.embedding = workspace.json("embedding_config", spec["embedding_config"], self.name)
        table = workspace.json("stage_table", spec["inputs"]["stage_table"], self.name, run_root)
        if table.get("kind") != STAGE_TABLE_KIND or table.get("schema_version") != SCHEMA_VERSION:
            _fail(
                "invalid_stage_table",
                f"{spec['inputs']['stage_table']} is not a {STAGE_TABLE_KIND} v1 document",
            )
        if not table.get("telemetry_enabled"):
            _fail("telemetry_disabled", "the stage table was produced without runner telemetry")
        for key in ("rows", "accessions", "sessions"):
            if not isinstance(table.get(key), list):
                _fail("invalid_stage_table", f"stage table lacks the {key} list")
        self.table = table
        self.launch = self.launch_dir = None
        self.samples: list[dict] = []
        self.sample_header: dict | None = None
        self.launcher_samples: list[dict] = []
        self.stdout_events: list[dict] = []
        launch_path = spec["inputs"].get("launch_record")
        if launch_path:
            self.launch = workspace.json("launch_record", launch_path, self.name, run_root)
            self.launch_dir = workspace.guard("launch_record", launch_path, run_root).parent
            self._read_launch_files(workspace, run_root)
        host_path = spec["inputs"].get("host_samples")
        if host_path:
            records = workspace.jsonl("host_samples", host_path, self.name, run_root)
            headers = [r for r in records if r.get("kind") == "capacity_sample_header"]
            self.sample_header = headers[0] if headers else None
            self.samples = [r for r in records if r.get("kind") == "capacity_sample"]
        self._index_accessions(design)
        self._variables()

    def _read_launch_files(self, workspace: Workspace, run_root: Path) -> None:
        stdout_name = PureWindowsPath(self.launch["stdout"]["path"]).name
        samples_name = PureWindowsPath(self.launch["samples"]["path"]).name
        directory = self.spec["inputs"]["launch_record"].replace("\\", "/").rsplit("/", 1)[0]
        text = workspace.read(
            "launcher_stdout", f"{directory}/{stdout_name}", self.name, run_root
        ).decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith(STAGE_PREFIX):
                try:
                    self.stdout_events.append(json.loads(line[len(STAGE_PREFIX) :]))
                except ValueError:
                    continue
        self.launcher_samples = workspace.jsonl(
            "launcher_samples", f"{directory}/{samples_name}", self.name, run_root
        )

    def _index_accessions(self, design: dict) -> None:
        selected = design["by_accession"]
        known = {item["accession"]: item for item in self.table["accessions"]}
        unknown = sorted(set(known) - set(selected))
        unknown += sorted(
            {row["accession"] for row in self.table["rows"]} - set(selected) - set(unknown)
        )
        if unknown:
            _fail(
                "unknown_accession",
                f"stage table accessions are not in the frozen selection: {unknown}",
            )
        self.rows: dict[str, list[dict]] = {accession: [] for accession in selected}
        for row in self.table["rows"]:
            self.rows[row["accession"]].append(row)
        self.outcome: dict[str, str] = {}
        self.chunk_count: dict[str, int | None] = {}
        self.artifacts: dict[str, dict] = {}
        self.reason: dict[str, str | None] = {}
        for accession in selected:
            item = known.get(accession)
            if item is None:
                self.outcome[accession] = "not_run"
                self.chunk_count[accession] = None
                self.artifacts[accession] = {}
                self.reason[accession] = None
                continue
            self.outcome[accession] = (
                item["outcome"] if item["outcome"] in OUTCOMES else "unresolved"
            )
            self.chunk_count[accession] = (
                item["chunk_count"] if self.outcome[accession] != "not_run" else None
            )
            self.artifacts[accession] = item.get("artifact_bytes") or {}
            self.reason[accession] = item.get("reason")

    # -- variables ---------------------------------------------------------

    def _phase_numbers(self, accession: str, phase: dict) -> dict[str, float | None]:
        rows = [row for row in self.rows[accession] if row["stage"] == phase["stage"]]
        if not rows:
            return {key: None for key in ("seconds", "ok", "failed", "backoff", "attempts")}
        ok = math.fsum(
            r["duration_seconds"]
            for r in rows
            if r["result"] == "ok" and r["duration_seconds"] is not None
        )
        failed = math.fsum(
            r["duration_seconds"]
            for r in rows
            if r["result"] in ("retry", "terminal") and r["duration_seconds"] is not None
        )
        backoff = math.fsum(r["backoff_seconds"] for r in rows if r["backoff_seconds"] is not None)
        return {
            "seconds": ok + failed + backoff,
            "ok": ok,
            "failed": failed,
            "backoff": backoff,
            "attempts": float(len(rows)),
        }

    def _variables(self) -> None:
        config = self.config
        counter = self.spec["token_counter"]
        variables: dict[str, dict[str, float | None]] = {}
        phase_names = [phase["name"] for phase in config["phases"]]
        for accession in self.rows:
            values: dict[str, float | None] = {}
            totals = []
            for phase in config["phases"]:
                numbers = self._phase_numbers(accession, phase)
                name = phase["name"]
                values[f"seconds_{name}"] = numbers["seconds"]
                values[f"seconds_ok_{name}"] = numbers["ok"]
                values[f"seconds_failed_{name}"] = numbers["failed"]
                values[f"backoff_seconds_{name}"] = numbers["backoff"]
                values[f"attempts_{name}"] = numbers["attempts"]
                if numbers["seconds"] is not None:
                    totals.append(numbers["seconds"])
            values["seconds_total"] = math.fsum(totals) if totals else None
            artifacts = self.artifacts[accession]
            for group, members in config["storage"]["artifact_groups"].items():
                present = [
                    artifacts[m] for m in members if _number_or_none(artifacts.get(m)) is not None
                ]
                values[f"bytes_{group}"] = math.fsum(present) if present else None
            values["chunk_count"] = self.chunk_count[accession]
            for metric in config["metrics"]:
                values[metric["name"]] = _reduce(metric, self.rows[accession], counter)
            variables[accession] = values
        self.variables = variables
        self.variable_names = (
            [
                f"{prefix}_{name}"
                for name in phase_names
                for prefix in (
                    "seconds",
                    "seconds_ok",
                    "seconds_failed",
                    "backoff_seconds",
                    "attempts",
                )
            ]
            + ["seconds_total"]
            + [f"bytes_{group}" for group in config["storage"]["artifact_groups"]]
            + ["chunk_count"]
            + [metric["name"] for metric in config["metrics"]]
        )


# ------------------------------------------------------------ estimation


def _interval_bounds(replicates: list[float], level: float) -> tuple[float, float]:
    ordered = sorted(replicates)
    alpha = 1.0 - level
    return _percentile(ordered, 100.0 * alpha / 2.0), _percentile(
        ordered, 100.0 * (1.0 - alpha / 2.0)
    )


def _bootstrap(
    values: list[float], weights: list[float], frame_size: float, settings: dict, key: str
) -> list[float]:
    """Resample the covered documents of one form; replicate = frame_size * weighted mean."""
    seed = int(hashlib.sha256(f"{settings['seed']}|{key}".encode()).hexdigest()[:16], 16)
    generator = random.Random(seed)  # random() is stable across Python versions
    count = len(values)
    replicates = []
    for _ in range(int(settings["replicates"])):
        picks = [int(generator.random() * count) for _ in range(count)]
        weight = math.fsum(weights[i] for i in picks)
        replicates.append(frame_size * math.fsum(weights[i] * values[i] for i in picks) / weight)
    return replicates


class Estimator:
    """Form-stratified weighted estimates with percentile-bootstrap intervals where estimable."""

    def __init__(self, config: dict, design: dict, population: dict) -> None:
        self.config, self.design, self.population = config, design, population
        self.forms = list(design["frame"])
        self.stats = config["statistics"]
        self.outcomes = set(config["estimation"]["outcomes"])

    def estimate(self, model: ModelData, variable: str) -> dict:
        settings = self.stats["bootstrap"]
        minimum = self.stats["min_documents_for_interval"]
        by_form, replicate_sets = {}, {}
        for form in self.forms:
            documents = self.design["documents_by_form"].get(form, [])
            covered = [
                (doc, model.variables[doc["accession"]][variable])
                for doc in documents
                if model.outcome[doc["accession"]] in self.outcomes
                and model.variables[doc["accession"]][variable] is not None
            ]
            frame = self.design["frame"][form]
            entry = {
                "frame_size": frame,
                "selected": len(documents),
                "covered": len(covered),
                "mean": None,
                "projected_total": None,
                "weighted_total_covered": None,
            }
            if covered:
                weights = [doc["inclusion_weight"] for doc, _ in covered]
                values = [value for _, value in covered]
                entry["weighted_total_covered"] = math.fsum(
                    w * v for w, v in zip(weights, values, strict=True)
                )
                entry["mean"] = entry["weighted_total_covered"] / math.fsum(weights)
                entry["projected_total"] = frame * entry["mean"]
            if len(covered) >= minimum:
                replicates = _bootstrap(
                    values, weights, frame, settings, f"{model.name}|{variable}|{form}"
                )
                lower, upper = _interval_bounds(replicates, settings["confidence_level"])
                replicate_sets[form] = replicates
                entry["interval"] = {
                    "estimable": True,
                    "method": "bootstrap_percentile",
                    "replicates": int(settings["replicates"]),
                    "confidence_level": settings["confidence_level"],
                    "lower": lower,
                    "upper": upper,
                    "reason": None,
                }
            else:
                entry["interval"] = {
                    "estimable": False,
                    "method": None,
                    "replicates": None,
                    "confidence_level": None,
                    "lower": None,
                    "upper": None,
                    "reason": f"{len(covered)} covered documents; at least {minimum} are required",
                }
            by_form[form] = entry
        return self._combine(by_form, replicate_sets)

    def _combine(self, by_form: dict, replicate_sets: dict) -> dict:
        settings = self.stats["bootstrap"]
        missing = [form for form, entry in by_form.items() if entry["projected_total"] is None]
        point = (
            None if missing else math.fsum(entry["projected_total"] for entry in by_form.values())
        )
        non_estimable = [
            form for form, entry in by_form.items() if not entry["interval"]["estimable"]
        ]
        if non_estimable:
            interval = {
                "estimable": False,
                "lower": None,
                "upper": None,
                "method": None,
                "reason": f"forms without an estimable interval: {non_estimable}",
            }
        else:
            lower, upper = _interval_bounds(
                [math.fsum(parts) for parts in zip(*replicate_sets.values(), strict=True)],
                settings["confidence_level"],
            )
            interval = {
                "estimable": True,
                "method": "bootstrap_percentile",
                "lower": lower,
                "upper": upper,
                "confidence_level": settings["confidence_level"],
                "reason": None,
            }
        estimable = [form for form in by_form if form in replicate_sets]
        subtotal = None
        if estimable:
            lower, upper = _interval_bounds(
                [
                    math.fsum(parts)
                    for parts in zip(*(replicate_sets[f] for f in estimable), strict=True)
                ],
                settings["confidence_level"],
            )
            subtotal = {
                "forms": estimable,
                "point": math.fsum(by_form[f]["projected_total"] for f in estimable),
                "lower": lower,
                "upper": upper,
                "frame_share": math.fsum(by_form[f]["frame_size"] for f in estimable)
                / math.fsum(e["frame_size"] for e in by_form.values()),
            }
        excluded = self.population["excluded_by_form"]
        unique_point = None
        if point is not None:
            unique_point = point + math.fsum(
                excluded.get(f, 0) * by_form[f]["mean"] for f in by_form
            )
        assumed = sum(excluded.get(f, 0) for f in by_form)
        return {
            "by_form": by_form,
            "eligible_frame": {
                "point": point,
                "complete": not missing,
                "missing_forms": missing,
                "interval": interval,
                "estimable_forms_subtotal": subtotal,
                "non_estimable_forms_point": {
                    f: by_form[f]["projected_total"] for f in non_estimable
                },
            },
            "unique_population": {
                "point": unique_point,
                "assumed_excluded_accessions": assumed,
                "basis": "eligible-frame estimate plus the excluded accessions at their form mean (assumption)",
            },
            "per_index_row_mean": None
            if unique_point is None
            else unique_point / self.population["historical_index_rows"],
            "per_unique_accession_mean": None
            if unique_point is None
            else unique_point / self.population["unique_accessions"],
        }


# -------------------------------------------------------------- resources


def _window(model: ModelData) -> tuple[dt.datetime, dt.datetime, str] | None:
    if model.launch is not None:
        return _utc(model.launch["start_utc"]), _utc(model.launch["end_utc"]), "launch_record"
    sessions = [s for s in model.table["sessions"] if s.get("ended_wall") is not None]
    if not sessions:
        return None
    return (
        _epoch(min(s["started_wall"] for s in sessions)),
        _epoch(max(s["ended_wall"] for s in sessions)),
        "stage_table_sessions",
    )


def _series(samples: list[dict], getter) -> list[float]:
    values = []
    for sample in samples:
        try:
            value = getter(sample)
        except (KeyError, IndexError, TypeError):
            continue
        number = _number_or_none(value)
        if number is not None:
            values.append(number)
    return values


def _resources(model: ModelData, config: dict) -> tuple[dict, list[dict]]:
    window = _window(model)
    inside = outside = 0
    selected: list[dict] = []
    if window is not None:
        for sample in model.samples:
            when = _utc(sample["utc"])
            if window[0] <= when <= window[1]:
                selected.append(sample)
            else:
                outside += 1
        inside = len(selected)
    device = config["resources"]["gpu_device_index"]
    gpu = lambda key: lambda s: s["gpu"]["devices"][device][key]  # noqa: E731
    vram = _series(selected, gpu("memory_used_mib"))
    util = _series(selected, gpu("utilization_gpu_pct"))
    total_vram = _series(selected, gpu("memory_total_mib"))
    avail = _series(selected, lambda s: s["host"]["ram_available_bytes"])
    total_ram = _series(selected, lambda s: s["host"]["ram_total_bytes"])
    volume_key = config["storage"]["qdrant"]["volume"]
    free = _series(selected, lambda s: s["volumes"][volume_key]["free_bytes"])
    used = _series(selected, lambda s: s["volumes"][volume_key]["used_bytes"])
    rss = [
        v
        for v in (model.variables[a]["process_peak_rss_bytes"] for a in model.variables)
        if v is not None
    ]
    tree = _series(model.launcher_samples, lambda s: s["total_rss_bytes"])
    cpu = _series(model.launcher_samples, lambda s: s["total_cpu_seconds"])
    return {
        "samples": {
            "source": window[2] if window else None,
            "in_window": inside,
            "outside_window": outside,
            "window_start_utc": window[0].isoformat() if window else None,
            "window_end_utc": window[1].isoformat() if window else None,
        },
        "vram": {
            "baseline_mib": vram[0] if vram else None,
            "peak_mib": max(vram) if vram else None,
            "delta_mib": (max(vram) - vram[0]) if vram else None,
            "total_mib": total_vram[0] if total_vram else None,
        },
        "gpu_utilization_pct": {
            "max": max(util) if util else None,
            "mean": math.fsum(util) / len(util) if util else None,
        },
        "host_ram": {
            "baseline_available_bytes": avail[0] if avail else None,
            "min_available_bytes": min(avail) if avail else None,
            "max_drop_bytes": (avail[0] - min(avail)) if avail else None,
            "total_bytes": total_ram[0] if total_ram else None,
            "note": "host-wide: includes every competing process, not only the runner",
        },
        "process": {
            "peak_rss_bytes": max(rss) if rss else None,
            "basis": "maximum peak working set recorded by the runner at attempt boundaries",
        },
        "launcher": {
            "peak_tree_rss_bytes": max(tree) if tree else None,
            "last_total_cpu_seconds": cpu[-1] if cpu else None,
            "samples": len(tree),
        },
        "volume": {
            "name": volume_key,
            "baseline_free_bytes": free[0] if free else None,
            "final_free_bytes": free[-1] if free else None,
            "used_delta_bytes": (used[-1] - used[0]) if used else None,
        },
    }, selected


def _qdrant(model: ModelData, config: dict, selected: list[dict], dims: int) -> dict:
    cfg = config["storage"]["qdrant"]
    du = _series(
        selected,
        lambda s: (
            s["commands"][cfg["du_command"]]["parsed"]["total_bytes"]
            if s["commands"][cfg["du_command"]]["ok"]
            else None
        ),
    )
    vhdx = _series(selected, lambda s: s["files"][cfg["vhdx_file"]]["bytes"])
    tmp = _series(selected, lambda s: s["trees"][cfg["tmp_tree"]]["bytes"])
    run_tree = _series(selected, lambda s: s["trees"][cfg["run_tree"]]["bytes"])
    points = _series(
        selected, lambda s: s["http"][cfg["collection_http"]]["values"][cfg["points_value"]]
    )
    rss_label = cfg.get("rss_command")
    hwm = rss = []
    if rss_label is not None:

        def field(name: str):
            def getter(sample: dict) -> object:
                command = sample["commands"][rss_label]
                return command["parsed"]["fields_bytes"][name] if command["ok"] else None

            return getter

        hwm, rss = _series(selected, field("VmHWM")), _series(selected, field("VmRSS"))
    ready_points = [
        model.chunk_count[a]
        for a in model.chunk_count
        if model.outcome[a] == "ready" and model.chunk_count[a] is not None
    ]
    measured = sum(ready_points) if ready_points else None
    delta = (du[-1] - du[0]) if du else None
    per_point = delta / measured if delta is not None and measured else None
    ready_accessions = len(ready_points)
    per_accession = delta / ready_accessions if delta is not None and ready_accessions else None
    element = config["storage"]["vector_element_bytes"]
    vector_bytes = measured * dims * element if measured is not None else None
    return {
        "du_bytes": {
            "baseline": du[0] if du else None,
            "final": du[-1] if du else None,
            "peak": max(du) if du else None,
            "delta": delta,
        },
        "vhdx_bytes": {
            "baseline": vhdx[0] if vhdx else None,
            "final": vhdx[-1] if vhdx else None,
            "delta": (vhdx[-1] - vhdx[0]) if vhdx else None,
        },
        "rss_bytes": (
            None
            if rss_label is None
            else {
                "peak_hwm": max(hwm) if hwm else None,
                "peak_rss": max(rss) if rss else None,
                "samples": len(rss),
                "basis": "Qdrant server process (VmHWM = kernel-tracked peak resident set, VmRSS = "
                "sampled resident set) from in-window sampler records",
            }
        ),
        "tmp_peak_delta_bytes": (max(tmp) - tmp[0]) if tmp else None,
        "run_tree_peak_bytes": max(run_tree) if run_tree else None,
        "collection_points_final": points[-1] if points else None,
        "measured_points": measured,
        "measured_ready_accessions": ready_accessions,
        "bytes_per_point": per_point,
        "bytes_per_accession": per_accession,
        "vector_bytes_measured": vector_bytes,
        "non_vector_bytes_measured": (
            delta - vector_bytes if delta is not None and vector_bytes is not None else None
        ),
        "components_separable": False,
        "basis": "du -sb growth over the run window divided by points written; includes fixed per-collection "
        "overhead, so it overstates marginal bytes per point for small samples",
    }


# ---------------------------------------------------------------- forecast


def _scope_point(estimates: dict, variable: str, scope: str) -> float | None:
    return estimates[variable][scope]["point"]


def _forecast_scope(
    config: dict,
    estimates: dict,
    scope: str,
    accessions: int,
    rps: float,
    overhead_per_accession: float | None,
    fixed: float,
    dims: int,
    observed_concurrency: int,
) -> tuple[dict, dict]:
    phases = {p["name"]: p for p in config["phases"]}
    fetch_name = config["fetch_phase"]
    measured = {name: _scope_point(estimates, f"seconds_{name}", scope) for name in phases}
    requests = _scope_point(estimates, config["sec_request_metric"], scope)
    floor = None if requests is None else requests / rps
    fetch_measured = measured[fetch_name]
    effective = dict(measured)
    binding = None
    if fetch_measured is not None and floor is not None:
        binding = floor > fetch_measured
        effective[fetch_name] = max(fetch_measured, floor)
    elif floor is None:
        effective[fetch_name] = fetch_measured
    missing = [name for name, value in effective.items() if value is None]
    phases_sum = None if missing else math.fsum(effective.values())
    overhead = None if overhead_per_accession is None else overhead_per_accession * accessions
    total = None if phases_sum is None or overhead is None else phases_sum + overhead + fixed
    resources = {}
    for name in config["resource_groups"]:
        members = [effective[p["name"]] for p in phases.values() if p["resource"] == name]
        resources[name] = None if (not members or None in members) else math.fsum(members)
    known = {k: v for k, v in resources.items() if v is not None}
    complete = len(known) == len(resources)
    bottleneck = max(known, key=lambda k: (known[k], k)) if complete and known else None
    forecast = {
        "accessions": accessions,
        "fetch": {
            "measured_projection_seconds": fetch_measured,
            "projected_requests": requests,
            "requests_per_second": rps,
            "floor_seconds": floor,
            "floor_binding": binding,
            "effective_seconds": effective[fetch_name],
            "basis": "the SEC request budget is a hard floor on fetch time, whatever the measured fetch speed",
        },
        "serial": {
            "phase_seconds": effective,
            "missing_phases": missing,
            "phases_sum_seconds": phases_sum,
            "inter_attempt_overhead_seconds": overhead,
            "fixed_overhead_seconds": fixed,
            "total_seconds": total,
            "basis": "the measured runner executes one accession stage at a time; this is the sum it would take",
        },
        "overlapped": {
            "resource_seconds": resources,
            "bottleneck_resource": bottleneck,
            "lower_bound_seconds": known[bottleneck] if bottleneck else None,
            "basis": "perfect-overlap lower bound (maximum resource group); not what the measured runner does",
        },
        "concurrency": {
            "measured_accession_concurrency": config["measured_run"]["accession_concurrency"],
            "observed_max_concurrency": observed_concurrency,
            "measured_stage_overlap": config["measured_run"]["stage_overlap"],
            "description": config["measured_run"]["description"],
        },
    }
    storage_cfg = config["storage"]
    groups = {
        f"{g}_bytes": _scope_point(estimates, f"bytes_{g}", scope)
        for g in storage_cfg["artifact_groups"]
    }
    points = _scope_point(estimates, storage_cfg["points_variable"], scope)
    return forecast, {"groups": groups, "points": points, "dims": dims}


def _storage_projection(config: dict, qdrant: dict, parts: dict) -> dict:
    points = parts["points"]
    element = config["storage"]["vector_element_bytes"]
    per_point = qdrant["bytes_per_point"]
    qdrant_bytes = None if points is None or per_point is None else per_point * points
    vectors = None if points is None else points * parts["dims"] * element
    result = {
        "points": points,
        **parts["groups"],
        "qdrant_bytes": qdrant_bytes,
        "vector_bytes_computed": vectors,
        "qdrant_non_vector_bytes": (
            qdrant_bytes - vectors if qdrant_bytes is not None and vectors is not None else None
        ),
    }
    components = [*parts["groups"].values(), qdrant_bytes]
    result["total_bytes"] = None if None in components else math.fsum(components)
    return result


# ---------------------------------------------------------------- the build


def _read_design(config: dict, workspace: Workspace) -> dict:
    design = config["design"]
    sample = workspace.json("design_sample", design["sample"])
    selection = workspace.json("design_selection", design["selection"])
    manifest = workspace.jsonl("runner_manifest", design["runner_manifest"])
    sec_access = workspace.json("sec_access", design["sec_access"])
    parsing = workspace.json("parsing_config", design["parsing_config"])
    chunking = workspace.json("chunking_config", design["chunking_config"])
    parser_hash = None
    if design.get("parser_module"):
        parser_hash = hashlib.sha256(
            workspace.read("parser_module", design["parser_module"])
        ).hexdigest()
    documents_by_form = {form: list(docs) for form, docs in selection["documents_by_form"].items()}
    by_accession = {
        doc["accession"]: {**doc, "form": form}
        for form, docs in documents_by_form.items()
        for doc in docs
    }
    return {
        "sample": sample,
        "selection": selection,
        "manifest": manifest,
        "sec_access": sec_access,
        "parsing": parsing,
        "chunking": chunking,
        "parser_hash": parser_hash,
        "frame": dict(sample["eligible_frame_by_form"]),
        "documents_by_form": documents_by_form,
        "by_accession": by_accession,
    }


def _population(config: dict, design: dict) -> dict:
    sample, inputs = design["sample"], config["population"]
    frame = design["frame"]
    full = sample["full_population_form_counts"]
    excluded = {form: full[form] - frame[form] for form in frame}
    return {
        "historical_index_rows": inputs["historical_index_rows"],
        "unique_accessions": inputs["unique_accessions"],
        "registrant_alias_rows": inputs["registrant_alias_rows"],
        "eligible_frame_by_form": frame,
        "eligible_frame_total": sum(frame.values()),
        "excluded_from_frame": sum(excluded.values()),
        "excluded_by_form": excluded,
        "full_population_form_counts": full,
        "supplemental_documents": dict(inputs["supplemental_documents"]),
        "row_based": {
            "rows": inputs["historical_index_rows"],
            "alias_rows": inputs["registrant_alias_rows"],
            "alias_incremental_cost": "unknown",
            "note": "rows = unique accessions + registrant alias rows; costs are projected per unique "
            "accession and never multiplied by the row count",
        },
    }


def _design_checks(config: dict, design: dict, population: dict) -> dict:
    sample = design["sample"]
    sec_rps = design["sec_access"]["requests_per_second"]
    weights = {
        form: math.fsum(d["inclusion_weight"] for d in docs)
        for form, docs in design["documents_by_form"].items()
    }
    manifest_forms = {row["accession"]: row["form"] for row in design["manifest"]}
    inputs = config["population"]
    checks = {
        "weights_sum_equals_frame": {
            "passed": all(
                math.isclose(weights.get(f, 0.0), n, rel_tol=1e-9)
                for f, n in design["frame"].items()
            ),
            "detail": {"weight_sum_by_form": weights, "frame": design["frame"]},
        },
        "selection_forms_match_manifest": {
            "passed": all(
                manifest_forms.get(a) == d["form"] for a, d in design["by_accession"].items()
            ),
            "detail": None,
        },
        "population_accounting_consistent": {
            "passed": (
                inputs["historical_index_rows"] - inputs["registrant_alias_rows"]
                == inputs["unique_accessions"]
                == sample["population_unique_accessions"]
                == sum(sample["full_population_form_counts"].values())
                == population["eligible_frame_total"]
                + len(sample["excluded_quality_sample_accessions"])
            ),
            "detail": {
                "rows": inputs["historical_index_rows"],
                "alias_rows": inputs["registrant_alias_rows"],
                "unique": inputs["unique_accessions"],
            },
        },
        "sec_rate_within_policy": {
            "passed": 0 < sec_rps <= design["sec_access"]["policy_max_requests_per_second"],
            "detail": {
                "requests_per_second": sec_rps,
                "policy_max": design["sec_access"]["policy_max_requests_per_second"],
            },
        },
    }
    return checks


def design_checks(config: dict, *, base_dir: str | Path) -> dict:
    """Consistency checks over the frozen design inputs alone (no measurement data needed)."""
    workspace = Workspace(Path(base_dir).resolve(), config["excluded_attempts"])
    design = _read_design(config, workspace)
    population = _population(config, design)
    return {
        "population": population,
        "checks": _design_checks(config, design, population),
        "weights_by_form": {
            f: math.fsum(d["inclusion_weight"] for d in docs)
            for f, docs in design["documents_by_form"].items()
        },
    }


def _model_checks(config: dict, models: dict, hosts: dict) -> dict:
    checks = {
        "all_table_accessions_selected": {
            "passed": True,
            "detail": "an unselected accession is a hard error",
        }
    }
    concurrency = {name: data["runs"]["observed_max_concurrency"] for name, data in models.items()}
    expected = config["measured_run"]["accession_concurrency"]
    checks["observed_concurrency_matches_run"] = {
        "passed": all(v == expected for v in concurrency.values()),
        "detail": {"expected": expected, "observed": concurrency},
    }
    comparable = {
        name: (
            data["storage"]["qdrant"]["collection_points_final"],
            data["storage"]["qdrant"]["measured_points"],
        )
        for name, data in models.items()
    }
    checks["qdrant_points_match_ready_points"] = {
        "passed": all(
            final is not None and final == measured for final, measured in comparable.values()
        ),
        "detail": {"collection_points_final_vs_ready_points": comparable},
    }
    names = {name: (host or {}).get("hostname") for name, host in hosts.items()}
    checks["machine_identical_across_models"] = {
        "passed": len(set(names.values())) <= 1,
        "detail": names,
    }
    return checks


def _variable_stats(config: dict, data: ModelData) -> dict:
    stats = config["statistics"]
    labels = list(data.variables)
    result = {}
    for variable in data.variable_names:
        pairs = [
            (data.variables[a][variable], a)
            for a in labels
            if data.variables[a][variable] is not None
        ]
        result[variable] = distribution(
            [v for v, _ in pairs],
            [a for _, a in pairs],
            percentiles=stats["percentiles"],
            tail_count=stats["tail_count"],
        )
    return result


def _throughputs(config: dict, data: ModelData) -> dict:
    stats = config["statistics"]
    result = {}
    for item in config["throughputs"]:
        pairs = []
        for accession, values in data.variables.items():
            num, den = values[item["numerator"]], values[item["denominator"]]
            if num is not None and den is not None and den > 0:
                pairs.append((accession, num, den))
        pooled_den = math.fsum(den for _, _, den in pairs)
        pooled = (
            item["scale"] * math.fsum(n for _, n, _ in pairs) / pooled_den
            if pairs and pooled_den > 0
            else None
        )
        result[item["name"]] = {
            "unit": item["unit"],
            "numerator": item["numerator"],
            "denominator": item["denominator"],
            "scale": item["scale"],
            "per_accession": distribution(
                [item["scale"] * n / d for _, n, d in pairs],
                [a for a, _, _ in pairs],
                percentiles=stats["percentiles"],
                tail_count=stats["tail_count"],
            ),
            "pooled": pooled,
            "pooled_n": len(pairs),
        }
    return result


def _phase_table(config: dict, rows: list[dict]) -> dict:
    def seconds(selection: list[dict], results: tuple[str, ...]) -> float:
        return math.fsum(
            r["duration_seconds"]
            for r in selection
            if r["result"] in results and r["duration_seconds"] is not None
        )

    table = {}
    for phase in config["phases"]:
        stage_rows = [r for r in rows if r["stage"] == phase["stage"]]
        table[phase["name"]] = {
            "stage": phase["stage"],
            "resource": phase["resource"],
            "attempts": len(stage_rows),
            "ok_attempts": sum(1 for r in stage_rows if r["result"] == "ok"),
            "failed_attempts": sum(1 for r in stage_rows if r["result"] in ("retry", "terminal")),
            "interrupted_attempts": sum(1 for r in stage_rows if r["result"] == "interrupted"),
            "seconds_ok": seconds(stage_rows, ("ok",)),
            "seconds_failed": seconds(stage_rows, ("retry", "terminal")),
            "backoff_seconds": math.fsum(
                r["backoff_seconds"] for r in stage_rows if r["backoff_seconds"] is not None
            ),
            "accessions_observed": len({r["accession"] for r in stage_rows}),
        }
    return table


def _reliability(config: dict, data: ModelData, design: dict) -> dict:
    rows = data.table["rows"]
    status_counts: Counter = Counter()
    http = {
        "requests": 0,
        "retries": 0,
        "redirects": 0,
        "transport_errors": 0,
        "retry_after_headers": 0,
        "first_request_wait_seconds": 0.0,
        "inter_request_gap_seconds": 0.0,
    }
    for row in (r for r in rows if r["stage"] == config["reliability"]["http_stage"]):
        block = _extract(row["metrics"], config["reliability"]["http_path"])
        if not isinstance(block, dict):
            continue
        for key in ("requests", "retries", "redirects", "transport_errors"):
            http[key] += _number_or_none(block.get(key)) or 0
        for key in ("first_request_wait_seconds", "inter_request_gap_seconds"):
            http[key] += _number_or_none(block.get(key)) or 0.0
        http["retry_after_headers"] += len(block.get("retry_after_headers") or [])
        status_counts.update(block.get("status_counts") or {})
    http["status_counts"] = dict(sorted(status_counts.items()))
    http["status_429"] = status_counts.get("429", 0)
    accessions = list(data.variables)
    return {
        "attempts": {
            "total": len(rows),
            "by_result": {k: sum(1 for r in rows if r["result"] == k) for k in RESULTS},
        },
        "by_error_category": dict(
            sorted(Counter(r["error_category"] for r in rows if r["error_category"]).items())
        ),
        "by_error_class": dict(
            sorted(Counter(r["error_class"] for r in rows if r["error_class"]).items())
        ),
        "http": http,
        "backoff_seconds": math.fsum(
            r["backoff_seconds"] for r in rows if r["backoff_seconds"] is not None
        ),
        "failed_accessions": [
            {
                "accession": a,
                "form": design["by_accession"][a]["form"],
                "outcome": data.outcome[a],
                "reason": data.reason[a],
            }
            for a in accessions
            if data.outcome[a] in ("failed", "unavailable")
        ],
        "unresolved_accessions": [
            a for a in accessions if data.outcome[a] in ("unresolved", "not_run")
        ],
    }


def _runs(data: ModelData, resources: dict) -> tuple[dict, float | None, float]:
    """Run accounting plus the per-accession inter-attempt overhead and the fixed one-time seconds."""
    sessions, rows = data.table["sessions"], data.table["rows"]
    finished = [s for s in sessions if s.get("ended_wall") is not None]
    wall = (
        math.fsum(s["ended_wall"] - s["started_wall"] for s in finished)
        if len(finished) == len(sessions)
        else None
    )
    attempt_seconds = math.fsum(
        r["duration_seconds"] for r in rows if r["duration_seconds"] is not None
    )
    observed = sum(1 for accession_rows in data.rows.values() if accession_rows)
    overhead = None if wall is None else wall - attempt_seconds
    per_accession = None if overhead is None or not observed else overhead / observed
    fixed = math.fsum(
        _number_or_none(s["info"].get(key)) or 0.0
        for s in sessions
        for key in ("assemble_seconds", "store_init_seconds")
    )
    launch = None
    if data.launch is not None:
        launch = {
            k: data.launch.get(k)
            for k in (
                "classification",
                "exit_code",
                "wall_seconds",
                "start_utc",
                "end_utc",
                "timed_out",
                "budget_expired",
            )
        }
    packages = {
        e["package"]: {"version": e.get("version"), "import_seconds": e.get("import_seconds")}
        for e in data.stdout_events
        if e.get("event") == "after_package_import"
    }
    summary = {
        "sessions": len(sessions),
        "session_wall_seconds": wall,
        "attempt_seconds": attempt_seconds,
        "inter_attempt_overhead_seconds": overhead,
        "fixed_overhead_seconds": fixed,
        "observed_max_concurrency": _max_concurrency(rows),
        "window_source": resources["samples"]["source"],
        "launch": launch,
        "runtime": {"packages": packages},
    }
    return summary, per_accession, fixed


def _forecasts(
    config: dict,
    data: ModelData,
    estimates: dict,
    population: dict,
    qdrant: dict,
    dims: int,
    rps: float,
    per_accession_overhead: float | None,
    fixed: float,
) -> tuple[dict, dict]:
    forecast, projected = {}, {}
    scopes = {
        "eligible_frame": population["eligible_frame_total"],
        "unique_population": population["unique_accessions"],
    }
    observed = _max_concurrency(data.table["rows"])
    for scope, count in scopes.items():
        forecast[scope], parts = _forecast_scope(
            config, estimates, scope, count, rps, per_accession_overhead, fixed, dims, observed
        )
        projected[scope] = _storage_projection(config, qdrant, parts)
    frame_total = estimates["seconds_total"]["eligible_frame"]
    forecast["eligible_frame"]["uncertainty"] = {
        "variable": "seconds_total",
        "interval": frame_total["interval"],
        "estimable_forms_subtotal": frame_total["estimable_forms_subtotal"],
        "covers": config["interval_statements"]["covers"],
        "does_not_cover": config["interval_statements"]["does_not_cover"],
        "scope_note": "the interval is for the stratified sum of phase seconds; it excludes the SEC-floor "
        "adjustment, the inter-attempt overhead and the fixed model-load seconds",
    }
    forecast["unique_population"]["uncertainty"] = {
        "variable": "seconds_total",
        "interval": None,
        "scope_note": "assumption-based extrapolation of the excluded accessions; no interval is attached",
    }
    means = [
        "seconds_total",
        *[f"seconds_{p['name']}" for p in config["phases"]],
        config["storage"]["points_variable"],
        *[f"bytes_{g}" for g in config["storage"]["artifact_groups"]],
    ]
    forecast["per_form_means"] = {
        form: {v: estimates[v]["by_form"][form]["mean"] for v in means}
        for form in population["eligible_frame_by_form"]
    }
    supplemental = config["population"]["supplemental_documents"]
    forecast["supplements"] = {
        "status": supplemental["status"],
        "count": supplemental["count"],
        "estimate": None,
        "reason": supplemental["reason"],
        "scenario_arithmetic": "multiply per_form_means by a stated number of additional documents; "
        "the result is conditional on that input and is not a supplement estimate",
    }
    return forecast, projected


def _build_model(
    config: dict,
    spec: dict,
    design: dict,
    population: dict,
    estimator: Estimator,
    workspace: Workspace,
    rps: float,
) -> tuple[dict, dict | None, dict | None, dict | None]:
    data = ModelData(config, spec, design, workspace)
    dims = data.embedding["dimensions"]
    estimates = {variable: estimator.estimate(data, variable) for variable in data.variable_names}
    resources, selected = _resources(data, config)
    qdrant = _qdrant(data, config, selected, dims)
    runs, per_accession_overhead, fixed = _runs(data, resources)
    reliability = _reliability(config, data, design)
    forecast, projected = _forecasts(
        config, data, estimates, population, qdrant, dims, rps, per_accession_overhead, fixed
    )
    counts = Counter(data.outcome.values())
    weighted = {
        form: {
            o: math.fsum(d["inclusion_weight"] for d in docs if data.outcome[d["accession"]] == o)
            for o in OUTCOMES
        }
        for form, docs in design["documents_by_form"].items()
    }
    gpu_device = None
    if selected:
        try:
            gpu_device = selected[0]["gpu"]["devices"][config["resources"]["gpu_device_index"]]
        except (KeyError, IndexError):
            gpu_device = None
    section = {
        "identity": {
            "model_id": data.embedding.get("model_id"),
            "revision": data.embedding.get("revision"),
            "dimensions": dims,
            "precision": data.embedding.get("precision"),
            "batch_size": data.embedding.get("batch_size"),
            "device": data.embedding.get("device"),
            "encoding_version": data.embedding.get("encoding_version"),
            "token_counter": spec["token_counter"],
            "collection": data.table.get("collection"),
            "index_fingerprint": data.table.get("index_fingerprint"),
        },
        "runs": runs,
        "outcomes": {
            "counts": {o: counts.get(o, 0) for o in OUTCOMES},
            "weighted_by_form": weighted,
            "failed_accessions": reliability["failed_accessions"],
        },
        "phases": _phase_table(config, data.table["rows"]),
        "statistics": {
            "variables": _variable_stats(config, data),
            "throughputs": _throughputs(config, data),
        },
        "estimates": estimates,
        "reliability": reliability,
        "resources": resources,
        "storage": {"qdrant": qdrant, "projected": projected},
        "forecast": forecast,
        "assumptions_used": [a["id"] for a in config["assumptions"]],
    }
    header = data.sample_header
    return section, (header or {}).get("host"), gpu_device, header


def _sample_section(design: dict) -> dict:
    sample = design["sample"]
    forms = design["documents_by_form"]
    return {
        "sample_seed": sample.get("seed"),
        "selection_seed": design["selection"].get("selection_seed"),
        "selection_method": sample.get("selection_method"),
        "candidate_index_allocation_by_form": sample.get("candidate_index_allocation_by_form"),
        "second_stage_allocation_by_form": sample.get("second_stage_allocation_by_form"),
        "documents": [
            {
                "accession": doc["accession"],
                "form": form,
                "inclusion_weight": doc["inclusion_weight"],
                "size_stratum": doc.get("size_stratum"),
                "index_reported_bytes": doc.get("index_reported_bytes"),
            }
            for form, docs in forms.items()
            for doc in docs
        ],
        "selected_by_form": {f: len(d) for f, d in forms.items()},
        "weight_sum_by_form": {
            f: math.fsum(x["inclusion_weight"] for x in d) for f, d in forms.items()
        },
    }


def build_report(config: dict, *, config_path: str | Path, base_dir: str | Path) -> dict:
    workspace = Workspace(Path(base_dir).resolve(), config["excluded_attempts"])
    design = _read_design(config, workspace)
    contract = workspace.json("contract", config["contract"]["path"])
    if contract.get("contract_name") != config["contract"]["name"]:
        _fail(
            "contract_mismatch", "the contract file name differs from the configured contract name"
        )
    population = _population(config, design)
    estimator = Estimator(config, design, population)
    rps = design["sec_access"]["requests_per_second"]
    models: dict[str, dict] = {}
    hosts: dict[str, dict | None] = {}
    gpus: dict[str, dict | None] = {}
    headers: dict[str, dict | None] = {}
    for spec in config["models"]:
        name = spec["name"]
        models[name], hosts[name], gpus[name], headers[name] = _build_model(
            config, spec, design, population, estimator, workspace, rps
        )
    checks = {**_design_checks(config, design, population), **_model_checks(config, models, hosts)}
    first = config["models"][0]["name"]
    host, gpu = hosts[first] or {}, gpus[first] or {}
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "capacity_report",
        "report_name": config["report_name"],
        "contract": {"name": contract["contract_name"], "path": config["contract"]["path"]},
        "config": {
            "path": str(config_path).replace("\\", "/"),
            "sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        },
        "inputs": workspace.inputs,
        "excluded_attempts": [
            {
                "path": entry["path"],
                "reason": entry["reason"],
                "exists": path.exists(),
                "read": False,
            }
            for entry, path in workspace.excluded
        ],
        "population": population,
        "sample": _sample_section(design),
        "machine": {
            "hostname": host.get("hostname"),
            "platform": host.get("platform"),
            "cpu_count": host.get("cpu_count"),
            "ram_total_bytes": host.get("total_ram_bytes"),
            "gpu": {
                "name": gpu.get("name"),
                "driver_version": gpu.get("driver_version"),
                "memory_total_mib": gpu.get("memory_total_mib"),
            },
            "sampler_profile": (headers[first] or {}).get("profile_name"),
        },
        "versions": {
            "parser_version": design["parsing"].get("parser_version"),
            "chunker_version": design["chunking"].get("chunker_version"),
            "token_limits": design["chunking"].get("token_limits"),
            "parser_module_sha256": design["parser_hash"],
        },
        "models": models,
        "assumptions": config["assumptions"],
        "interval_statements": config["interval_statements"],
        "limitations": config["limitations"],
        "checks": checks,
    }


# --------------------------------------------------------------------- CLI


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sec_rag.bulk.capacity_report")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--template", type=Path)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        base_dir = args.base_dir if args.base_dir is not None else args.config.resolve().parent
        report = build_report(config, config_path=args.config, base_dir=base_dir)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        markdown = None
        if args.output_md is not None:
            from sec_rag.bulk.capacity_report_render import render_markdown

            template_path = args.template or Path(base_dir) / config["output"]["markdown_template"]
            try:
                template = json.loads(Path(template_path).read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise CapacityReportError(
                    "unreadable_template", f"cannot load template {template_path}: {error}"
                ) from error
            markdown = render_markdown(template, report)
        _atomic_write(args.output_json, text)
        if markdown is not None:
            _atomic_write(args.output_md, markdown)
        return 0
    except CapacityReportError as error:
        failure = {"code": error.code, "error": str(error), "details": error.details}
    except Exception as error:
        failure = {
            "code": "unexpected_error",
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
    print(ERROR_PREFIX + json.dumps(failure, sort_keys=True), file=sys.stderr, flush=True)
    return ERROR_EXIT


if __name__ == "__main__":
    # Re-enter through the package module so the renderer raises the very same exception class.
    from sec_rag.bulk.capacity_report import main as _package_main

    raise SystemExit(_package_main())
