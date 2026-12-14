"""Replicate-aware capacity report builder (v2) for the pilot bulk-indexing measurement.

v2 builds on the unchanged v1 estimator in ``sec_rag.bulk.capacity_report`` (same statistics,
bootstrap, forecast and storage arithmetic, same raw-input guards) and adds:

* replicates: each model lists several measurement run roots with a role; every replicate gets its
  own full section, a replicate that has no data yet is reported as ``missing_input`` (never
  silently dropped), a spread comparison against the reference replicate is computed from the raw
  numbers, and a headline forecast is chosen by configured order among the valid replicates;
* storage validity: a Qdrant storage reading is marked invalid, and excluded from the storage
  totals, when it was not sampled, when it is constant over the whole run while the collection point
  count changed (a stale storage path), or when it did not grow although points were written;
* foreign load: the sampler's per-sample foreign-process snapshots and per-process GPU rows are
  summarised per replicate; per-process VRAM is only reported when the driver reported it.

Every constant (roles, headline order, validity rules, thresholds, texts) comes from the JSON
configuration; this module holds only the logic and the output protocol. Same inputs and
configuration always produce byte-identical output.

Usage:
    python -m sec_rag.bulk.capacity_report_v2 --config CONFIG [--base-dir DIR]
        --output-json REPORT.json [--output-md REPORT.md] [--template TEMPLATE.json]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import traceback
from collections import Counter
from pathlib import Path

from sec_rag.bulk.capacity_report import (
    OUTCOMES,
    CapacityReportError,
    Estimator,
    ModelData,
    Workspace,
    _atomic_write,
    _design_checks,
    _fail,
    _forecasts,
    _listed,
    _max_concurrency,
    _need,
    _number,
    _number_or_none,
    _phase_table,
    _population,
    _qdrant,
    _read_design,
    _reliability,
    _resources,
    _runs,
    _sample_section,
    _text,
    _throughputs,
    _variable_stats,
    validate_config,
)

ERROR_PREFIX = "CAPACITY_REPORT_ERROR="
WARNING_PREFIX = "CAPACITY_REPORT_WARNING="
ERROR_EXIT = 4
SCHEMA_VERSION = 2
BASES = ("apparent", "allocated")
FOREIGN_SAMPLE_KEY = "foreign_load"  # sampler v2 sample field name (output protocol)
REQUIRED_FLAGS = (
    "missing_input",
    "qdrant_storage_invalid",
    "foreign_load_present",
    "foreign_load_not_observed",
    "known_confounders",
    "confounder_notes_missing",
    "not_all_accessions_ready",
)


# ------------------------------------------------------------------ config


def _v1_view(config: dict) -> dict:
    """The part of a v2 configuration that the unchanged v1 validator understands."""
    view = {
        key: value
        for key, value in config.items()
        if key not in ("replicates", "foreign_load", "flags")
    }
    view["schema_version"] = 1
    view["models"] = [
        {
            "name": f"{model['name']}|{replicate['role']}",
            "embedding_config": model["embedding_config"],
            "token_counter": model["token_counter"],
            "run_root": replicate["run_root"],
            "inputs": replicate["inputs"],
        }
        for model in config["models"]
        for replicate in model["replicates"]
    ]
    qdrant = {
        key: value
        for key, value in config["storage"]["qdrant"].items()
        if key not in ("allocated_command", "projection_basis", "validity")
    }
    view["storage"] = {**config["storage"], "qdrant": qdrant}
    return view


def validate_config_v2(config: object) -> dict:
    if not isinstance(config, dict):
        _fail("invalid_config", "config must be an object", field="config")
    if config.get("schema_version") != SCHEMA_VERSION:
        _fail("invalid_config", "unsupported report configuration schema", field="schema_version")
    for key in ("replicates", "foreign_load", "flags"):
        if key not in config:
            _fail("invalid_config", f"config.{key} is required", field=key)
    models = _listed(config, "models", "config")
    for model in models:
        _need(model, {"name", "embedding_config", "token_counter", "replicates"}, "models[]")
        roles = []
        for replicate in _listed(model, "replicates", "models[]"):
            _need(
                replicate,
                {"role", "label", "run_root", "inputs"},
                "models[].replicates[]",
                {"confounder_notes"},
            )
            _need(
                replicate["inputs"],
                {"stage_table"},
                "models[].replicates[].inputs",
                {"launch_record", "host_samples"},
            )
            roles.append(_text(replicate, "role", "models[].replicates[]"))
            _text(replicate, "label", "models[].replicates[]")
            if "confounder_notes" in replicate:
                notes = _need(
                    replicate["confounder_notes"],
                    {"path", "confounders"},
                    "models[].replicates[].confounder_notes",
                )
                _text(notes, "path", "confounder_notes")
                for item in _listed(notes, "confounders", "confounder_notes"):
                    _need(item, {"id", "text"}, "confounder_notes.confounders[]")
        if len(set(roles)) != len(roles):
            _fail("invalid_config", f"replicate roles of {model['name']} must be unique")
    policy = _need(
        config["replicates"],
        {"reference_role", "headline_order", "invalidating_flags", "spread"},
        "replicates",
    )
    _need(policy["spread"], {"variables", "statement"}, "replicates.spread")
    role_sets = [{r["role"] for r in model["replicates"]} for model in models]
    named = {policy["reference_role"], *policy["headline_order"]}
    if any(not named <= roles for roles in role_sets):
        _fail("invalid_config", "reference_role and headline_order must name every model's roles")
    _need(
        config["foreign_load"],
        {
            "flag_process_working_set_bytes",
            "flag_process_cpu_seconds_growth",
            "infrastructure_process_names",
            "top_contributors",
            "gpu_apps_command",
            "vram_observable_statement",
            "vram_unobservable_statement",
            "contributor_scope_note",
        },
        "foreign_load",
    )
    _number(config["foreign_load"], "flag_process_working_set_bytes", "foreign_load")
    _number(config["foreign_load"], "flag_process_cpu_seconds_growth", "foreign_load")
    if not isinstance(config["foreign_load"]["infrastructure_process_names"], list):
        _fail("invalid_config", "foreign_load.infrastructure_process_names must be a list")
    _number(config["foreign_load"], "top_contributors", "foreign_load", integer=True)
    flags = config["flags"]
    if not isinstance(flags, dict) or not set(REQUIRED_FLAGS) <= set(flags):
        _fail("invalid_config", f"flags must define {list(REQUIRED_FLAGS)}", field="flags")
    unknown = sorted(set(policy["invalidating_flags"]) - set(flags))
    if unknown:
        _fail("invalid_config", f"invalidating_flags are not defined flags: {unknown}")
    qdrant = config["storage"]["qdrant"]
    basis = qdrant.get("projection_basis")
    if basis not in BASES:
        _fail("invalid_config", f"storage.qdrant.projection_basis must be one of {BASES}")
    if not qdrant.get("allocated_command") and basis == "allocated":
        _fail("invalid_config", "projection_basis allocated needs storage.qdrant.allocated_command")
    validity = _need(
        qdrant.get("validity"),
        {"min_ok_samples", "constant_while_points_changed", "require_positive_growth"},
        "storage.qdrant.validity",
    )
    _number(validity, "min_ok_samples", "storage.qdrant.validity", integer=True)
    validate_config(_v1_view(config))
    return config


def load_config_v2(path: str | Path) -> dict:
    try:
        config = json.loads(Path(path).read_bytes().decode("utf-8"))
    except (OSError, ValueError) as error:
        raise CapacityReportError(
            "unreadable_config", f"cannot load configuration {path}: {error}"
        ) from error
    return validate_config_v2(config)


# ----------------------------------------------------------- qdrant validity


def _du_series(selected: list[dict], label: str) -> tuple[list[float], int, int]:
    """Successful du totals in window order, the number of samples that carried the command, failures."""
    totals, carried, failed = [], 0, 0
    for sample in selected:
        entry = sample.get("commands", {}).get(label)
        if entry is None:
            continue
        carried += 1
        parsed = entry.get("parsed") if entry.get("ok") else None
        number = _number_or_none((parsed or {}).get("total_bytes"))
        if number is None:
            failed += 1
        else:
            totals.append(number)
    return totals, carried, failed


def _points_series(selected: list[dict], cfg: dict) -> list[float]:
    values = []
    for sample in selected:
        entry = sample.get("http", {}).get(cfg["collection_http"])
        found = ((entry or {}).get("values") or {}).get(cfg["points_value"])
        number = _number_or_none(found)
        if number is not None:
            values.append(number)
    return values


def qdrant_validity(selected: list[dict], cfg: dict, label: str) -> dict:
    """Is the du reading ``label`` usable? Reasons are codes; details are the raw evidence."""
    rules = cfg["validity"]
    totals, carried, failed = _du_series(selected, label)
    points = _points_series(selected, cfg)
    reasons = []
    if not totals:
        reasons.append("no_samples")
    elif len(totals) < rules["min_ok_samples"]:
        reasons.append("too_few_samples")
    else:
        changed = len(set(points)) > 1
        if rules["constant_while_points_changed"] and changed and len(set(totals)) == 1:
            reasons.append("constant_while_points_changed")
        elif rules["require_positive_growth"] and changed and totals[-1] - totals[0] <= 0:
            reasons.append("non_positive_growth")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "command": label,
        "details": {
            "samples_with_command": carried,
            "ok_samples": len(totals),
            "failed_samples": failed,
            "distinct_totals": len(set(totals)),
            "first_total_bytes": totals[0] if totals else None,
            "last_total_bytes": totals[-1] if totals else None,
            "points_first": points[0] if points else None,
            "points_last": points[-1] if points else None,
            "points_distinct": len(set(points)),
        },
    }


_MASKED = ("bytes_per_point", "bytes_per_accession", "non_vector_bytes_measured")


def _mask_invalid(view: dict, validity: dict) -> dict:
    """An invalid reading keeps its raw numbers under ``raw_unvalidated`` and reports none of them."""
    if validity["valid"]:
        return {**view, "valid": True, "reasons": []}
    masked = dict(view)
    masked["raw_unvalidated"] = {
        "du_bytes": view["du_bytes"],
        **{key: view[key] for key in _MASKED},
    }
    masked["du_bytes"] = dict.fromkeys(view["du_bytes"])
    for key in _MASKED:
        masked[key] = None
    masked["valid"] = False
    masked["reasons"] = list(validity["reasons"])
    return masked


def _qdrant_v2(data: ModelData, config: dict, selected: list[dict], dims: int) -> dict:
    cfg = config["storage"]["qdrant"]
    views = {"apparent": (cfg["du_command"], _qdrant(data, config, selected, dims))}
    if cfg.get("allocated_command"):
        alloc_config = copy.deepcopy(config)
        alloc_config["storage"]["qdrant"]["du_command"] = cfg["allocated_command"]
        views["allocated"] = (
            cfg["allocated_command"],
            _qdrant(data, alloc_config, selected, dims),
        )
    validity, masked = {}, {}
    for name, (label, view) in views.items():
        validity[name] = qdrant_validity(selected, cfg, label)
        masked[name] = _mask_invalid(view, validity[name])
    primary = masked[cfg["projection_basis"]]
    window_hwm = _first_rss_field(selected, cfg.get("rss_command"), "VmHWM")
    window_rss = _first_rss_field(selected, cfg.get("rss_command"), "VmRSS")
    result = dict(primary)
    if result.get("rss_bytes") is not None:
        result["rss_bytes"] = {
            **result["rss_bytes"],
            "window_start_hwm": window_hwm,
            "window_start_rss": window_rss,
        }
    result["projection_basis"] = cfg["projection_basis"]
    result["validity"] = validity
    result["apparent"] = _basis_view(masked["apparent"])
    result["allocated"] = _basis_view(masked["allocated"]) if "allocated" in masked else None
    return result


def _first_rss_field(selected: list[dict], label: str | None, name: str) -> float | None:
    if label is None:
        return None
    for sample in selected:
        entry = sample.get("commands", {}).get(label)
        if entry and entry.get("ok"):
            return _number_or_none(entry["parsed"]["fields_bytes"].get(name))
    return None


def _basis_view(view: dict) -> dict:
    return {
        "valid": view["valid"],
        "reasons": view["reasons"],
        "du_bytes": view["du_bytes"],
        "bytes_per_point": view["bytes_per_point"],
        "bytes_per_accession": view["bytes_per_accession"],
    }


def _projection_totals(config: dict, projected: dict, qdrant: dict) -> None:
    names = [f"{group}_bytes" for group in config["storage"]["artifact_groups"]]
    for parts in projected.values():
        others = [parts[name] for name in names]
        parts["total_excluding_qdrant_bytes"] = None if None in others else math.fsum(others)
        parts["qdrant_included"] = parts["total_bytes"] is not None
        parts["qdrant_valid"] = qdrant["valid"]


# ------------------------------------------------------------------ replicate


def _replicate_spec(model: dict, replicate: dict) -> dict:
    return {
        "name": model["name"],
        "embedding_config": model["embedding_config"],
        "token_counter": model["token_counter"],
        "run_root": replicate["run_root"],
        "inputs": replicate["inputs"],
    }


def _missing_configured_inputs(workspace: Workspace, replicate: dict) -> list[str]:
    paths = [
        replicate["inputs"][key]
        for key in ("stage_table", "launch_record", "host_samples")
        if replicate["inputs"].get(key)
    ]
    return [path for path in paths if not workspace.resolve(path).is_file()]


def _flag(config: dict, flag_id: str, **detail: object) -> dict:
    return {"id": flag_id, "text": config["flags"][flag_id], "detail": detail or None}


def _unavailable(config: dict, replicate: dict, missing: list[str], reason: str) -> dict:
    return {
        "status": "missing_input",
        "role": replicate["role"],
        "label": replicate["label"],
        "run_root": replicate["run_root"],
        "missing": [path.replace("\\", "/") for path in missing],
        "reason": reason,
        "flags": [_flag(config, "missing_input", missing=missing)],
        "valid_for_headline": False,
        "headline_blockers": ["missing_input"],
    }


def _machine(header: dict | None, gpu_device: dict | None) -> dict:
    host = (header or {}).get("host") or {}
    gpu = gpu_device or {}
    return {
        "hostname": host.get("hostname"),
        "platform": host.get("platform"),
        "cpu_count": host.get("cpu_count"),
        "ram_total_bytes": host.get("total_ram_bytes"),
        "gpu": {
            "name": gpu.get("name"),
            "driver_version": gpu.get("driver_version"),
            "memory_total_mib": gpu.get("memory_total_mib"),
        },
        "sampler_profile": (header or {}).get("profile_name"),
    }


def _build_replicate(
    config: dict,
    model: dict,
    replicate: dict,
    design: dict,
    population: dict,
    estimator: Estimator,
    workspace: Workspace,
    rps: float,
) -> dict:
    spec = _replicate_spec(model, replicate)
    missing = _missing_configured_inputs(workspace, replicate)
    if missing:
        return _unavailable(config, replicate, missing, f"configured input not found: {missing[0]}")
    try:
        data = ModelData(config, spec, design, workspace)
    except CapacityReportError as error:
        if error.code != "missing_input":
            raise
        return _unavailable(config, replicate, [], str(error))
    dims = data.embedding["dimensions"]
    estimates = {variable: estimator.estimate(data, variable) for variable in data.variable_names}
    resources, selected = _resources(data, config)
    qdrant = _qdrant_v2(data, config, selected, dims)
    runs, per_accession_overhead, fixed = _runs(data, resources)
    reliability = _reliability(config, data, design)
    forecast, projected = _forecasts(
        config, data, estimates, population, qdrant, dims, rps, per_accession_overhead, fixed
    )
    _projection_totals(config, projected, qdrant)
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
        "status": "ok",
        "role": replicate["role"],
        "label": replicate["label"],
        "run_root": replicate["run_root"],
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
        "machine": _machine(data.sample_header, gpu_device),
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
        "observed_max_concurrency": _max_concurrency(data.table["rows"]),
    }
    section["foreign_load"] = foreign_load_summary(selected, config["foreign_load"])
    section["gpu_processes"] = gpu_process_summary(selected, config["foreign_load"])
    notes = _confounder_notes(config, workspace, model, replicate)
    section["confounder_notes"] = notes
    section["flags"] = _flags(config, section, notes, counts, design)
    blockers = [
        f["id"] for f in section["flags"] if f["id"] in config["replicates"]["invalidating_flags"]
    ]
    section["valid_for_headline"] = not blockers
    section["headline_blockers"] = blockers
    return section


# ------------------------------------------------------------- foreign load


def foreign_load_summary(selected: list[dict], policy: dict) -> dict:
    """Aggregate the in-window foreign-load snapshots of the sampler (nothing is guessed)."""
    snapshots = [
        (sample["utc"], sample[FOREIGN_SAMPLE_KEY])
        for sample in selected
        if isinstance(sample.get(FOREIGN_SAMPLE_KEY), dict)
    ]
    summary = {
        "observed": bool(snapshots),
        "reason": None,
        "samples": len(snapshots),
        "ok_samples": 0,
        "failed_samples": 0,
        "peak_foreign_working_set_bytes": None,
        "peak_at_utc": None,
        "mean_foreign_working_set_bytes": None,
        "peak_owned_working_set_bytes": None,
        "flag_process_working_set_bytes": policy["flag_process_working_set_bytes"],
        "flag_process_cpu_seconds_growth": policy["flag_process_cpu_seconds_growth"],
        "infrastructure_process_names": list(policy["infrastructure_process_names"]),
        "flagged": False,
        "flagged_processes": [],
        "top_contributors": [],
        "contributor_scope_note": policy["contributor_scope_note"],
    }
    if not snapshots:
        summary["reason"] = (
            "no foreign-load snapshots in the in-window samples (sampler profile without foreign_load)"
        )
        return summary
    good = [(utc, snap) for utc, snap in snapshots if snap.get("ok")]
    summary["ok_samples"] = len(good)
    summary["failed_samples"] = len(snapshots) - len(good)
    if not good:
        summary["observed"] = False
        summary["reason"] = "every in-window foreign-load snapshot failed"
        return summary
    peak_utc, peak_snapshot = max(good, key=lambda pair: pair[1]["foreign_working_set_bytes"])
    totals = [snap["foreign_working_set_bytes"] for _, snap in good]
    summary["peak_foreign_working_set_bytes"] = peak_snapshot["foreign_working_set_bytes"]
    summary["peak_at_utc"] = peak_utc
    summary["mean_foreign_working_set_bytes"] = math.fsum(totals) / len(totals)
    summary["peak_owned_working_set_bytes"] = max(
        snap["owned_working_set_bytes"] for _, snap in good
    )
    sightings: dict[tuple[int, str], dict] = {}
    for utc, snap in good:
        for row in snap["top"]:
            key = (row["pid"], row["name"])
            entry = sightings.setdefault(
                key,
                {
                    "pid": row["pid"],
                    "name": row["name"],
                    "command_prefix": row["command_prefix"],
                    "peak_working_set_bytes": row["working_set_bytes"],
                    "first_cpu_seconds": row["cpu_seconds"],
                    "last_cpu_seconds": row["cpu_seconds"],
                    "samples_seen": 0,
                    "first_seen_utc": utc,
                    "last_seen_utc": utc,
                },
            )
            entry["peak_working_set_bytes"] = max(
                entry["peak_working_set_bytes"], row["working_set_bytes"]
            )
            entry["last_cpu_seconds"] = row["cpu_seconds"]
            entry["samples_seen"] += 1
            entry["last_seen_utc"] = utc
    ranked = sorted(sightings.values(), key=lambda e: (-e["peak_working_set_bytes"], e["pid"]))
    infrastructure = set(policy["infrastructure_process_names"])
    for entry in ranked:
        growth = entry["last_cpu_seconds"] - entry["first_cpu_seconds"]
        reasons = []
        if entry["peak_working_set_bytes"] > policy["flag_process_working_set_bytes"]:
            reasons.append("working_set_bytes")
        if growth > policy["flag_process_cpu_seconds_growth"]:
            reasons.append("cpu_seconds_growth")
        if reasons and entry["name"] not in infrastructure:
            summary["flagged_processes"].append(
                {
                    "pid": entry["pid"],
                    "name": entry["name"],
                    "peak_working_set_bytes": entry["peak_working_set_bytes"],
                    "cpu_seconds_growth": growth,
                    "reasons": reasons,
                }
            )
    summary["flagged"] = bool(summary["flagged_processes"])
    summary["top_contributors"] = [
        {
            "pid": e["pid"],
            "name": e["name"],
            "command_prefix": e["command_prefix"],
            "peak_working_set_bytes": e["peak_working_set_bytes"],
            "cpu_seconds_growth": e["last_cpu_seconds"] - e["first_cpu_seconds"],
            "samples_seen": e["samples_seen"],
            "first_seen_utc": e["first_seen_utc"],
            "last_seen_utc": e["last_seen_utc"],
        }
        for e in ranked[: policy["top_contributors"]]
    ]
    return summary


def gpu_process_summary(selected: list[dict], policy: dict) -> dict:
    """Per-process GPU rows; per-process VRAM is claimed only if the driver reported numbers."""
    label = policy["gpu_apps_command"]
    rows_per_sample = []
    for sample in selected:
        entry = sample.get("commands", {}).get(label)
        if entry and entry.get("ok") and entry.get("parsed"):
            rows_per_sample.append(entry["parsed"]["processes"])
    processes: dict[tuple[int, str], dict] = {}
    for rows in rows_per_sample:
        for row in rows:
            item = processes.setdefault(
                (row["pid"], row["process_name"]),
                {
                    "pid": row["pid"],
                    "process_name": row["process_name"],
                    "peak_used_memory_mib": None,
                    "samples_seen": 0,
                },
            )
            item["samples_seen"] += 1
            memory = _number_or_none(row.get("used_memory_mib"))
            if memory is not None and (
                item["peak_used_memory_mib"] is None or memory > item["peak_used_memory_mib"]
            ):
                item["peak_used_memory_mib"] = memory
    observable = any(item["peak_used_memory_mib"] is not None for item in processes.values())
    observed = bool(rows_per_sample)
    return {
        "observed": observed,
        "samples": len(rows_per_sample),
        "per_process_vram_observable": observable,
        "processes": sorted(
            processes.values(), key=lambda item: (item["pid"], item["process_name"])
        ),
        "statement": policy["vram_observable_statement"]
        if observable
        else policy["vram_unobservable_statement"],
    }


def _confounder_notes(
    config: dict, workspace: Workspace, model: dict, replicate: dict
) -> dict | None:
    notes = replicate.get("confounder_notes")
    if notes is None:
        return None
    try:
        raw = workspace.read("confounder_notes", notes["path"], model["name"])
        found, digest = True, hashlib.sha256(raw).hexdigest()
    except CapacityReportError as error:
        if error.code != "missing_input":
            raise
        found, digest = False, None
    return {
        "path": notes["path"].replace("\\", "/"),
        "exists": found,
        "sha256": digest,
        "confounders": list(notes["confounders"]),
    }


def _flags(config: dict, section: dict, notes: dict | None, counts: Counter, design: dict) -> list:
    flags = []
    if not section["storage"]["qdrant"]["valid"]:
        flags.append(
            _flag(config, "qdrant_storage_invalid", reasons=section["storage"]["qdrant"]["reasons"])
        )
    foreign = section["foreign_load"]
    if not foreign["observed"]:
        flags.append(_flag(config, "foreign_load_not_observed"))
    elif foreign["flagged"]:
        flags.append(
            _flag(
                config,
                "foreign_load_present",
                processes=[item["name"] for item in foreign["flagged_processes"]],
            )
        )
    if notes is not None:
        flags.append(_flag(config, "known_confounders", path=notes["path"]))
        if not notes["exists"]:
            flags.append(_flag(config, "confounder_notes_missing", path=notes["path"]))
    selected_total = sum(len(docs) for docs in design["documents_by_form"].values())
    if counts.get("ready", 0) != selected_total:
        flags.append(_flag(config, "not_all_accessions_ready", ready=counts.get("ready", 0)))
    return flags


# --------------------------------------------------------- comparison


def _relative(reference: float | None, other: float | None) -> float | None:
    if reference is None or other is None or reference == 0:
        return None
    return (other - reference) / reference


def _delta(reference: float | None, other: float | None) -> dict:
    return {
        "reference": reference,
        "other": other,
        "difference": None if reference is None or other is None else other - reference,
        "relative": _relative(reference, other),
    }


def _pick(section: dict | None, getter) -> float | None:
    if section is None or section["status"] != "ok":
        return None
    try:
        return _number_or_none(getter(section))
    except (KeyError, TypeError):
        return None


def _comparison(config: dict, design: dict, sections: dict) -> dict:
    policy = config["replicates"]
    reference_role = policy["reference_role"]
    reference = sections.get(reference_role)
    forms = list(design["frame"])
    throughputs = [item["name"] for item in config["throughputs"]]
    by_role = {}
    for role, other in sections.items():
        if role == reference_role:
            continue
        usable = reference is not None and reference["status"] == "ok" and other["status"] == "ok"
        variables = {}
        for variable in policy["spread"]["variables"]:

            def point(section, v=variable):
                return _pick(section, lambda s: s["estimates"][v]["eligible_frame"]["point"])

            variables[variable] = {
                "eligible_frame": _delta(point(reference), point(other)),
                "by_form": {
                    form: _delta(
                        _pick(
                            reference,
                            lambda s, v=variable, f=form: s["estimates"][v]["by_form"][f][
                                "projected_total"
                            ],
                        ),
                        _pick(
                            other,
                            lambda s, v=variable, f=form: s["estimates"][v]["by_form"][f][
                                "projected_total"
                            ],
                        ),
                    )
                    for form in forms
                },
            }
        by_role[role] = {
            "status": "ok" if usable else "unavailable",
            "reason": None
            if usable
            else f"{reference_role} or {role} has no data (status "
            f"{reference['status'] if reference else 'absent'}/{other['status']})",
            "variables": variables,
            "throughputs": {
                name: _delta(
                    _pick(reference, lambda s, n=name: s["statistics"]["throughputs"][n]["pooled"]),
                    _pick(other, lambda s, n=name: s["statistics"]["throughputs"][n]["pooled"]),
                )
                for name in throughputs
            },
            "qdrant_bytes_per_point": _delta(
                _pick(reference, lambda s: s["storage"]["qdrant"]["bytes_per_point"]),
                _pick(other, lambda s: s["storage"]["qdrant"]["bytes_per_point"]),
            ),
        }
    ok = [role for role, section in sections.items() if section["status"] == "ok"]
    return {
        "reference_role": reference_role,
        "n_replicates_ok": len(ok),
        "ok_roles": ok,
        "relative_definition": "(other - reference) / reference, from the raw-data estimates of each replicate",
        "statement": policy["spread"]["statement"],
        "by_role": by_role,
    }


def _headline(config: dict, sections: dict) -> dict:
    policy = config["replicates"]

    def first(require_storage: bool) -> str | None:
        for role in policy["headline_order"]:
            section = sections.get(role)
            if section is None or not section["valid_for_headline"]:
                continue
            if require_storage and not section["storage"]["qdrant"]["valid"]:
                continue
            return role
        return None

    def describe(role: str | None, kind: str) -> dict:
        order = policy["headline_order"]
        if role is None:
            return {
                "role": None,
                "reason": f"no replicate in {order} is valid for the {kind} headline",
            }
        reason = (
            f"{role} is the first valid replicate in the configured order {order}"
            if role == order[0]
            else f"fallback: {order[0]} is not valid for the {kind} headline, {role} is the "
            f"first valid replicate in {order}"
        )
        return {"role": role, "reason": reason}

    time_role, storage_role = first(False), first(True)
    time = describe(time_role, "time")
    storage = describe(storage_role, "storage")
    if time_role is not None:
        forecast = sections[time_role]["forecast"]
        frame, unique = forecast["eligible_frame"], forecast["unique_population"]
        time.update(
            eligible_frame_serial_total_seconds=frame["serial"]["total_seconds"],
            eligible_frame_overlapped_lower_bound_seconds=frame["overlapped"][
                "lower_bound_seconds"
            ],
            eligible_frame_bottleneck_resource=frame["overlapped"]["bottleneck_resource"],
            unique_population_serial_total_seconds=unique["serial"]["total_seconds"],
        )
    else:
        time.update(
            eligible_frame_serial_total_seconds=None,
            eligible_frame_overlapped_lower_bound_seconds=None,
            eligible_frame_bottleneck_resource=None,
            unique_population_serial_total_seconds=None,
        )
    if storage_role is not None:
        projected = sections[storage_role]["storage"]["projected"]["eligible_frame"]
        storage.update(
            eligible_frame_total_bytes=projected["total_bytes"],
            eligible_frame_qdrant_bytes=projected["qdrant_bytes"],
            projection_basis=sections[storage_role]["storage"]["qdrant"]["projection_basis"],
        )
    else:
        storage.update(
            eligible_frame_total_bytes=None, eligible_frame_qdrant_bytes=None, projection_basis=None
        )
    return {"time": time, "storage": storage}


# ------------------------------------------------------------------ checks


def _replicate_checks(sections: dict[str, dict[str, dict]]) -> dict:
    checks = {}
    hostnames = {}
    for model, by_role in sections.items():
        for role, section in by_role.items():
            key = f"{model}/{role}"
            checks[f"replicate_inputs_present[{key}]"] = {
                "passed": section["status"] == "ok",
                "detail": section.get("reason"),
            }
            if section["status"] != "ok":
                continue
            checks[f"qdrant_storage_valid[{key}]"] = {
                "passed": section["storage"]["qdrant"]["valid"],
                "detail": section["storage"]["qdrant"]["validity"],
            }
            final = section["storage"]["qdrant"]["collection_points_final"]
            measured = section["storage"]["qdrant"]["measured_points"]
            checks[f"qdrant_points_match_ready_points[{key}]"] = {
                "passed": final is not None and final == measured,
                "detail": {"collection_points_final": final, "ready_points": measured},
            }
            hostnames[key] = section["machine"]["hostname"]
    checks["machine_identical_across_replicates"] = {
        "passed": len(set(hostnames.values())) <= 1,
        "detail": hostnames,
    }
    return checks


def _observed_concurrency_checks(config: dict, sections: dict) -> dict:
    expected = config["measured_run"]["accession_concurrency"]
    return {
        f"observed_concurrency_matches_run[{model}/{role}]": {
            "passed": section["observed_max_concurrency"] == expected,
            "detail": {"expected": expected, "observed": section["observed_max_concurrency"]},
        }
        for model, by_role in sections.items()
        for role, section in by_role.items()
        if section["status"] == "ok"
    }


# ---------------------------------------------------------------- the build


def build_report_v2(config: dict, *, config_path: str | Path, base_dir: str | Path) -> dict:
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
    sections: dict[str, dict[str, dict]] = {}
    models: dict[str, dict] = {}
    for model in config["models"]:
        by_role = {
            replicate["role"]: _build_replicate(
                config, model, replicate, design, population, estimator, workspace, rps
            )
            for replicate in model["replicates"]
        }
        sections[model["name"]] = by_role
        models[model["name"]] = {
            "token_counter": model["token_counter"],
            "replicates": by_role,
            "comparison": _comparison(config, design, by_role),
            "headline": _headline(config, by_role),
        }
    checks = {
        **_design_checks(config, design, population),
        **_observed_concurrency_checks(config, sections),
        **_replicate_checks(sections),
    }
    flags = [
        {"model": model, "role": role, **flag}
        for model, by_role in sections.items()
        for role, section in by_role.items()
        for flag in section["flags"]
    ]
    notes = [
        {"model": model, "role": role, **section["confounder_notes"]}
        for model, by_role in sections.items()
        for role, section in by_role.items()
        if section.get("confounder_notes")
    ]
    reference = next(
        (
            section
            for model, by_role in sections.items()
            for role in config["replicates"]["headline_order"]
            for section in [by_role.get(role)]
            if section is not None and section["status"] == "ok"
        ),
        None,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "capacity_report",
        "report_name": config["report_name"],
        "contract": {"name": contract["contract_name"], "path": config["contract"]["path"]},
        "config": {
            "path": str(config_path).replace("\\", "/"),
            "sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        },
        "inputs": _unique(workspace.inputs),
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
        "machine": reference["machine"] if reference else _machine(None, None),
        "versions": {
            "parser_version": design["parsing"].get("parser_version"),
            "chunker_version": design["chunking"].get("chunker_version"),
            "token_limits": design["chunking"].get("token_limits"),
            "parser_module_sha256": design["parser_hash"],
        },
        "replicate_policy": {
            "reference_role": config["replicates"]["reference_role"],
            "headline_order": config["replicates"]["headline_order"],
            "invalidating_flags": config["replicates"]["invalidating_flags"],
            "spread_statement": config["replicates"]["spread"]["statement"],
            "flag_definitions": config["flags"],
        },
        "complete": all(
            section["status"] == "ok"
            for by_role in sections.values()
            for section in by_role.values()
        ),
        "models": models,
        "flags": flags,
        "confounder_notes": notes,
        "assumptions": config["assumptions"],
        "interval_statements": config["interval_statements"],
        "limitations": config["limitations"],
        "checks": checks,
    }


def _unique(inputs: list[dict]) -> list[dict]:
    seen, result = set(), []
    for item in inputs:
        key = json.dumps(item, sort_keys=True)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


# --------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m sec_rag.bulk.capacity_report_v2")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--template", type=Path)
    args = parser.parse_args(argv)
    try:
        config = load_config_v2(args.config)
        base_dir = args.base_dir if args.base_dir is not None else args.config.resolve().parent
        report = build_report_v2(config, config_path=args.config, base_dir=base_dir)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        markdown = None
        if args.output_md is not None:
            from sec_rag.bulk.capacity_report_render_v2 import render_markdown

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
        for flag in report["flags"]:
            print(WARNING_PREFIX + json.dumps(flag, sort_keys=True), file=sys.stderr, flush=True)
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
    from sec_rag.bulk.capacity_report_v2 import main as _package_main

    raise SystemExit(_package_main())
