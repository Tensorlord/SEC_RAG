"""Offline supplement-scope register for the frozen SEC population.

Derives, from the frozen manifest (and index rows filed after the window), which
amendments could link to filings outside the window and what a bounded
resolution step would cost. Nothing here is evidence of an amendment pairing:
only chains passed in as verified (with explicit evidence elsewhere) are
verified. Unresolved items are scoping indicators; the supplement total stays
unknown. No network access.

Run ``python -m sec_rag.bulk.supplement_scope --config PATH --access-config PATH``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from sec_rag.bulk.population import build_population, json_bytes, sha256

IN_WINDOW_VERIFIED = "verified_original_in_window"
OUT_OF_WINDOW_VERIFIED = "verified_original_out_of_window"
OUT_OF_WINDOW_INDICATED = "unresolved_out_of_window_original_indicated"
IN_WINDOW_SINGLE = "unresolved_in_window_original_possible_single"
IN_WINDOW_MULTIPLE = "unresolved_in_window_original_possible_multiple"
POST_POSSIBLE = "post_window_in_window_original_possible"
POST_NO_CANDIDATE = "post_window_no_in_window_original_candidate"


def select_post_window_rows(
    sources: list[tuple[dict, bytes]], population_config: dict, ceiling_date: str
) -> tuple[list[dict], str | None]:
    """Select configured-form index rows filed after the window, reusing the population selector."""
    start = date.fromisoformat(population_config["end_date"]) + timedelta(days=1)
    rows, report = build_population(
        sources, {**population_config, "start_date": str(start), "end_date": ceiling_date}
    )
    observed = [s["latest_filed_date"] for s in report["sources"] if s["latest_filed_date"]]
    return rows, max(observed) if observed else None


def _ciks(row: dict) -> list[str]:
    return sorted({member["cik"] for member in row["registrants"]})


def _by_form(rows: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(row["form"] for row in rows).items()))


def build_supplement_scope(
    manifest_rows: list[dict],
    post_window_rows: list[dict],
    verified_chains: list[dict],
    config: dict,
) -> dict:
    """Classify amendments by what is verified and what only an authorized lookup can settle."""
    base_form = config["amendment_base_forms"]
    by_accession = {row["accession"]: row for row in manifest_rows}
    originals: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for row in manifest_rows:
        if row["form"] not in base_form:
            for cik in _ciks(row):
                originals[(cik, row["form"])][row["accession"]] = row["filed_date"]

    verified: dict[str, dict] = {}
    for chain in verified_chains:
        amendment = by_accession.get(chain["amendment_accession"])
        if amendment is None or amendment["form"] not in base_form:
            raise ValueError(f"Verified amendment {chain['amendment_accession']} is not in window")
        original = by_accession.get(chain["original_accession"])
        if chain["population"] == "base":
            if original is None or original["form"] != base_form[amendment["form"]]:
                raise ValueError(f"Base original {chain['original_accession']} is not in window")
        elif chain["population"] == "supplemental":
            if original is not None:
                raise ValueError(
                    f"Supplemental original {chain['original_accession']} is inside the "
                    "frozen population"
                )
        else:
            raise ValueError(f"Unknown chain population {chain['population']}")
        verified[amendment["accession"]] = chain

    def candidates(row: dict) -> list[str]:
        filed = date.fromisoformat(row["filed_date"])
        found = {
            accession
            for cik in _ciks(row)
            for accession, original_filed in originals[(cik, base_form[row["form"]])].items()
            if date.fromisoformat(original_filed) <= filed
        }
        return sorted(found)

    def item(row: dict, status: str, found: list[str], original: str | None = None) -> dict:
        result = {
            "accession": row["accession"],
            "form": row["form"],
            "filed_date": row["filed_date"],
            "ciks": _ciks(row),
            "status": status,
            "candidate_original_accessions": found,
        }
        if original:
            result["verified_original_accession"] = original
        return result

    in_window, post_window = [], []
    for row in sorted(manifest_rows, key=lambda r: r["accession"]):
        if row["form"] not in base_form:
            continue
        chain = verified.get(row["accession"])
        if chain:
            status = IN_WINDOW_VERIFIED if chain["population"] == "base" else OUT_OF_WINDOW_VERIFIED
            in_window.append(item(row, status, [], chain["original_accession"]))
            continue
        found = candidates(row)
        status = (
            OUT_OF_WINDOW_INDICATED
            if not found
            else IN_WINDOW_SINGLE
            if len(found) == 1
            else IN_WINDOW_MULTIPLE
        )
        in_window.append(item(row, status, found))
    for row in sorted(post_window_rows, key=lambda r: r["accession"]):
        if row["form"] in base_form:
            found = candidates(row)
            post_window.append(item(row, POST_POSSIBLE if found else POST_NO_CANDIDATE, found))

    def counts(items: list[dict]) -> dict[str, int]:
        return dict(sorted(Counter(i["status"] for i in items).items()))

    retrieved = sorted({cik for a in verified for cik in _ciks(by_accession[a])})
    unresolved = [i for i in in_window if not i["status"].startswith("verified_")]
    pending = sorted({cik for i in unresolved + post_window for cik in i["ciks"]} - set(retrieved))
    submissions = len(pending) * config["requests_per_submissions_metadata"]
    text = (len(unresolved) + len(post_window)) * config["requests_per_text_verification"]
    lower = submissions + text
    upper = lower + len(pending) * config["planning_shard_requests_per_cik"]
    acquisition = config["requests_per_original_acquisition"]
    rate = config["requests_per_second"]
    rows_total = sum(len(row["registrants"]) for row in manifest_rows)
    return {
        "population": {
            "rows": rows_total,
            "unique_accessions": len(manifest_rows),
            "alias_rows": rows_total - len(manifest_rows),
            "rows_by_form": dict(
                sorted(
                    Counter(
                        row["form"] for row in manifest_rows for _ in row["registrants"]
                    ).items()
                )
            ),
            "unique_accessions_by_form": _by_form(manifest_rows),
        },
        "in_window_amendments": {
            "unique_accessions": len(in_window),
            "by_form": _by_form(in_window),
            "status_counts": counts(in_window),
            "items": in_window,
        },
        "post_window_amendments": {
            "unique_accessions": len(post_window),
            "by_form": _by_form(post_window),
            "unique_accessions_by_form": _by_form(post_window_rows),
            "status_counts": counts(post_window),
            "items": post_window,
        },
        "supplements": {
            "verified_out_of_window_originals": sorted(
                c["original_accession"]
                for c in verified.values()
                if c["population"] == "supplemental"
            ),
            "verified_count": sum(c["population"] == "supplemental" for c in verified.values()),
            "total_count": None,
            "status": "unknown_until_resolution_step",
        },
        "resolution_requests": {
            "already_retrieved_issuer_ciks": retrieved,
            "pending_issuer_ciks": pending,
            "submissions_metadata": submissions,
            "text_verification": text,
            "lower_bound": lower,
            "planning_upper_estimate": upper,
            "minimum_seconds_at_configured_rate": lower / rate,
            "planning_upper_seconds_at_configured_rate": upper / rate,
            "original_acquisition_indicative": {
                "lower": sum(i["status"] == OUT_OF_WINDOW_INDICATED for i in in_window)
                * acquisition,
                "upper": sum(
                    i["status"] in (OUT_OF_WINDOW_INDICATED, IN_WINDOW_SINGLE, IN_WINDOW_MULTIPLE)
                    for i in in_window
                )
                * acquisition,
            },
        },
    }


def freeze_supplement_scope(config: dict, access_config: dict) -> dict:
    """Write the register once (no overwrite) from the frozen snapshot; read-only on its inputs."""
    snapshot = Path(config["snapshot_directory"])
    manifest_bytes = (snapshot / "manifest.jsonl").read_bytes()
    report = json.loads((snapshot / "population_report.json").read_bytes())
    population_config = json.loads((snapshot / "selection_config.json").read_text())
    manifest = [json.loads(line) for line in manifest_bytes.decode().splitlines()]
    if sha256(manifest_bytes) != report["manifest_sha256"]:
        raise ValueError("Frozen manifest does not match its population report")
    sources = []
    for source in report["sources"]:
        raw = Path(source["raw_path"]).read_bytes()
        if sha256(raw) != source["sha256"]:
            raise ValueError(f"Frozen index hash mismatch: {source['key']}")
        sources.append((source, raw))
    post_rows, latest = select_post_window_rows(
        sources, population_config, config["post_window_ceiling_date"]
    )
    chains_bytes = Path(config["verified_chains_source"]).read_bytes()
    chains = [
        {key: chain[key] for key in ("amendment_accession", "original_accession", "population")}
        for chain in json.loads(chains_bytes)["companions"]
    ]
    register = build_supplement_scope(
        manifest,
        post_rows,
        chains,
        {**config["request_model"], "requests_per_second": access_config["requests_per_second"]},
    )
    items = register["in_window_amendments"].pop("items") + register["post_window_amendments"].pop(
        "items"
    )
    requests = register["resolution_requests"]
    requests["pending_issuer_cik_count"] = len(requests.pop("pending_issuer_ciks"))
    items_bytes = b"".join(json_bytes(i) for i in items)
    result = {
        "schema_version": 1,
        "derivation": config["derivation_note"],
        "inputs": {
            "manifest_sha256": report["manifest_sha256"],
            "accession_set_sha256": report["accession_set_sha256"],
            "selection_configuration_sha256": report["configuration_sha256"],
            "population_end_date": report["end_date"],
            "latest_observed_index_filed_date": latest,
            "index_source_sha256": {s["key"]: s["sha256"] for s in report["sources"]},
            "verified_chains_source": config["verified_chains_source"],
            "verified_chains_source_sha256": sha256(chains_bytes),
        },
        **register,
        "items_file": {
            "path": config["items_output"],
            "sha256": sha256(items_bytes),
            "records": len(items),
        },
    }
    outputs = [Path(config["items_output"]), Path(config["summary_output"])]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Supplement-scope register already written; refusing overwrite")
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    outputs[0].write_bytes(items_bytes)
    outputs[1].write_bytes(
        (json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--access-config", type=Path, required=True)
    args = parser.parse_args()
    result = freeze_supplement_scope(
        json.loads(args.config.read_text()), json.loads(args.access_config.read_text())
    )
    print(json.dumps({"supplements": result["supplements"], "items_file": result["items_file"]}))


if __name__ == "__main__":
    main()
