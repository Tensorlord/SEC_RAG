"""Reproducible master-index selection and immutable population snapshots.

Run ``python -m sec_rag.bulk.population --config PATH --access-config PATH``.
Only master indexes are downloaded. This never downloads the full filing corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from contextlib import suppress
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

from selectolax.parser import HTMLParser


def resolve_primary_document(index_html: bytes, filing: dict) -> dict:
    """Resolve exact-form primary metadata; never mistake an exhibit for it.

    Ambiguous/missing document tables stay terminally unavailable for this
    resolver. The caller retains the index bytes/hash as resolution evidence.
    """
    tree = HTMLParser(index_html)
    candidates = set()
    for table in tree.css("table.tableFile"):
        if table.attributes.get("summary") != "Document Format Files":
            continue
        for row in table.css("tr"):
            cells = row.css("td")
            if len(cells) < 4 or cells[3].text(strip=True) != filing["form"]:
                continue
            anchor = cells[2].css_first("a")
            if anchor is None or "href" not in anchor.attributes:
                continue
            url = urljoin(filing["source_url"], anchor.attributes["href"])
            parsed = urlparse(url)
            if parsed.path in ("/ix", "/ixviewer/doc/action"):
                paths = parse_qs(parsed.query).get("doc", [])
                if len(paths) != 1:
                    continue
                url = urljoin(url, paths[0])
                parsed = urlparse(url)
            if (
                parsed.scheme == "https"
                and parsed.hostname == "www.sec.gov"
                and parsed.path.startswith("/Archives/edgar/data/")
            ):
                candidates.add(url)
    period = None
    for node in tree.css(".infoHead"):
        if node.text(strip=True) == "Period of Report" and node.next:
            sibling = node.next
            while sibling is not None and sibling.tag == "-text":
                sibling = sibling.next
            if sibling is not None and "info" in sibling.attributes.get("class", "").split():
                with suppress(ValueError):
                    period = str(date.fromisoformat(sibling.text(strip=True)))
    return {
        "primary_document_url": next(iter(candidates)) if len(candidates) == 1 else None,
        "primary_document_status": "resolved"
        if len(candidates) == 1
        else "ambiguous"
        if candidates
        else "unavailable",
        "report_period": period,
    }


def build_filing_index_url(filing: dict, template: str) -> str:
    """Build one configured SEC filing-detail URL from the submission source."""
    source = urlparse(filing["source_url"])
    parts = source.path.rstrip("/").split("/")
    accession = filing["accession"]
    if (
        source.scheme != "https"
        or source.hostname != "www.sec.gov"
        or len(parts) < 2
        or not parts[-2].isdecimal()
        or parts[-1] != f"{accession}.txt"
        or re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession) is None
    ):
        raise ValueError("Filing source URL does not match its SEC accession")
    return template.format(
        cik=parts[-2],
        accession=accession,
        accession_compact=accession.replace("-", ""),
    )


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def build_population(
    sources: list[tuple[dict, bytes]],
    config: dict,
) -> tuple[list[dict], dict]:
    """Select exact forms/dates, deduplicate accessions, expose malformed rows.

    The SEC index filename identifies a complete submission, not its primary
    document. Indexes cannot establish report periods or amendment pairings.
    Shared co-registrant accessions retain every CIK/path. Conflicting form/date
    rows fail closed; identical duplicate rows are reported separately.
    """
    start, end = date.fromisoformat(config["start_date"]), date.fromisoformat(config["end_date"])
    if start > end or not config["forms"]:
        raise ValueError("Invalid population date range/forms")
    selected: dict[str, dict] = {}
    invalid, duplicates, valid, repeated = 0, 0, 0, 0
    matching_forms: Counter = Counter()
    source_reports = []
    for source, raw in sources:
        source_digest = sha256(raw)
        in_rows = False
        source_valid = source_invalid = source_selected = 0
        latest = None
        for line in raw.decode("utf-8-sig").splitlines():
            if line.startswith("CIK|Company Name|Form Type|Date Filed|Filename"):
                in_rows = True
                continue
            if not in_rows or not line.strip() or set(line.strip()) == {"-"}:
                continue
            parts = line.split("|")
            try:
                if len(parts) != 5:
                    raise ValueError("Expected five index fields")
                cik, _company, form, filed, filename = parts
                filed_date = date.fromisoformat(filed)
                match = re.fullmatch(r"edgar/data/(\d+)/(\d{10}-\d{2}-\d{6})\.txt", filename)
                if not cik.isdecimal() or not match or int(cik) != int(match[1]):
                    raise ValueError("Missing or malformed CIK/submission filename")
            except ValueError:
                source_invalid += 1
                continue
            source_valid += 1
            latest = max(latest, filed) if latest else filed
            if form not in config["forms"] or not start <= filed_date <= end:
                continue
            source_selected += 1
            matching_forms[form] += 1
            accession = match[2]
            row = {
                "accession": accession,
                "cik": cik.zfill(10),
                "form": form,
                "filed_date": filed,
                "source_url": config["archive_base_url"] + filename,
                "index_source": source["url"],
                "index_source_sha256": source_digest,
                "primary_document_url": None,
                "primary_document_status": "unresolved",
                "report_period": None,
                "amendment_relationship": {"status": "unresolved", "related_accessions": []},
                "population": "base",
                "registrants": [
                    {
                        "cik": cik.zfill(10),
                        "source_url": config["archive_base_url"] + filename,
                        "index_source": source["url"],
                        "index_source_sha256": source_digest,
                    }
                ],
            }
            if accession in selected:
                previous = selected[accession]
                if any(previous[key] != row[key] for key in ("form", "filed_date")):
                    raise ValueError(f"Conflicting index rows for accession {accession}")
                repeated += 1
                registrant = row["registrants"][0]
                if registrant in previous["registrants"]:
                    duplicates += 1
                else:
                    previous["registrants"].append(registrant)
            else:
                selected[accession] = row
        if not in_rows:
            raise ValueError(f"Missing SEC master-index header: {source['key']}")
        valid += source_valid
        invalid += source_invalid
        source_reports.append(
            {
                **{k: v for k, v in source.items() if k != "text"},
                "sha256": source_digest,
                "bytes": len(raw),
                "valid_rows": source_valid,
                "invalid_rows": source_invalid,
                "selected_rows_before_deduplication": source_selected,
                "latest_filed_date": latest,
            }
        )
    rows = sorted(selected.values(), key=lambda row: row["accession"])
    for row in rows:
        row["registrants"].sort(
            key=lambda member: (member["cik"], member["source_url"], member["index_source"])
        )
        row.update(
            {
                k: row["registrants"][0][k]
                for k in ("cik", "source_url", "index_source", "index_source_sha256")
            }
        )
    accession_bytes = (
        "\n".join(row["accession"] for row in rows) + ("\n" if rows else "")
    ).encode()
    form_counts = {form: sum(row["form"] == form for row in rows) for form in config["forms"]}
    return rows, {
        "schema_version": 1,
        "start_date": str(start),
        "end_date": str(end),
        "base_accessions": len(rows),
        "counts_by_form": form_counts,
        "counts_by_filed_date": dict(sorted(Counter(r["filed_date"] for r in rows).items())),
        "valid_index_rows": valid,
        "invalid_rows": invalid,
        "duplicate_rows": duplicates,
        "repeated_accession_rows": repeated,
        "co_registrant_rows": repeated - duplicates,
        "matching_index_rows_by_form": dict(sorted(matching_forms.items())),
        "matching_index_rows": sum(matching_forms.values()),
        "accession_set_sha256": sha256(accession_bytes),
        "accession_digest_format": "UTF-8 sorted unique dashed accessions, one LF after each accession",
        "historical_count_deltas": {
            f: matching_forms[f] - config["historical_counts"][f] for f in form_counts
        },
        "historical_set_comparison": "unavailable: historical report did not freeze accession set",
        "supplements": {
            "status": "unresolved_not_enumerated",
            "verified_accessions": [],
            "verified_count": 0,
            "total_count": None,
        },
        "unresolved_amendment_relationships": len(rows),
        "sources": source_reports,
    }


def freeze_population(config: dict, access_config: dict) -> dict:
    """Download/cache raw indexes, then create a manifest once, without overwrite."""
    from sec_rag.bulk.sec_http import SecHttpClient

    output = Path(config["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "population_report.json").exists():
        raise FileExistsError("Snapshot already frozen; use its persisted sources for reproduction")
    sources = []
    with SecHttpClient(access_config) as client:
        for source in config["sources"]:
            path = output / "raw" / f"{source['key']}.idx"
            metadata_path = path.with_suffix(".metadata.json")
            if path.exists() and metadata_path.exists():
                raw = path.read_bytes()
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if sha256(raw) != metadata["sha256"] or metadata["url"] != source["url"]:
                    raise ValueError("Cached index provenance/hash mismatch")
            else:
                result = client.get(source["url"])
                raw = result.content
                metadata = {
                    "url": result.url,
                    "retrieved_at": result.retrieved_at,
                    "sha256": result.sha256,
                    "status_code": result.status_code,
                    "response_headers": result.headers,
                }
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)
                metadata_path.write_bytes(json_bytes(metadata))
            sources.append(({**source, **metadata, "raw_path": str(path)}, raw))
    rows, report = build_population(sources, config)
    manifest = b"".join(json_bytes(row) for row in rows)
    report.update(
        {
            "snapshot_created_at": datetime.now(UTC).isoformat(),
            "manifest_sha256": sha256(manifest),
            "configuration_sha256": sha256(json_bytes(config)),
            "supplement_policy": config["supplement_policy"],
        }
    )
    (output / "manifest.jsonl").write_bytes(manifest)
    (output / "population_report.json").write_bytes(json_bytes(report))
    (output / "selection_config.json").write_bytes(json_bytes(config))
    return report


def freeze_smoke_sources(config: dict, access_config: dict) -> dict:
    """Resolve and retain only the explicitly configured bounded smoke set."""
    from sec_rag.bulk.sec_http import SecHttpClient

    output = Path(config["output_directory"])
    output.mkdir(parents=True, exist_ok=True)
    records = {
        row["accession"]: row
        for row in map(json.loads, Path(config["manifest"]).read_text().splitlines())
    }
    results = []
    with SecHttpClient(access_config) as client:
        for accession in config["accessions"]:
            filing = records[accession]
            folder = output / accession
            folder.mkdir(parents=True, exist_ok=True)
            metadata_path = folder / "metadata.json"
            if metadata_path.exists():
                cached = json.loads(metadata_path.read_text())
                if any(
                    sha256(Path(cached[key]["raw_path"]).read_bytes()) != cached[key]["sha256"]
                    for key in ("index", "primary")
                    if key in cached
                ):
                    raise ValueError("Smoke cached raw hash mismatch")
                results.append(cached)
                continue
            index_url = build_filing_index_url(filing, config["filing_index_url_template"])
            index = client.get(index_url)
            index_path = folder / "filing-index.html"
            index_path.write_bytes(index.content)
            metadata = {
                **filing,
                **resolve_primary_document(index.content, filing),
                "index": {
                    "url": index.url,
                    "retrieved_at": index.retrieved_at,
                    "sha256": index.sha256,
                    "raw_path": str(index_path),
                },
            }
            if metadata["primary_document_url"]:
                primary = client.get(metadata["primary_document_url"])
                primary_path = folder / "primary.html"
                primary_path.write_bytes(primary.content)
                tree = HTMLParser(primary.content)
                metadata["primary"] = {
                    "url": primary.url,
                    "retrieved_at": primary.retrieved_at,
                    "sha256": primary.sha256,
                    "raw_path": str(primary_path),
                    "bytes": len(primary.content),
                    "html_table_count": len(tree.css("table")),
                }
            metadata_path.write_bytes(json_bytes(metadata))
            results.append(metadata)
    report = {
        "schema_version": 1,
        "selection_rationale": config["selection_rationale"],
        "filings": results,
    }
    (output / "smoke_sources.json").write_bytes(json_bytes(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--access-config", type=Path, required=True)
    parser.add_argument("--smoke-config", type=Path)
    args = parser.parse_args()
    access_config = json.loads(args.access_config.read_text())
    if args.smoke_config:
        report = freeze_smoke_sources(json.loads(args.smoke_config.read_text()), access_config)
        print(
            json.dumps(
                {
                    "smoke_filings": len(report["filings"]),
                    "output_directory": json.loads(args.smoke_config.read_text())[
                        "output_directory"
                    ],
                }
            )
        )
    else:
        report = freeze_population(json.loads(args.config.read_text()), access_config)
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "base_accessions",
                        "counts_by_form",
                        "accession_set_sha256",
                        "manifest_sha256",
                    )
                }
            )
        )


if __name__ == "__main__":
    main()
