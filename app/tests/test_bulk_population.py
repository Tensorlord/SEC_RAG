"""Observable selection contract, with independent sanitized index expectations."""

import hashlib
import json
import unittest
from pathlib import Path

from sec_rag.bulk.population import (
    build_filing_index_url,
    build_population,
    resolve_primary_document,
)


class PopulationTests(unittest.TestCase):
    def test_configured_accession_directory_filing_index_url(self):
        fixture = json.loads(
            (
                Path(__file__).parent / "fixtures/bulk/filing_index_url_accession_directory.v1.json"
            ).read_text()
        )
        for case in fixture["cases"]:
            with self.subTest(accession=case["filing"]["accession"]):
                self.assertEqual(
                    build_filing_index_url(case["filing"], fixture["template"]),
                    case["expected_url"],
                )

    def test_report_period_resolution_skips_html_whitespace_nodes(self):
        fixture = json.loads(
            (
                Path(__file__).parent / "fixtures/bulk/primary_resolution_whitespace.v1.json"
            ).read_text()
        )
        self.assertEqual(
            resolve_primary_document(fixture["html"].encode(), fixture["filing"]),
            fixture["expected"],
        )

    def test_conflicting_accession_metadata_is_rejected(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/bulk/population_conflict.v1.json").read_text()
        )
        with self.assertRaisesRegex(ValueError, fixture["expected_error"]):
            build_population(
                [(s, s["text"].encode()) for s in fixture["sources"]], fixture["config"]
            )

    def test_exact_form_primary_resolution_excludes_exhibits_and_ix_wrapper(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/bulk/primary_resolution.v1.json").read_text()
        )
        self.assertEqual(
            resolve_primary_document(fixture["html"].encode(), fixture["filing"]),
            fixture["expected"],
        )

    def test_joint_filing_preserves_registrants_and_distinguishes_rows_from_accessions(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/bulk/population_coregistrants.v1.json").read_text()
        )
        records, report = build_population(
            [(s, s["text"].encode()) for s in fixture["sources"]], fixture["config"]
        )
        for key in (
            "base_accessions",
            "matching_index_rows",
            "co_registrant_rows",
            "duplicate_rows",
            "historical_count_deltas",
        ):
            self.assertEqual(report[key], fixture["expected"][key])
        self.assertEqual(records[0]["cik"], fixture["expected"]["canonical_cik"])
        self.assertEqual(
            [r["cik"] for r in records[0]["registrants"]], fixture["expected"]["registrant_ciks"]
        )

    def test_frozen_selection_preserves_provenance_and_reports_bad_rows(self):
        fixture = json.loads(
            (Path(__file__).parent / "fixtures/bulk/population_selection.v1.json").read_text()
        )
        sources = [(item, item["text"].encode()) for item in fixture["sources"]]
        records, report = build_population(sources, fixture["config"])
        expected = fixture["expected"]
        self.assertEqual([r["accession"] for r in records], expected["accessions"])
        self.assertEqual(report["counts_by_form"], expected["counts_by_form"])
        self.assertEqual(report["counts_by_filed_date"], expected["counts_by_filed_date"])
        self.assertEqual(report["invalid_rows"], expected["invalid_rows"])
        self.assertEqual(report["duplicate_rows"], expected["duplicate_rows"])
        self.assertEqual(records[0]["source_url"], expected["source_url"])
        for row in records:
            self.assertEqual(row["amendment_relationship"]["status"], expected["amendment_status"])
            self.assertEqual(row["primary_document_url"], expected["primary_document_url"])
            self.assertEqual(row["report_period"], expected["report_period"])
            self.assertEqual(row["index_source"], fixture["sources"][0]["url"])
        independent_bytes = ("\n".join(expected["accessions"]) + "\n").encode()
        self.assertEqual(
            report["accession_set_sha256"], hashlib.sha256(independent_bytes).hexdigest()
        )


if __name__ == "__main__":
    unittest.main()
