"""Offline supplement-scope register: independent hand-derived fixture expectations."""

import json
import unittest
from pathlib import Path

from sec_rag.bulk.supplement_scope import build_supplement_scope, select_post_window_rows

FIXTURES = Path(__file__).parent / "fixtures/bulk"


def _load(name):
    return json.loads((FIXTURES / name).read_text())


class SupplementScopeTests(unittest.TestCase):
    def test_register_classifies_amendments_and_bounds_resolution_requests(self):
        fixture = _load("supplement_scope_basic.v1.json")
        register = build_supplement_scope(
            fixture["manifest_rows"],
            fixture["post_window_rows"],
            fixture["verified_chains"],
            fixture["config"],
        )
        for section, expected in fixture["expected"].items():
            with self.subTest(section=section):
                self.assertEqual(register[section], expected)

    def test_supplemental_original_inside_frozen_population_is_rejected(self):
        fixture = _load("supplement_scope_inconsistent_chain.v1.json")
        with self.assertRaisesRegex(ValueError, fixture["expected_error"]):
            build_supplement_scope(
                fixture["manifest_rows"],
                fixture["post_window_rows"],
                fixture["verified_chains"],
                fixture["config"],
            )

    def test_post_window_rows_reuse_population_selection_with_aliases(self):
        fixture = _load("supplement_scope_post_window.v1.json")
        sources = [(item, item["text"].encode()) for item in fixture["sources"]]
        rows, latest = select_post_window_rows(
            sources, fixture["population_config"], fixture["ceiling_date"]
        )
        expected = fixture["expected"]
        self.assertEqual([row["accession"] for row in rows], expected["accessions"])
        self.assertEqual(latest, expected["latest_observed_filed_date"])
        for row in rows:
            if row["accession"] in expected["registrant_ciks"]:
                self.assertEqual(
                    [member["cik"] for member in row["registrants"]],
                    expected["registrant_ciks"][row["accession"]],
                )


if __name__ == "__main__":
    unittest.main()
