"""The command line of the pipeline evaluation and the review of the cases."""

from __future__ import annotations

import json

import pytest

from sec_rag.evaluation_secrets import SecretsUnavailable
from sec_rag.pipeline_eval.__main__ import main
from sec_rag.pipeline_eval.case_review import render_review
from sec_rag.pipeline_eval.cases import CASES_DIRECTORY, load_cases, read_case_records
from sec_rag.pipeline_eval.corpus import (
    MANIFEST_FILE,
    load_manifest,
    raw_path,
)
from tests.pipeline_eval_support import (
    ACCESSION_A,
    ACCESSION_B,
    TEXT_A,
    TEXT_B,
    FakeFetcher,
    companies_case,
    corpus_parser,
    facts_case,
    fetcher_factory,
    freeze_corpus,
    frozen,
    retrieval_case,
    span,
    write_cases,
    write_manifest_file,
    write_settings,
)

USER_AGENT = "Evaluation tester@example.com"


@pytest.fixture
def workspace(tmp_path):
    cases_directory, manifest, corpus_root, parser = freeze_corpus(tmp_path)
    settings = write_settings(tmp_path / "pipeline_eval.json", tmp_path / "reports", corpus_root)
    return {
        "tmp": tmp_path,
        "cases": cases_directory,
        "manifest": manifest,
        "corpus_root": corpus_root,
        "parser": parser,
        "settings": settings,
    }


def run(workspace, *argv, **overrides):
    keywords = {
        "settings_path": workspace["settings"],
        "cases_directory": workspace["cases"],
        "parser": workspace["parser"],
        "resolve_secret_values": lambda names: {name: USER_AGENT for name in names},
    } | overrides
    return main(list(argv), **keywords)


# ---------------------------------------------------------------- the checked-in files


def test_the_checked_in_cases_and_manifest_are_valid():
    # Their spans are checked against the frozen corpus outside the repository (corpus verify,
    # review-cases); the catalogue itself is pinned in test_pipeline_eval_case_catalogue.py.
    manifest = load_manifest(CASES_DIRECTORY / MANIFEST_FILE)
    records = read_case_records(CASES_DIRECTORY)

    assert manifest.filings
    assert {accession for record in records if record.kind == "retrieval"
            for accession in record.case.filings} <= {filing.accession for filing in manifest.filings}


# ---------------------------------------------------------------- exit codes


def test_corpus_fetch_freezes_the_manifest_and_exits_0(tmp_path, capsys):
    cases_directory = tmp_path / "cases"
    manifest = write_manifest_file(cases_directory)
    settings = write_settings(tmp_path / "pipeline_eval.json", tmp_path / "r", tmp_path / "corpus")
    fetcher = FakeFetcher({ACCESSION_A: TEXT_A.encode(), ACCESSION_B: TEXT_B.encode()})
    factory = fetcher_factory(fetcher)

    code = main(
        ["corpus", "fetch"],
        settings_path=settings,
        cases_directory=cases_directory,
        parser=corpus_parser(),
        fetcher_factory=factory,
        resolve_secret_values=lambda names: {name: USER_AGENT for name in names},
    )

    assert code == 0
    assert factory.user_agents == [USER_AGENT]
    assert raw_path(tmp_path / "corpus", ACCESSION_A).read_bytes() == TEXT_A.encode()
    assert all(filing.pin for filing in load_manifest(manifest).filings)
    assert "Downloaded 2, pinned 2" in capsys.readouterr().out


def test_corpus_fetch_without_the_secret_exits_2_and_fetches_nothing(workspace, capsys):
    def unavailable(names):
        raise SecretsUnavailable("cannot read the secrets SEC_USER_AGENT")

    fetcher = FakeFetcher({})

    code = run(workspace, "corpus", "fetch", fetcher_factory=fetcher_factory(fetcher),
               resolve_secret_values=unavailable)

    assert code == 2
    assert "SEC_USER_AGENT" in capsys.readouterr().err
    assert fetcher.requests == []


def test_corpus_verify_exits_0_for_a_matching_corpus(workspace, capsys):
    assert run(workspace, "corpus", "verify") == 0
    assert "matches" in capsys.readouterr().out


def test_corpus_verify_exits_1_and_names_the_filing_that_changed(workspace, capsys):
    raw_path(workspace["corpus_root"], ACCESSION_A).write_bytes(b"changed")

    code = run(workspace, "corpus", "verify")

    assert code == 1
    assert f"{ACCESSION_A}: the raw bytes differ" in capsys.readouterr().out


def test_reanchor_exits_0_when_every_quote_is_placed(workspace, capsys):
    case = retrieval_case(evidence=[{"alternatives": [span(ACCESSION_A, TEXT_A, "Cash")]}])
    write_cases(workspace["cases"], retrieval=[case])

    code = run(workspace, "reanchor", parser=corpus_parser(lambda text: "# " + text, "parser-2"))

    assert code == 0
    assert "moved R1 evidence.0.alternatives.0" in capsys.readouterr().out


def test_reanchor_exits_1_and_lists_a_quote_it_could_not_place(workspace, capsys):
    case = retrieval_case(evidence=[{"alternatives": [span(ACCESSION_A, TEXT_A, "Cash")]}])
    write_cases(workspace["cases"], retrieval=[case])

    code = run(workspace, "reanchor",
               parser=corpus_parser(lambda text: text.replace("Cash", "Money"), "parser-2"))

    assert code == 1
    assert "not placed: R1 evidence.0.alternatives.0 (not_found)" in capsys.readouterr().out


def test_an_invalid_case_file_exits_2_naming_the_field(workspace, capsys):
    write_cases(workspace["cases"], companies=[companies_case(expected_cik="12")])

    code = run(workspace, "review-cases")

    assert code == 2
    assert "companies.jsonl:1: expected_cik" in capsys.readouterr().err


def test_an_unknown_setting_exits_2(workspace, capsys):
    document = json.loads(workspace["settings"].read_text(encoding="utf-8"))
    document["surprise"] = True
    workspace["settings"].write_text(json.dumps(document), encoding="utf-8")

    assert run(workspace, "corpus", "verify") == 2
    assert "surprise" in capsys.readouterr().err


def test_an_unforeseen_error_exits_2_without_printing_its_message(workspace, capsys):
    secret = "secret-value-4711"

    def explode(names):
        raise RuntimeError(secret)

    code = run(workspace, "corpus", "fetch", resolve_secret_values=explode)

    assert code == 2
    error = capsys.readouterr().err
    assert "unexpected RuntimeError" in error
    assert "secret-value-4711" not in error


# ---------------------------------------------------------------- approve and review


def test_approve_cases_records_the_current_content_and_nothing_else(workspace, capsys):
    first, second = retrieval_case(), retrieval_case(id="R2")
    write_cases(workspace["cases"], retrieval=[first, second])

    code = run(workspace, "approve-cases", "R2", today=lambda: __import__("datetime").date(2026, 12, 9))

    assert code == 0
    approvals = json.loads((workspace["cases"] / "approvals.json").read_text(encoding="utf-8"))
    assert list(approvals["approvals"]) == ["R2"]
    assert approvals["approvals"]["R2"]["date"] == "2026-12-09"
    loaded = load_cases(workspace["cases"], frozen(workspace["manifest"], workspace["corpus_root"],
                                                   workspace["parser"]))
    assert {item.id: item.approval_state for item in loaded.cases} == {
        "R1": "unapproved",
        "R2": "approved",
    }


def test_approve_cases_with_an_unknown_id_exits_2_and_writes_nothing(workspace, capsys):
    write_cases(workspace["cases"], retrieval=[retrieval_case()])
    approvals = workspace["cases"] / "approvals.json"
    assert not approvals.exists()

    assert run(workspace, "approve-cases", "R1", "R9") == 2

    assert "R9" in capsys.readouterr().err
    assert not approvals.exists()


def test_a_case_is_not_approvable_while_its_quote_does_not_match(workspace, capsys):
    wrong = retrieval_case(
        evidence=[{"alternatives": [span(ACCESSION_A, TEXT_A, "Cash") | {"quote": "Cask"}]}]
    )
    write_cases(workspace["cases"], retrieval=[wrong])

    assert run(workspace, "approve-cases", "R1") == 2
    assert not (workspace["cases"] / "approvals.json").exists()


def test_review_cases_writes_every_field_and_the_text_read_from_the_corpus(workspace, capsys):
    two_places = retrieval_case(
        question="How much did revenue grow?",
        tags=["table"],
        evidence=[
            {
                "alternatives": [
                    span(ACCESSION_A, TEXT_A, "Revenue grew 5 percent"),
                    span(ACCESSION_A, TEXT_A, "Cash was $40 million"),
                ]
            }
        ],
    )
    write_cases(
        workspace["cases"],
        retrieval=[two_places],
        facts=[facts_case()],
        companies=[companies_case()],
    )

    code = run(workspace, "review-cases")

    assert code == 0
    document = (workspace["tmp"] / "reports" / "case-review" / "review.md").read_text(
        encoding="utf-8"
    )
    for expected in (
        "### R1", "### F1", "### C1", "How much did revenue grow?", "tuning", "table",
        "Item 1, alternative 1", "Item 1, alternative 2",
        "Revenue grew 5 percent", "Cash was $40 million",
        "200000000", "2024-12-31", "acme", "0000000001",
        "never approved",
    ):
        assert expected in document


def test_the_review_shows_the_corpus_text_at_the_offsets_not_the_stored_quote(workspace):
    write_cases(workspace["cases"], retrieval=[retrieval_case()])
    corpus = frozen(workspace["manifest"], workspace["corpus_root"], workspace["parser"])
    loaded = load_cases(workspace["cases"], corpus)

    class OtherText:
        accessions = corpus.accessions

        def parsed_text(self, accession):
            return corpus.parsed_text(accession).upper()

    document = render_review(loaded.cases, OtherText())

    assert "REVENUE GREW 5 PERCENT" in document  # what the corpus says at the offsets
    assert "\nRevenue grew 5 percent\n" not in document.split("read from the frozen corpus:")[1]


def test_review_cases_can_be_narrowed_by_id_and_kind(workspace, capsys):
    write_cases(workspace["cases"], retrieval=[retrieval_case()], companies=[companies_case()])

    assert run(workspace, "review-cases", "--kinds", "companies") == 0
    document = (workspace["tmp"] / "reports" / "case-review" / "review.md").read_text(
        encoding="utf-8"
    )
    assert "### C1" in document and "### R1" not in document

    assert run(workspace, "review-cases", "R9") == 2


def test_review_cases_states_the_approval_of_each_case(workspace):
    approved, changed = retrieval_case(), retrieval_case(id="R2")
    write_cases(workspace["cases"], retrieval=[approved, changed])
    assert run(workspace, "approve-cases", "R1", "R2") == 0
    write_cases(workspace["cases"], retrieval=[approved, changed | {"question": "Other?"}])

    assert run(workspace, "review-cases") == 0

    document = (workspace["tmp"] / "reports" / "case-review" / "review.md").read_text(
        encoding="utf-8"
    )
    assert "Without an approval of their current content: 1 (R2)." in document
    assert "changed after the approval of" in document
