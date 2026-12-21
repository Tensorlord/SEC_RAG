"""The frozen corpus: fetch, pin, verify and reanchor."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import pytest

from sec_rag.case_approval import content_sha256
from sec_rag.pipeline_eval.cases import load_cases, read_case_records
from sec_rag.pipeline_eval.corpus import (
    CorpusError,
    FrozenCorpus,
    fetch_corpus,
    filing_request,
    load_manifest,
    production_parser,
    raw_path,
    reanchor,
    verify_corpus,
)
from tests.pipeline_eval_support import (
    ACCESSION_A,
    ACCESSION_B,
    TEXT_A,
    TEXT_B,
    FakeFetcher,
    corpus_parser,
    freeze_corpus,
    frozen,
    manifest_entry,
    retrieval_case,
    span,
    write_cases,
    write_manifest_file,
)

REPOSITORY = Path(__file__).resolve().parents[2]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def problems(findings):
    return [(finding.accession, finding.problem) for finding in findings]


# ---------------------------------------------------------------- fetch


def test_fetch_writes_the_bytes_and_the_pin_outside_the_repository(tmp_path):
    cases_directory = tmp_path / "cases"
    manifest = write_manifest_file(cases_directory)
    corpus_root = tmp_path / "corpus"
    fetcher = FakeFetcher({ACCESSION_A: TEXT_A.encode(), ACCESSION_B: TEXT_B.encode()})

    result = asyncio.run(
        fetch_corpus(manifest, corpus_root, fetcher, corpus_parser(version="parser-7"))
    )

    assert result.fetched == result.pinned == (ACCESSION_A, ACCESSION_B)
    assert raw_path(corpus_root, ACCESSION_A).read_bytes() == TEXT_A.encode()
    assert raw_path(corpus_root, ACCESSION_B).read_bytes() == TEXT_B.encode()
    pins = {filing.accession: filing.pin for filing in load_manifest(manifest).filings}
    # The identity function parses the text as it is, so the parsed text is the raw text.
    assert pins[ACCESSION_A].model_dump() == {
        "raw_sha256": sha(TEXT_A.encode()),
        "parsed_sha256": sha(TEXT_A.encode()),
        "parser_version": "parser-7",
    }
    assert pins[ACCESSION_B].raw_sha256 == sha(TEXT_B.encode())
    # What was written lies outside the repository; the manifest holds hashes, not the text.
    assert REPOSITORY not in corpus_root.resolve().parents
    assert TEXT_A not in manifest.read_text(encoding="utf-8")


def test_fetch_sends_the_job_request_of_the_filing(tmp_path):
    manifest = write_manifest_file(tmp_path / "cases", (ACCESSION_A,))
    fetcher = FakeFetcher({ACCESSION_A: TEXT_A.encode()})

    asyncio.run(fetch_corpus(manifest, tmp_path / "corpus", fetcher, corpus_parser()))

    assert fetcher.requests == [
        {
            "accession": ACCESSION_A,
            "cik": "0000000001",
            "form": "10-K",
            "year": 2024,
            "primary_document": "filing.htm",
            "source_url": f"https://www.sec.gov/Archives/edgar/data/1/{ACCESSION_A}/filing.htm",
        }
    ]


def test_a_frozen_filing_is_not_fetched_again(tmp_path):
    cases_directory, manifest, corpus_root, parser = freeze_corpus(tmp_path)
    fetcher = FakeFetcher({})

    result = asyncio.run(fetch_corpus(manifest, corpus_root, fetcher, parser))

    assert fetcher.requests == []
    assert result.unchanged == (ACCESSION_A, ACCESSION_B)
    assert result.pinned == ()


def test_the_search_period_of_a_filing_survives_fetch_and_is_not_part_of_the_job_request(
    tmp_path,
):
    manifest = write_manifest_file(tmp_path / "cases")
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["filings"][0]["period"] = "2024-12-31"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    fetcher = FakeFetcher({ACCESSION_A: TEXT_A.encode(), ACCESSION_B: TEXT_B.encode()})

    asyncio.run(fetch_corpus(manifest, tmp_path / "corpus", fetcher, corpus_parser()))

    filings = load_manifest(manifest).filings
    assert [filing.period for filing in filings] == ["2024-12-31", None]
    assert "period" not in filing_request(filings[0])


def test_fetch_freezes_only_the_filings_added_since(tmp_path):
    cases_directory, manifest, corpus_root, parser = freeze_corpus(tmp_path, {ACCESSION_A: TEXT_A})
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["filings"].append(manifest_entry(ACCESSION_B))
    manifest.write_text(json.dumps(document), encoding="utf-8")
    fetcher = FakeFetcher({ACCESSION_B: TEXT_B.encode()})

    result = asyncio.run(fetch_corpus(manifest, corpus_root, fetcher, parser))

    assert [request["accession"] for request in fetcher.requests] == [ACCESSION_B]
    assert result.pinned == (ACCESSION_B,)


def test_a_document_served_differently_after_the_freeze_is_refused_and_not_written(tmp_path):
    cases_directory, manifest, corpus_root, parser = freeze_corpus(tmp_path)
    raw_path(corpus_root, ACCESSION_A).unlink()  # a new machine without the corpus root files
    fetcher = FakeFetcher({ACCESSION_A: (TEXT_A + " Amended.").encode()})

    with pytest.raises(CorpusError, match=ACCESSION_A):
        asyncio.run(fetch_corpus(manifest, corpus_root, fetcher, parser))

    assert not raw_path(corpus_root, ACCESSION_A).exists()


def test_a_failure_keeps_the_pins_of_the_filings_before_it(tmp_path):
    manifest = write_manifest_file(tmp_path / "cases")
    fetcher = FakeFetcher({ACCESSION_A: TEXT_A.encode(), ACCESSION_B: b"UNPARSABLE"})

    with pytest.raises(CorpusError, match=ACCESSION_B):
        asyncio.run(fetch_corpus(manifest, tmp_path / "corpus", fetcher, corpus_parser()))

    pins = {filing.accession: filing.pin for filing in load_manifest(manifest).filings}
    assert pins[ACCESSION_A] is not None
    assert pins[ACCESSION_B] is None


# ---------------------------------------------------------------- verify and the pin


def test_a_frozen_corpus_verifies(tmp_path):
    _, manifest, corpus_root, parser = freeze_corpus(tmp_path)

    assert verify_corpus(manifest, corpus_root, parser) == ()


def test_verify_detects_a_changed_raw_byte(tmp_path):
    _, manifest, corpus_root, parser = freeze_corpus(tmp_path)
    path = raw_path(corpus_root, ACCESSION_B)
    raw = bytearray(path.read_bytes())
    raw[0] ^= 0x01
    path.write_bytes(bytes(raw))

    findings = verify_corpus(manifest, corpus_root, parser)

    assert problems(findings) == [(ACCESSION_B, "raw_changed")]


def test_verify_detects_a_changed_parsed_text_and_names_reanchor(tmp_path):
    _, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    changed_parse = corpus_parser(lambda text: text.replace("Revenue", "Sales"))

    findings = verify_corpus(manifest, corpus_root, changed_parse)

    assert problems(findings) == [(ACCESSION_A, "parsed_text_changed")]
    assert "reanchor" in findings[0].message


def test_verify_detects_a_changed_parser_version_with_the_same_text(tmp_path):
    _, manifest, corpus_root, _ = freeze_corpus(tmp_path)

    findings = verify_corpus(manifest, corpus_root, corpus_parser(version="parser-2"))

    assert problems(findings) == [
        (ACCESSION_A, "parser_version_changed"),
        (ACCESSION_B, "parser_version_changed"),
    ]


def test_verify_reports_every_filing_not_only_the_first(tmp_path):
    _, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    raw_path(corpus_root, ACCESSION_A).unlink()

    findings = verify_corpus(manifest, corpus_root, corpus_parser(lambda text: text + "!"))

    assert problems(findings) == [
        (ACCESSION_A, "raw_missing"),
        (ACCESSION_B, "parsed_text_changed"),
    ]


def test_verify_reports_a_filing_without_a_pin(tmp_path):
    manifest = write_manifest_file(tmp_path / "cases", (ACCESSION_A,))

    findings = verify_corpus(manifest, tmp_path / "corpus", corpus_parser())

    assert problems(findings) == [(ACCESSION_A, "not_pinned")]


def test_the_pin_holds_exactly_raw_bytes_parsed_text_and_parser_version(tmp_path):
    _, manifest, _, _ = freeze_corpus(tmp_path, {ACCESSION_A: TEXT_A}, corpus_parser(str.upper))

    pin = load_manifest(manifest).filings[0].pin

    assert set(pin.model_dump()) == {"raw_sha256", "parsed_sha256", "parser_version"}
    assert pin.raw_sha256 == sha(TEXT_A.encode())
    assert pin.parsed_sha256 == sha(TEXT_A.upper().encode())  # the parse, not the raw bytes


def test_the_frozen_corpus_refuses_to_read_a_filing_that_moved(tmp_path):
    _, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    moved = FrozenCorpus(manifest, corpus_root, corpus_parser(lambda text: "# " + text))

    with pytest.raises(CorpusError, match="reanchor"):
        moved.parsed_text(ACCESSION_A)


def test_the_frozen_corpus_reads_the_pinned_parse(tmp_path):
    _, manifest, corpus_root, parser = freeze_corpus(tmp_path)

    corpus = frozen(manifest, corpus_root, parser)

    assert corpus.accessions == {ACCESSION_A, ACCESSION_B}
    assert corpus.parsed_text(ACCESSION_B) == TEXT_B


def test_the_production_parser_freezes_and_verifies_a_real_document(tmp_path):
    html = (
        b"<html><body><h1>Item 7. Management Discussion</h1>"
        b"<p>Revenue grew five percent in 2024.</p></body></html>"
    )
    manifest = write_manifest_file(tmp_path / "cases", (ACCESSION_A,))
    parser = production_parser()
    corpus_root = tmp_path / "corpus"

    asyncio.run(fetch_corpus(manifest, corpus_root, FakeFetcher({ACCESSION_A: html}), parser))

    assert verify_corpus(manifest, corpus_root, parser) == ()
    text = frozen(manifest, corpus_root, parser).parsed_text(ACCESSION_A)
    assert "Revenue grew five percent in 2024." in text
    pin = load_manifest(manifest).filings[0].pin
    assert pin.parser_version == "primary-body-v2"  # config/bulk/parsing.json
    assert pin.parsed_sha256 == sha(text.encode("utf-8"))
    assert pin.parsed_sha256 != pin.raw_sha256


# ---------------------------------------------------------------- reanchor


def case_with(case_id, accession, text, *quotes):
    return retrieval_case(
        id=case_id,
        filings=[accession],
        evidence=[{"alternatives": [span(accession, text, quote)]} for quote in quotes],
    )


def approvals_for(*cases):
    return {
        "version": 1,
        "approvals": {
            case["id"]: {"date": "2026-12-01", "content_sha256": content_sha256(case)}
            for case in cases
        },
    }


def shift_a(text):
    return "Preface. " + text if text.startswith("Item 7") else text


def alternative_offsets(directory, case_id):
    for record in read_case_records(directory):
        if record.case.id == case_id:
            return [
                (alternative.start, alternative.end)
                for item in record.case.evidence
                for alternative in item.alternatives
            ]


def test_reanchor_moves_a_quote_found_once_and_pins_the_new_parse(tmp_path):
    directory, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    case = case_with("R1", ACCESSION_A, TEXT_A, "Cash was $40 million")
    write_cases(directory, retrieval=[case])
    moved_parser = corpus_parser(shift_a, version="parser-2")
    old = alternative_offsets(directory, "R1")[0]

    result = reanchor(directory, manifest, corpus_root, moved_parser)

    shift = len("Preface. ")
    assert alternative_offsets(directory, "R1") == [(old[0] + shift, old[1] + shift)]
    assert [(m.case_id, m.old, m.new) for m in result.moved] == [
        ("R1", old, (old[0] + shift, old[1] + shift))
    ]
    assert result.unplaced == ()
    assert result.repinned == (ACCESSION_A, ACCESSION_B)  # the parser version moved for both
    # The new parse is pinned, and the cases are valid against it again.
    assert verify_corpus(manifest, corpus_root, moved_parser) == ()
    load_cases(directory, frozen(manifest, corpus_root, moved_parser))


def test_reanchor_refuses_a_quote_found_twice_and_a_quote_not_found(tmp_path):
    directory, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    case = case_with("R1", ACCESSION_A, TEXT_A, "Cash was", "Revenue grew 5 percent", "$200 million")
    write_cases(directory, retrieval=[case])
    before = (directory / "retrieval.jsonl").read_text(encoding="utf-8")

    # The new text repeats the text (so "Cash was" occurs twice) and drops "$200".
    def transform(text):
        text = text.replace("$200", "$2")
        return "Preface. " + text + " " + text if text.startswith("Item 7") else text

    result = reanchor(directory, manifest, corpus_root, corpus_parser(transform, "parser-2"))

    assert [(u.case_id, u.location, u.reason) for u in result.unplaced] == [
        ("R1", "evidence.0.alternatives.0", "found_more_than_once"),
        ("R1", "evidence.1.alternatives.0", "found_more_than_once"),
        ("R1", "evidence.2.alternatives.0", "not_found"),
    ]
    assert result.moved == ()
    assert (directory / "retrieval.jsonl").read_text(encoding="utf-8") == before


def test_reanchor_moves_what_it_can_and_lists_the_rest(tmp_path):
    directory, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    case = case_with("R1", ACCESSION_A, TEXT_A, "Cash was $40 million", "year end")
    write_cases(directory, retrieval=[case])

    result = reanchor(
        directory, manifest, corpus_root,
        corpus_parser(lambda t: ("Preface. " + t).replace("year end", "year-end"), "p2"),
    )

    assert [m.location for m in result.moved] == ["evidence.0.alternatives.0"]
    assert [u.location for u in result.unplaced] == ["evidence.1.alternatives.0"]


def test_reanchor_never_approves_and_leaves_the_approvals_file_alone(tmp_path):
    directory, manifest, corpus_root, parser = freeze_corpus(tmp_path)
    in_a = case_with("R1", ACCESSION_A, TEXT_A, "Cash was $40 million")
    in_b = case_with("R2", ACCESSION_B, TEXT_B, "one supplier")
    never = case_with("R3", ACCESSION_A, TEXT_A, "Revenue grew 5 percent")
    write_cases(directory, approvals=approvals_for(in_a, in_b), retrieval=[in_a, in_b, never])
    approvals_before = (directory / "approvals.json").read_bytes()
    moved_parser = corpus_parser(shift_a, version="parser-2")

    reanchor(directory, manifest, corpus_root, moved_parser)

    assert (directory / "approvals.json").read_bytes() == approvals_before
    loaded = load_cases(directory, frozen(manifest, corpus_root, moved_parser))
    assert {item.id: item.approval_state for item in loaded.cases} == {
        "R1": "changed",  # moved: its content is not the one the user approved
        "R2": "approved",  # its filing did not change
        "R3": "unapproved",
    }
    assert not any(item.gates for item in loaded.cases if item.id in ("R1", "R3"))


def test_reanchor_does_not_create_an_approvals_file(tmp_path):
    directory, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    write_cases(directory, retrieval=[case_with("R1", ACCESSION_A, TEXT_A, "Cash")])

    reanchor(directory, manifest, corpus_root, corpus_parser(shift_a, "parser-2"))

    assert not (directory / "approvals.json").exists()


def test_reanchor_leaves_a_span_that_is_still_valid_where_it_is(tmp_path):
    directory, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    case = case_with("R1", ACCESSION_A, TEXT_A, "Cash was $40 million")
    write_cases(directory, approvals=approvals_for(case), retrieval=[case])
    before = (directory / "retrieval.jsonl").read_bytes()
    appended = corpus_parser(lambda text: text + " Appendix.", "parser-2")

    result = reanchor(directory, manifest, corpus_root, appended)

    assert result.moved == () and result.unplaced == ()
    assert result.repinned == (ACCESSION_A, ACCESSION_B)
    assert (directory / "retrieval.jsonl").read_bytes() == before
    assert verify_corpus(manifest, corpus_root, appended) == ()


def test_reanchor_changes_only_the_offsets_of_the_cases_it_moves(tmp_path):
    directory, manifest, corpus_root, _ = freeze_corpus(tmp_path)
    moved = case_with("R1", ACCESSION_A, TEXT_A, "Cash was $40 million")
    other = retrieval_case(id="R2", question="Wie viel Umsatz?", language="pl",
                           filings=[ACCESSION_B],
                           evidence=[{"alternatives": [span(ACCESSION_B, TEXT_B, "one supplier")]}])
    facts = {"id": "F1", "request": {"company": "A", "concept": "Revenues", "period": "FY2024"},
             "expected_status": "no_match", "gating": True}
    write_cases(directory, retrieval=[moved, other], facts=[facts])
    expected = json.loads(json.dumps(moved))
    shift = len("Preface. ")
    for key in ("start", "end"):
        expected["evidence"][0]["alternatives"][0][key] += shift

    reanchor(directory, manifest, corpus_root, corpus_parser(shift_a, "parser-2"))

    lines = (directory / "retrieval.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [expected, other]
    assert json.loads((directory / "facts.jsonl").read_text(encoding="utf-8")) == facts


def test_reanchor_refuses_a_corpus_whose_raw_bytes_changed(tmp_path):
    directory, manifest, corpus_root, parser = freeze_corpus(tmp_path)
    raw_path(corpus_root, ACCESSION_A).write_bytes(b"something else")
    manifest_before = manifest.read_bytes()

    with pytest.raises(CorpusError, match="raw bytes differ"):
        reanchor(directory, manifest, corpus_root, parser)

    assert manifest.read_bytes() == manifest_before
