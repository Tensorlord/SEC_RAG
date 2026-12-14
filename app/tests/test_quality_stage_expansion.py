"""Stage expansion keeps earlier size buckets and chunks; new documents use the original thresholds.

Each scenario is a small synthetic frozen corpus built in the test: a valid first stage and a
valid expansion, and every negative case is the valid expansion with one change. Expected
outcomes follow the stated rule: documents of the previous stage keep their recorded bucket;
a new document is long iff its raw bytes are at least the smallest raw size of an earlier long
document of the same form. No network, model or ambient settings are used.
"""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from sec_rag.bulk import evaluation, quality_corpus, quality_run

CONFIG = Path(__file__).parents[1] / "config" / "bulk"
PROTOCOL = CONFIG / "quality_protocol.v2.json"
PAIRED = Path(__file__).parent / "fixtures" / "bulk_quality" / "paired_dataset.v1.json"
ARCHIVE_PREFIX = "https://www.sec.gov/Archives/edgar/data/"

# 10-K documents A (100 bytes, short) and B (300 bytes, long) form the first stage; the smallest
# long 10-K is therefore 300 bytes, whatever documents are added later.
FIRST_STAGE = [("A", 100), ("B", 300)]
EXPANSION = [("C", 299), ("D", 300), ("E", 10_000)]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value) -> str:
    path.write_text(json.dumps(value), encoding="utf-8")
    return sha256(path.read_bytes())


def build_world(
    tmp_path: Path,
    name: str,
    documents,
    *,
    stage_index: int,
    evidence=None,
    sampled=None,
    forms=None,
):
    """Write a synthetic frozen corpus, packet and catalog; return the loaded run profile."""
    root = tmp_path / name
    root.mkdir(exist_ok=True)
    sources, catalog_chunks = [], []
    for position, (letter, raw_bytes) in enumerate(documents):
        accession = f"0000000000-26-00000{position}-{letter}"
        text = f"Revenue of document {letter} was {raw_bytes} units."
        chunk = {
            "chunk_id": f"chunk-{letter}",
            "accession": accession,
            "text": text,
            "text_start": 0,
            "text_end": len(text),
            "source_url": f"{ARCHIVE_PREFIX}{letter}/doc.htm",
            "source_sha256": sha256(letter.encode()),
            "section_id": f"{accession}/section/0",
            "section_title": "Item 7",
            "parser_version": "parser-under-test",
            "chunker_version": "chunker-under-test",
            "metadata": {
                "accession": accession,
                "form": (forms or {}).get(letter, "10-K"),
                "filed_date": "2026-03-01",
                "cik": f"000000000{position}",
                "report_period": "2025-12-31",
                "bundle_id": accession,
                "amendment_relationship": {"related_accessions": []},
            },
        }
        archive = root / f"{letter}.json"
        archive_sha = write_json(archive, [chunk])
        sources.append(
            {
                "accession": accession,
                "form": (forms or {}).get(letter, "10-K"),
                "filed_date": "2026-03-01",
                "primary_url": chunk["source_url"],
                "raw_bytes": raw_bytes,
                "raw_sha256": chunk["source_sha256"],
                "chunk_archive_path": str(archive),
                "chunk_archive_sha256": archive_sha,
                "common_chunks": 1,
            }
        )
        catalog_chunks.append({"chunk_id": chunk["chunk_id"], "text": text})
    manifest = {
        "corpus_version": name,
        "failures": [],
        "complete": True,
        "raw_sources": sources,
    }
    manifest_sha = write_json(root / "corpus_manifest.json", manifest)
    catalog_sha = write_json(
        root / "catalog.json",
        {"source_corpus_manifest_sha256": manifest_sha, "chunks": catalog_chunks},
    )
    sampled = sampled or {"A": "short", "B": "long"}
    strata = {
        "10-K": {
            s["accession"]: sampled[s["accession"][-1]]
            for s in sources
            if s["accession"][-1] in sampled
        }
    }
    packet = {
        "corpus_binding": {
            "source_corpus_manifest_sha256": manifest_sha,
            "corpus_catalog_sha256": catalog_sha,
        },
        "protocol": {"sha256": sha256(PROTOCOL.read_bytes())},
        "source_batch": {"raw_size_strata_by_form": strata},
        "queries": [
            {
                "query_id": f"q-{s['accession'][-1]}",
                "accession": s["accession"],
                "cluster_id": f"000000000{index}/2025-12-31",
            }
            for index, s in enumerate(sources)
        ],
    }
    packet_sha = write_json(root / "packet.json", packet)
    raw_profile = {
        "schema_version": 1,
        "profile_id": f"stage-expansion-test-{name}",
        "evidence_kind": "synthetic_test_only",
        "stage_index": stage_index,
        "protocol": str(PROTOCOL),
        "corpus_manifest": {"path": str(root / "corpus_manifest.json"), "sha256": manifest_sha},
        "review_packet": {"path": str(root / "packet.json"), "sha256": packet_sha},
        "review_catalog": {"path": str(root / "catalog.json"), "sha256": catalog_sha},
        "corpus_adapter": {
            "cluster_id_fields": ["cik", "report_period"],
            "cluster_id_separator": "/",
            "table_cell_separator": "\t",
            "non_sampled_size_rule": "long_if_at_least_smallest_sampled_long_of_same_form",
            "required_source_url_prefix": "https://www.sec.gov/Archives/",
            **({"previous_stage_evidence": evidence} if evidence else {}),
        },
        "output_root": None,
        "candidates": [
            {"name": "m", "kind": "local", "config": "m.json", "expected_fingerprint_sha256": "0"}
        ],
        "baseline": {"name": "baseline", "kind": "openai"},
        "hybrid": {"filters": {}},
    }
    return root, raw_profile


def load_world(tmp_path, name, documents, **kwargs):
    root, raw = build_world(tmp_path, name, documents, **kwargs)
    return root, raw, quality_run.load_profile(root / "profile.json", override=raw)


def first_stage_evidence(tmp_path, documents=FIRST_STAGE, sampled=None):
    """Previous-stage evidence exactly as a frozen run leaves it: run corpus plus stage report."""
    root, _, profile = load_world(tmp_path, "first", documents, stage_index=0, sampled=sampled)
    corpus = quality_corpus.build_corpus(profile)
    report = {"chunk_spec_sha256": {c["chunk_id"]: evaluation.digest(c) for c in corpus["chunks"]}}
    return corpus, {
        "run_corpus": {
            "path": str(root / "run_corpus.json"),
            "sha256": write_json(root / "run_corpus.json", corpus),
        },
        "stage_report": {
            "path": str(root / "report.json"),
            "sha256": write_json(root / "report.json", report),
        },
    }


def expanded_corpus(tmp_path, evidence, documents=None, stage_index=1, forms=None):
    _, _, profile = load_world(
        tmp_path,
        "expansion",
        documents or FIRST_STAGE + EXPANSION,
        stage_index=stage_index,
        evidence=evidence,
        forms=forms,
    )
    return quality_corpus.build_corpus(profile)


def buckets(corpus):
    return {
        chunk["chunk_id"].removeprefix("chunk-"): chunk["size_bucket"] for chunk in corpus["chunks"]
    }


def test_expansion_keeps_earlier_buckets_and_buckets_new_documents_by_the_original_threshold(
    tmp_path,
):
    first, evidence = first_stage_evidence(tmp_path)
    assert buckets(first) == {"A": "short", "B": "long"}
    corpus = expanded_corpus(tmp_path, evidence)
    assert buckets(corpus) == {"A": "short", "B": "long", "C": "short", "D": "long", "E": "long"}
    basis = corpus["size_bucket_basis"]
    assert basis["thresholds_by_form"] == {"10-K": 300}
    assert basis["previous_stage_documents"] == 2
    assert {
        key[-1]: (value["raw_bytes"], value["threshold_bytes"], value["size_bucket"])
        for key, value in basis["new_documents"].items()
    } == {"C": (299, 300, "short"), "D": (300, 300, "long"), "E": (10_000, 300, "long")}
    earlier = {c["chunk_id"]: c for c in first["chunks"]}
    assert all(
        chunk == earlier[chunk["chunk_id"]]
        for chunk in corpus["chunks"]
        if chunk["chunk_id"] in earlier
    )


def test_first_stage_corpus_carries_no_size_basis(tmp_path):
    first, _ = first_stage_evidence(tmp_path)
    assert "size_bucket_basis" not in first


def test_earlier_chunks_stay_exactly_what_the_stage_report_froze(tmp_path):
    first, evidence = first_stage_evidence(tmp_path)
    frozen = json.loads(Path(evidence["stage_report"]["path"]).read_text(encoding="utf-8"))[
        "chunk_spec_sha256"
    ]
    corpus = expanded_corpus(tmp_path, evidence)
    now = {c["chunk_id"]: evaluation.digest(c) for c in corpus["chunks"]}
    assert all(now[key] == value for key, value in frozen.items())
    altered = deepcopy(corpus["chunks"][0])
    altered["text"] += " (edited)"
    assert evaluation.digest(altered) != frozen[altered["chunk_id"]]


def test_missing_previous_stage_evidence_fails_closed(tmp_path):
    _, evidence = first_stage_evidence(tmp_path)
    with pytest.raises(ValueError, match="requires previous stage evidence"):
        expanded_corpus(tmp_path, None)
    Path(evidence["run_corpus"]["path"]).unlink()
    with pytest.raises(ValueError, match="previous stage evidence is unavailable"):
        expanded_corpus(tmp_path, evidence)


def test_altered_previous_stage_evidence_fails_closed(tmp_path):
    corpus, evidence = first_stage_evidence(tmp_path)
    changed = deepcopy(corpus)
    changed["chunks"][0]["size_bucket"] = "long"
    # Digest pin still names the original file: any edit is refused.
    Path(evidence["run_corpus"]["path"]).write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        expanded_corpus(tmp_path, evidence)
    # Re-pinned edit: the stage report no longer reproduces from the edited chunks.
    evidence["run_corpus"]["sha256"] = sha256(Path(evidence["run_corpus"]["path"]).read_bytes())
    with pytest.raises(ValueError, match="does not reproduce the chunks"):
        expanded_corpus(tmp_path, evidence)


def test_expansion_must_keep_every_earlier_document(tmp_path):
    _, evidence = first_stage_evidence(tmp_path)
    with pytest.raises(ValueError, match="dropped documents"):
        expanded_corpus(tmp_path, evidence, documents=[("A", 100), *EXPANSION])


def test_new_document_of_a_form_without_an_earlier_long_document_is_refused(tmp_path):
    _, evidence = first_stage_evidence(tmp_path)
    with pytest.raises(ValueError, match="no earlier long 10-Q document"):
        expanded_corpus(tmp_path, evidence, forms={"E": "10-Q"})


def test_first_stage_refuses_previous_stage_evidence(tmp_path):
    _, evidence = first_stage_evidence(tmp_path)
    with pytest.raises(ValueError, match="no previous stage evidence"):
        expanded_corpus(tmp_path, evidence, documents=FIRST_STAGE, stage_index=0)


# --------------------------------------------------------------------------- freeze guard


def clone_bundles(case: dict) -> tuple[dict, dict]:
    """A 16-bundle corpus/gold made of the fixture's 8 bundles plus 8 renamed copies."""
    corpus, gold = deepcopy(case["corpus"]), deepcopy(case["gold"])
    queried = {query["cluster_id"] for query in gold["queries"]}
    new_chunks, new_queries = [], []
    ids = {}
    for chunk in corpus["chunks"]:
        if chunk["cluster_id"] in queried:
            copy = deepcopy(chunk)
            ids[chunk["chunk_id"]] = f"extra-{chunk['chunk_id']}"
            copy.update(
                chunk_id=ids[chunk["chunk_id"]],
                accession=f"extra-{chunk['accession']}",
                cluster_id=f"extra-{chunk['cluster_id']}",
                issuer_id=f"extra-{chunk['issuer_id']}",
                amendment_of=f"extra-{chunk['amendment_of']}" if chunk["amendment_of"] else None,
            )
            new_chunks.append(copy)
    for query in gold["queries"]:
        copy = deepcopy(query)
        copy.update(
            query_id=f"extra-{query['query_id']}",
            cluster_id=f"extra-{query['cluster_id']}",
            relevant_chunk_ids=[ids[key] for key in query["relevant_chunk_ids"]],
            superseded_chunk_ids=[ids[key] for key in query["superseded_chunk_ids"]],
            preferred_accession=f"extra-{query['preferred_accession']}"
            if query["preferred_accession"]
            else None,
            superseded_accessions=[f"extra-{key}" for key in query["superseded_accessions"]],
            evidence=[{**item, "chunk_id": ids[item["chunk_id"]]} for item in query["evidence"]],
        )
        new_queries.append(copy)
    corpus["chunks"] += new_chunks
    gold["queries"] += new_queries
    return corpus, gold


def rebind_reviews(corpus: dict, gold: dict) -> None:
    for query in gold["queries"]:
        query["review"]["corpus_sha256"] = evaluation.digest(corpus)


def stage_report_for(protocol, corpus, gold) -> dict:
    """The frozen facts a stage-1 report carries for every question and chunk it scored."""
    return {
        "report_kind": "candidate_stage_report",
        "stage_action": "expand",
        "clusters": 8,
        "protocol_sha256": evaluation.digest(protocol),
        "query_ids": [q["query_id"] for q in gold["queries"]],
        "cluster_ids": sorted({q["cluster_id"] for q in gold["queries"]}),
        "query_spec_sha256": {
            q["query_id"]: evaluation.digest({k: v for k, v in q.items() if k != "review"})
            for q in gold["queries"]
        },
        "chunk_spec_sha256": {c["chunk_id"]: evaluation.digest(c) for c in corpus["chunks"]},
    }


def expansion_freeze_case():
    case = json.loads(PAIRED.read_text(encoding="utf-8"))
    protocol = evaluation.load_protocol(PROTOCOL)
    first_corpus, first_gold = case["corpus"], case["gold"]
    history = [stage_report_for(protocol, first_corpus, first_gold)]
    corpus, gold = clone_bundles(case)
    rebind_reviews(corpus, gold)
    return protocol, corpus, gold, case["models"], history


def test_valid_expansion_freezes_with_earlier_chunks_and_questions_unchanged():
    protocol, corpus, gold, models, history = expansion_freeze_case()
    receipt = evaluation.freeze(protocol, corpus, gold, models, history)
    assert receipt["coverage"]["clusters"] == 16


def test_expansion_that_alters_an_earlier_chunk_still_refuses():
    protocol, corpus, gold, models, history = expansion_freeze_case()
    edited = next(c for c in corpus["chunks"] if c["chunk_id"] in history[0]["chunk_spec_sha256"])
    edited["size_bucket"] = "long" if edited["size_bucket"] == "short" else "short"
    rebind_reviews(corpus, gold)
    with pytest.raises(ValueError, match="expansion changed previously frozen"):
        evaluation.freeze(protocol, corpus, gold, models, history)


@pytest.mark.parametrize("field", ["question", "superseded_accessions"])
def test_expansion_that_alters_an_earlier_question_or_judgment_still_refuses(field):
    protocol, corpus, gold, models, history = expansion_freeze_case()
    earlier = next(q for q in gold["queries"] if q["query_id"] in history[0]["query_spec_sha256"])
    if field == "question":
        earlier["question"] += " (reworded after the stage was frozen)"
    else:
        earlier[field] = [*earlier[field], "accession-added-after-freeze"]
    rebind_reviews(corpus, gold)
    with pytest.raises(ValueError, match="expansion changed previously frozen"):
        evaluation.freeze(protocol, corpus, gold, models, history)
