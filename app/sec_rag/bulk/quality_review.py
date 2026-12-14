"""Validated ingestion of the human gold review.

The reviewer returns one or more human-authored JSON decision files keyed by
question ID (staged approval is allowed). Files are applied in the order given,
which must be chronological; a later decision for a question supersedes the
earlier one and every decision is kept in ``review_history``. Each file binds
the exact review packet, catalog and frozen corpus manifest digests and names a
human reviewer, review date and evidence reference. Nothing here infers a
relevance judgment: undecided questions stay ``proposed`` and block freezing.

The emitted gold file is the evaluation harness shape consumed by ``freeze``;
each approved question's review record binds the digest of the adapted
evaluation corpus (in addition to the frozen manifest digest the human saw).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from sec_rag.bulk import evaluation
from sec_rag.bulk.quality_corpus import (
    build_corpus,
    evaluation_settings,
    load_bound_artifacts,
    read_json,
)

DECISION_FILE_KIND = "secrag_gold_review_decisions"
DECISIONS = ("accept_proposed", "replace_with_ids", "reject")
AMENDMENT_HANDLING = ("amendment_supersedes_original", "no_supersession")
SYNTHETIC_MARKER = "SYNTHETIC"


def review_template(profile: dict) -> dict:
    """Blank decision file for the bound packet; every human field is empty."""
    packet = load_bound_artifacts(profile)["packet"]
    decisions = []
    for query in packet["queries"]:
        candidate = query.get("amendment_review_candidate")
        decisions.append(
            {
                "query_id": query["query_id"],
                "question_reference": query["question"],
                "form_reference": query["form"],
                "proposed_relevant_chunk_ids_reference": query["proposed_relevant_chunk_ids"],
                "amendment_review": None
                if candidate is None
                else {
                    "amendment_accession": candidate["amendment_accession"],
                    "original_accession": candidate["original_accession"],
                },
                "decision": None,
                "relevant_chunk_ids": [],
                "evidence_quotes": {},
                "amendment_handling": None,
                "preferred_accession": None,
                "superseded_accessions": [],
                "superseded_chunk_ids": [],
                "notes": None,
            }
        )
    return {
        "schema_version": 1,
        "decision_file_kind": DECISION_FILE_KIND,
        "instructions": [
            "Fill this file only after a human has read the cited source passages in the review packet.",
            "Set reviewer.name, reviewer.kind='human', review_date (YYYY-MM-DD) and evidence_reference.",
            "Per question set decision to accept_proposed, replace_with_ids or reject; leave null to keep it pending.",
            "accept_proposed: relevant_chunk_ids must equal proposed_relevant_chunk_ids_reference.",
            "replace_with_ids: list every chunk ID judged relevant; IDs without packet evidence need an exact quote in evidence_quotes.",
            "reject: relevant_chunk_ids stays empty (question excluded).",
            "Amendment questions: amendment_handling = amendment_supersedes_original (preferred_accession = amendment, superseded_accessions = [original], superseded_chunk_ids = original chunk IDs) or no_supersession.",
            "Reference fields ending in _reference and amendment_review are ignored on apply.",
        ],
        "synthetic_test_only": profile["evidence_kind"] == "synthetic_test_only",
        "packet_sha256": profile["review_packet"]["sha256"],
        "catalog_sha256": profile["review_catalog"]["sha256"],
        "corpus_manifest_sha256": profile["corpus_manifest"]["sha256"],
        "reviewer": {"name": None, "kind": None},
        "review_date": None,
        "evidence_reference": None,
        "decisions": decisions,
    }


def _nonempty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _header(document: dict, profile: dict) -> date:
    if (
        document.get("schema_version") != 1
        or document.get("decision_file_kind") != DECISION_FILE_KIND
    ):
        raise ValueError(f"decision_file_kind must be {DECISION_FILE_KIND} with schema_version 1")
    synthetic = document.get("synthetic_test_only")
    if not isinstance(synthetic, bool):
        raise ValueError("synthetic_test_only must be true or false")
    if synthetic != (profile["evidence_kind"] == "synthetic_test_only"):
        raise ValueError("synthetic_test_only does not match the run profile evidence kind")
    for key, pin, label in (
        ("packet_sha256", profile["review_packet"]["sha256"], "packet digest"),
        ("catalog_sha256", profile["review_catalog"]["sha256"], "catalog digest"),
        ("corpus_manifest_sha256", profile["corpus_manifest"]["sha256"], "corpus manifest digest"),
    ):
        if document.get(key) != pin:
            raise ValueError(
                f"{label} mismatch: decisions were not made against the bound review artifacts"
            )
    reviewer = document.get("reviewer") or {}
    if reviewer.get("kind") != "human":
        raise ValueError("reviewer kind must be human")
    if not _nonempty(reviewer.get("name")):
        raise ValueError("reviewer name is required")
    if not synthetic and SYNTHETIC_MARKER in reviewer["name"].upper():
        raise ValueError("a synthetic reviewer cannot approve actual gold")
    try:
        reviewed = date.fromisoformat(document.get("review_date"))
    except (TypeError, ValueError):
        raise ValueError("review date must be an ISO YYYY-MM-DD date") from None
    if reviewed > datetime.now(UTC).date():
        raise ValueError("review date is in the future")
    if not _nonempty(document.get("evidence_reference")):
        raise ValueError("evidence reference is required")
    return reviewed


def _evidence(item: dict, query: dict, ids: list[str], by_id: dict) -> list[dict]:
    quotes = item.get("evidence_quotes") or {}
    if not isinstance(quotes, dict) or not set(quotes) <= set(ids):
        raise ValueError(f"{query['query_id']}: evidence quotes name unlisted chunk IDs")
    proposed = {entry["chunk_id"]: entry for entry in query.get("proposed_candidate_evidence", [])}
    evidence = []
    for chunk_id in ids:
        chunk = by_id[chunk_id]
        quote = quotes.get(chunk_id)
        origin = "reviewer_supplied"
        if quote is None:
            entry = proposed.get(chunk_id)
            if entry is None:
                raise ValueError(
                    f"{query['query_id']}: chunk ID {chunk_id} needs an exact evidence quote"
                )
            start, end = entry["anchor_intersection_offsets"]
            if (
                entry["chunk_text_offsets"] != [chunk["text_start"], chunk["text_end"]]
                or not chunk["text_start"] <= start < end <= chunk["text_end"]
                or entry["source_url"] != chunk["source_url"]
                or entry["source_sha256"] != chunk["source_sha256"]
            ):
                raise ValueError(
                    f"{query['query_id']}: packet evidence for {chunk_id} is inconsistent with the catalog"
                )
            quote = chunk["text"][start - chunk["text_start"] : end - chunk["text_start"]]
            origin = "packet_anchor_intersection"
        if not _nonempty(quote) or quote not in chunk["text"]:
            raise ValueError(
                f"{query['query_id']}: evidence quote for {chunk_id} does not occur in the chunk text"
            )
        evidence.append(
            {
                "chunk_id": chunk_id,
                "quote": quote,
                "source_url": chunk["source_url"],
                "source_sha256": chunk["source_sha256"],
                "quote_origin": origin,
            }
        )
    return evidence


def _amendment(item: dict, query: dict, ids: list[str], by_id: dict) -> dict:
    handling = item.get("amendment_handling")
    preferred = item.get("preferred_accession")
    superseded = item.get("superseded_accessions") or []
    superseded_ids = item.get("superseded_chunk_ids") or []
    candidate = query.get("amendment_review_candidate")
    qid = query["query_id"]
    if candidate is None:
        if handling is not None or preferred is not None or superseded or superseded_ids:
            raise ValueError(f"{qid}: amendment handling applies only to amendment questions")
        return {
            "preferred_accession": None,
            "superseded_accessions": [],
            "superseded_chunk_ids": [],
        }
    if handling not in AMENDMENT_HANDLING:
        raise ValueError(
            f"{qid}: amendment handling is required ({' or '.join(AMENDMENT_HANDLING)})"
        )
    if handling == "no_supersession":
        if preferred is not None or superseded or superseded_ids:
            raise ValueError(
                f"{qid}: no_supersession must not name preferred or superseded accessions/chunks"
            )
        return {
            "preferred_accession": None,
            "superseded_accessions": [],
            "superseded_chunk_ids": [],
        }
    if preferred != candidate["amendment_accession"]:
        raise ValueError(f"{qid}: preferred accession must be the amendment accession")
    if superseded != [candidate["original_accession"]]:
        raise ValueError(f"{qid}: superseded accessions must name exactly the original accession")
    if not superseded_ids or len(set(superseded_ids)) != len(superseded_ids):
        raise ValueError(f"{qid}: superseded chunk IDs must be a nonempty unique list")
    for chunk_id in superseded_ids:
        chunk = by_id.get(chunk_id)
        if (
            chunk is None
            or chunk["accession"] != candidate["original_accession"]
            or chunk["cluster_id"] != query["cluster_id"]
        ):
            raise ValueError(
                f"{qid}: superseded chunk {chunk_id} must belong to the original accession"
            )
    if not any(by_id[chunk_id]["accession"] == preferred for chunk_id in ids):
        raise ValueError(
            f"{qid}: amendment_supersedes_original requires a relevant chunk from the amendment"
        )
    return {
        "preferred_accession": preferred,
        "superseded_accessions": superseded,
        "superseded_chunk_ids": superseded_ids,
    }


def _decision(item: dict, query: dict, by_id: dict) -> dict | None:
    kind = item.get("decision")
    ids = item.get("relevant_chunk_ids")
    qid = query["query_id"]
    if (
        not isinstance(ids, list)
        or not all(isinstance(value, str) for value in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError(f"{qid}: relevant_chunk_ids must be a list of unique chunk IDs")
    if kind is None:
        if ids:
            raise ValueError(f"{qid}: an undecided entry must not list relevant chunk IDs")
        return None
    if kind not in DECISIONS:
        raise ValueError(f"{qid}: decision must be one of {', '.join(DECISIONS)}")
    if kind == "reject":
        if ids:
            raise ValueError(f"{qid}: reject decisions must not list relevant chunk IDs")
        return {"decision": kind, "relevant_chunk_ids": [], "notes": item.get("notes")}
    if kind == "accept_proposed" and (
        len(ids) != len(query["proposed_relevant_chunk_ids"])
        or set(ids) != set(query["proposed_relevant_chunk_ids"])
    ):
        raise ValueError(f"{qid}: accept_proposed must list exactly the proposed chunk IDs")
    if kind == "replace_with_ids" and not ids:
        raise ValueError(
            f"{qid}: replace_with_ids requires a nonempty explicit relevant_chunk_ids list"
        )
    for chunk_id in ids:
        chunk = by_id.get(chunk_id)
        if chunk is None:
            raise ValueError(f"{qid}: chunk ID {chunk_id} is not in the review catalog")
        if chunk["cluster_id"] != query["cluster_id"]:
            raise ValueError(
                f"{qid}: chunk ID {chunk_id} is outside the question's issuer/report bundle"
            )
    return {
        "decision": kind,
        "relevant_chunk_ids": ids,
        "evidence": _evidence(item, query, ids, by_id),
        **_amendment(item, query, ids, by_id),
        "notes": item.get("notes"),
    }


def _coverage_reasons(
    approved: list[dict], corpus: dict, protocol: dict, stage_index: int
) -> list[dict]:
    by_id = {chunk["chunk_id"]: chunk for chunk in corpus["chunks"]}
    reasons = []
    if not approved:
        return [{"code": "no_approved_questions", "message": "no question is human-approved"}]
    forms, years, sizes, clusters, positives = Counter(), set(), set(), set(), set()
    table = amendment = 0
    for query in approved:
        relevant = [by_id[key] for key in query["relevant_chunk_ids"]]
        forms.update({chunk["form"] for chunk in relevant})
        years.update(chunk["filed_year"] for chunk in relevant)
        sizes.update(chunk["size_bucket"] for chunk in relevant)
        positives.update(chunk["accession"] for chunk in relevant)
        clusters.add(query["cluster_id"])
        table += any(chunk["is_table"] for chunk in relevant)
        amendment += query["preferred_accession"] is not None
    minimum = protocol["minimum_queries_per_form"]
    for form in protocol["forms"]:
        if forms[form] < minimum:
            reasons.append(
                {
                    "code": f"form_coverage:{form}",
                    "message": f"{form} has {forms[form]} approved questions; minimum is {minimum}",
                }
            )
    if not set(protocol["filed_years"]) <= years:
        reasons.append(
            {
                "code": "filed_year_coverage",
                "message": f"approved positives cover filed years {sorted(years)}",
            }
        )
    if not set(protocol["size_buckets"]) <= sizes:
        reasons.append(
            {
                "code": "size_bucket_coverage",
                "message": f"approved positives cover sizes {sorted(sizes)}",
            }
        )
    if protocol["require_table_query"] and not table:
        reasons.append(
            {"code": "table_query", "message": "no approved question has table evidence"}
        )
    if protocol["require_amendment_overlap_query"] and not amendment:
        reasons.append(
            {
                "code": "amendment_overlap_query",
                "message": "no approved amendment question records a superseded original",
            }
        )
    distractors = {chunk["accession"] for chunk in corpus["chunks"]} - positives
    if protocol["require_distractor_accession"] and not distractors:
        reasons.append(
            {"code": "distractor_accession", "message": "every accession holds a labeled positive"}
        )
    targets = protocol["cluster_targets"]
    required = targets[stage_index] if stage_index < len(targets) else None
    if len(clusters) != required:
        reasons.append(
            {
                "code": "stage_cluster_count",
                "message": f"approved questions cover {len(clusters)} issuer/report bundles; stage "
                f"{stage_index + 1} requires exactly {required}",
            }
        )
    return reasons


def review_status(
    gold: dict,
    corpus: dict,
    protocol: dict,
    *,
    stage_index: int,
    settings: dict | None = None,
) -> dict:
    """Freeze readiness of a gold file; lists every blocking reason instead of raising."""
    approved = gold["queries"]
    pending, rejected = gold.get("pending_query_ids", []), gold.get("rejected_query_ids", [])
    total = len(approved) + len(pending) + len(rejected)
    reasons = []
    if pending:
        reasons.append(
            {
                "code": "pending_questions",
                "message": f"{len(pending)} questions have no human decision: {', '.join(pending)}",
            }
        )
    reasons.extend(_coverage_reasons(approved, corpus, protocol, stage_index))
    if not reasons:
        try:
            evaluation.validate_dataset(
                corpus, gold, protocol, require_human=True, settings=settings
            )
        except ValueError as error:
            reasons.append({"code": "validation_error", "message": str(error)})
    counts = (
        f"{len(approved)} of {total} approved, {len(rejected)} rejected, {len(pending)} pending"
    )
    summary = (
        f"{counts}; ready to freeze"
        if not reasons
        else f"{counts}; still blocked because: "
        + "; ".join(reason["message"] for reason in reasons)
    )
    return {
        "approved": len(approved),
        "pending": len(pending),
        "rejected": len(rejected),
        "total": total,
        "freeze_ready": not reasons,
        "blocked_reasons": reasons,
        "summary": summary,
    }


def apply_review(profile: dict, decision_paths: list[str | Path]) -> dict:
    """Merge human decision files into harness gold; unapproved questions stay proposed."""
    protocol = profile["protocol_config"]
    if "judgment_coverage" not in protocol:
        raise ValueError(
            "protocol lacks the judgment coverage disclosure; use quality_protocol.v2.json"
        )
    corpus = build_corpus(profile)
    packet = load_bound_artifacts(profile)["packet"]
    corpus_sha256 = evaluation.digest(corpus)
    by_id = {chunk["chunk_id"]: chunk for chunk in corpus["chunks"]}
    questions = {query["query_id"]: query for query in packet["queries"]}
    state: dict[str, dict] = {}
    history: dict[str, list] = {}
    previous_date = None
    if not decision_paths:
        raise ValueError("at least one decision file is required")
    for path in decision_paths:
        raw = Path(path).read_bytes()
        document = read_json(path)
        reviewed = _header(document, profile)
        if previous_date is not None and reviewed < previous_date:
            raise ValueError("decision files must be applied in chronological order (oldest first)")
        previous_date = reviewed
        seen = set()
        for item in document.get("decisions", []):
            qid = item.get("query_id")
            if qid not in questions:
                raise ValueError(f"unknown question {qid!r} in decision file")
            if qid in seen:
                raise ValueError(f"duplicate question {qid} in decision file")
            seen.add(qid)
            record = _decision(item, questions[qid], by_id)
            if record is None:
                continue
            record["review"] = {
                "status": "human_verified",
                "reviewer_kind": "human",
                "reviewer": document["reviewer"]["name"],
                "reviewed_at": document["review_date"],
                "evidence_record": document["evidence_reference"],
                "corpus_sha256": corpus_sha256,
                "corpus_manifest_sha256": profile["corpus_manifest"]["sha256"],
                "decision": record["decision"],
                "decision_file_sha256": hashlib.sha256(raw).hexdigest(),
            }
            state[qid] = record
            history.setdefault(qid, []).append(
                {
                    "decision": record["decision"],
                    "relevant_chunk_ids": record["relevant_chunk_ids"],
                    "reviewer": document["reviewer"]["name"],
                    "reviewed_at": document["review_date"],
                    "evidence_record": document["evidence_reference"],
                    "decision_file": Path(path).name,
                    "decision_file_sha256": hashlib.sha256(raw).hexdigest(),
                    "notes": record["notes"],
                }
            )
    queries, pending, rejected = [], [], []
    for qid, question in questions.items():
        record = state.get(qid)
        if record is None:
            pending.append(qid)
        elif record["decision"] == "reject":
            rejected.append(qid)
        else:
            queries.append(
                {
                    "query_id": qid,
                    "question": question["question"],
                    "cluster_id": question["cluster_id"],
                    "relevant_chunk_ids": record["relevant_chunk_ids"],
                    "evidence": record["evidence"],
                    "preferred_accession": record["preferred_accession"],
                    "superseded_accessions": record["superseded_accessions"],
                    "superseded_chunk_ids": record["superseded_chunk_ids"],
                    "review": record["review"],
                }
            )
    gold = {
        "schema_version": 1,
        "gold_kind": "secrag_quality_human_verified_gold",
        "evidence_kind": profile["evidence_kind"],
        "judgment_coverage": protocol["judgment_coverage"],
        "judgment_disclosure": protocol["judgment_disclosure"],
        "packet_sha256": profile["review_packet"]["sha256"],
        "catalog_sha256": profile["review_catalog"]["sha256"],
        "corpus_manifest_sha256": profile["corpus_manifest"]["sha256"],
        "corpus_sha256": corpus_sha256,
        "queries": queries,
        "pending_query_ids": pending,
        "rejected_query_ids": rejected,
        "review_history": history,
    }
    gold["review_status"] = review_status(
        gold,
        corpus,
        protocol,
        stage_index=profile["stage_index"],
        settings=evaluation_settings(profile),
    )
    return gold
