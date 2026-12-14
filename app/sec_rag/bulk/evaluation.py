"""Frozen paired retrieval evaluation, independent of answer generation.

``freeze`` requires human review records before creating a confirmatory receipt.
``evaluate_pair`` accepts only rankings tied to that exact receipt and corpus.
Dense retrieval encodes every corpus chunk, including unlabelled distractors.
No network, SEC acquisition, model loading or secret loading occurs on import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any

from sec_rag.statistics import cluster_bootstrap


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value: Any) -> str:
    """Content identity, independent of JSON whitespace and key insertion order."""
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


# The metric token "recall_at_5" fixes its cutoff by definition; this is the single place where that
# inherent value is stated. Every operational use of the cutoff reads the validated protocol "k".
RECALL_AT_5_CUTOFF = 5
DEFAULT_SETTINGS_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "bulk" / "evaluation_settings.v1.json"
)


def validate_settings(settings: dict) -> dict:
    if not isinstance(settings, dict) or settings.get("schema_version") != 1:
        raise ValueError("unsupported evaluation settings schema")
    prefix = settings.get("required_source_url_prefix")
    if not isinstance(prefix, str) or not prefix.startswith("https://") or prefix == "https://":
        raise ValueError("evaluation settings required_source_url_prefix must be an https prefix")
    return settings


def load_settings(path: str | Path | None = None) -> dict:
    """Operational validation settings from versioned JSON (the repository file by default)."""
    return validate_settings(read_json(DEFAULT_SETTINGS_PATH if path is None else path))


def load_protocol(path: str | Path) -> dict:
    protocol = read_json(path)
    if protocol["metric"] != "paired_mean_chunk_recall_at_5" or protocol["k"] != RECALL_AT_5_CUTOFF:
        raise ValueError("only the prespecified chunk Recall@5 metric is supported")
    targets = protocol["cluster_targets"]
    if (
        not targets
        or sorted(set(targets)) != targets
        or targets[0] < 2
        or targets[-1] != protocol["max_clusters"]
    ):
        raise ValueError("cluster targets must increase to the declared cap")
    if protocol["bootstrap_replicates"] < 1 or not 0 < protocol["confidence"] < 1:
        raise ValueError("invalid bootstrap configuration")
    if protocol["interval"] != "percentile_cluster_bootstrap":
        raise ValueError("unsupported confidence procedure")
    if protocol["cluster_unit"] != "issuer_report_bundle" or protocol["quantile"] != "linear":
        raise ValueError("unsupported clustering or quantile procedure")
    return protocol


def _unique(values, description):
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate {description}")


def recall_at_k(relevant: list[str], ranking: list[str], *, k: int) -> float:
    """Fraction of all judged relevant IDs present among the first ``k`` ranked IDs."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("recall cutoff must be a positive integer")
    if not relevant:
        raise ValueError("relevant chunk judgments must be nonempty")
    _unique(relevant, "relevant chunk IDs")
    _unique(ranking, "ranking IDs")
    return len(set(relevant).intersection(ranking[:k])) / len(relevant)


def recall_at_5(relevant: list[str], ranking: list[str]) -> float:
    """Recall@5 as named by the metric token; the cutoff is the metric's definition."""
    return recall_at_k(relevant, ranking, k=RECALL_AT_5_CUTOFF)


def classify(lower: float, upper: float, margin: float) -> str:
    if not all(math.isfinite(value) for value in (lower, upper, margin)) or lower > upper:
        raise ValueError("invalid confidence bounds")
    if lower >= margin:
        return "pass"
    if upper < margin:
        return "fail"
    return "inconclusive"


def next_stage(clusters: int, decision: str, protocol: dict) -> dict:
    if clusters not in protocol["cluster_targets"] or decision not in {
        "pass",
        "fail",
        "inconclusive",
    }:
        raise ValueError("unplanned stage or decision")
    if decision != "inconclusive":
        return {"action": f"stop_{decision}", "next_clusters": None}
    position = protocol["cluster_targets"].index(clusters) + 1
    if position == len(protocol["cluster_targets"]):
        return {"action": "stop_inconclusive", "next_clusters": None}
    return {"action": "expand", "next_clusters": protocol["cluster_targets"][position]}


def validate_dataset(
    corpus: dict,
    gold: dict,
    protocol: dict,
    *,
    require_human: bool,
    settings: dict | None = None,
) -> dict:
    """Validate provenance, exact quote anchoring, grouping and balanced coverage."""
    settings = validate_settings(settings if settings is not None else load_settings())
    source_prefix = settings["required_source_url_prefix"]
    chunks = corpus["chunks"]
    queries = gold["queries"]
    if not chunks or not queries:
        raise ValueError("corpus and queries must be nonempty")
    _unique([chunk["chunk_id"] for chunk in chunks], "corpus chunk IDs")
    _unique([query["query_id"] for query in queries], "query IDs")
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    accession_metadata = {}
    for chunk in chunks:
        if not chunk["text"].strip() or chunk["form"] not in protocol["forms"]:
            raise ValueError("empty text or unsupported form")
        if chunk["size_bucket"] not in protocol["size_buckets"] or chunk["raw_bytes"] <= 0:
            raise ValueError("invalid size provenance")
        if not chunk["source_url"].startswith(source_prefix):
            raise ValueError("source must identify the primary SEC archive document")
        if len(chunk["source_sha256"]) != 64 or not chunk["section"] or not chunk["cluster_id"]:
            raise ValueError("missing source hash, section or issuer/report bundle")
        if not chunk["issuer_id"] or not chunk["report_period"]:
            raise ValueError("issuer and report period are required")
        metadata = tuple(
            chunk[key]
            for key in (
                "form",
                "issuer_id",
                "report_period",
                "cluster_id",
                "filed_year",
                "size_bucket",
                "raw_bytes",
                "source_url",
                "source_sha256",
                "amendment_of",
            )
        )
        previous = accession_metadata.setdefault(chunk["accession"], metadata)
        if previous != metadata:
            raise ValueError("inconsistent accession metadata")
    bundle_identity, identity_bundle = {}, {}
    for chunk in chunks:
        identity = (chunk["issuer_id"], chunk["report_period"])
        if bundle_identity.setdefault(chunk["cluster_id"], identity) != identity:
            raise ValueError("bundle combines different issuer/report identities")
        if identity_bundle.setdefault(identity, chunk["cluster_id"]) != chunk["cluster_id"]:
            raise ValueError("issuer/report identity split into multiple bootstrap bundles")
    forms = Counter()
    years, sizes, clusters, positive_accessions = set(), set(), set(), set()
    table_queries = amendment_queries = 0
    corpus_hash = digest(corpus)
    for query in queries:
        if not query["question"].strip():
            raise ValueError("empty question")
        ids = query["relevant_chunk_ids"]
        recall_at_k(ids, [], k=protocol["k"])
        if not set(ids) <= by_id.keys():
            raise ValueError("unknown relevant chunk ID")
        relevant = [by_id[chunk_id] for chunk_id in ids]
        if {chunk["cluster_id"] for chunk in relevant} != {query["cluster_id"]}:
            raise ValueError("query crosses issuer/report bundles")
        evidence = query["evidence"]
        _unique([item["chunk_id"] for item in evidence], "evidence chunk IDs")
        if {item["chunk_id"] for item in evidence} != set(ids):
            raise ValueError("exactly one evidence quote is required for each relevant chunk")
        for item in evidence:
            chunk = by_id[item["chunk_id"]]
            if (
                not item["quote"]
                or item["quote"] not in chunk["text"]
                or item["source_url"] != chunk["source_url"]
                or item["source_sha256"] != chunk["source_sha256"]
            ):
                raise ValueError("evidence quote/provenance does not match frozen chunk")
        review = query["review"]
        if require_human and (
            review["status"] != "human_verified"
            or review.get("reviewer_kind") != "human"
            or not all(review.get(key) for key in ("reviewer", "reviewed_at", "evidence_record"))
            or review.get("corpus_sha256") != corpus_hash
        ):
            raise ValueError("human verification with evidence for this corpus is required")
        query_forms = {chunk["form"] for chunk in relevant}
        forms.update(query_forms)
        years.update(chunk["filed_year"] for chunk in relevant)
        sizes.update(chunk["size_bucket"] for chunk in relevant)
        clusters.add(query["cluster_id"])
        positive_accessions.update(chunk["accession"] for chunk in relevant)
        table_queries += any(chunk["is_table"] for chunk in relevant)
        preferred = query["preferred_accession"]
        superseded = query["superseded_accessions"]
        if preferred is not None:
            preferred_chunks = [chunk for chunk in relevant if chunk["accession"] == preferred]
            if not preferred_chunks or not superseded:
                raise ValueError("amendment query must name preferred and superseded accessions")
            if not all(chunk["amendment_of"] in superseded for chunk in preferred_chunks):
                raise ValueError("preferred amendment does not link to superseded original")
            if not set(superseded) <= accession_metadata.keys():
                raise ValueError("amendment diagnostic requires original in retrieval corpus")
            superseded_ids = query["superseded_chunk_ids"]
            if not superseded_ids or not set(superseded_ids) <= by_id.keys():
                raise ValueError("amendment diagnostic requires overlapping original chunks")
            if any(
                by_id[key]["accession"] not in superseded
                or by_id[key]["cluster_id"] != query["cluster_id"]
                for key in superseded_ids
            ):
                raise ValueError("superseded chunks do not match original report bundle")
            amendment_queries += 1
    if any(forms[form] < protocol["minimum_queries_per_form"] for form in protocol["forms"]):
        raise ValueError("insufficient query coverage across the four forms")
    if not set(protocol["filed_years"]) <= years or not set(protocol["size_buckets"]) <= sizes:
        raise ValueError("insufficient year/size coverage")
    if protocol["require_table_query"] and not table_queries:
        raise ValueError("table evidence is required")
    if protocol["require_amendment_overlap_query"] and not amendment_queries:
        raise ValueError("amendment overlap evidence is required")
    distractors = set(accession_metadata) - positive_accessions
    if protocol["require_distractor_accession"] and not distractors:
        raise ValueError("retrieval corpus must include a distractor accession")
    return {
        "forms": dict(forms),
        "filed_years": sorted(years),
        "size_buckets": sorted(sizes),
        "table_queries": table_queries,
        "amendment_queries": amendment_queries,
        "distractor_accessions": sorted(distractors),
        "clusters": len(clusters),
        "corpus_chunks": len(chunks),
        "queries": len(queries),
    }


def corpus_identity(corpus: dict, gold: dict) -> dict:
    """What every model and the baseline must encode and rank: same chunks, questions, distractors."""
    chunks = corpus["chunks"]
    queries = gold["queries"]
    relevant = {key for query in queries for key in query.get("relevant_chunk_ids", [])}
    positive_accessions = {
        chunk.get("accession") for chunk in chunks if chunk["chunk_id"] in relevant
    }
    return {
        "chunk_count": len(chunks),
        "query_count": len(queries),
        "chunk_ids_sha256": digest([chunk["chunk_id"] for chunk in chunks]),
        "document_texts_sha256": digest([chunk["text"] for chunk in chunks]),
        "query_ids_sha256": digest([query["query_id"] for query in queries]),
        "questions_sha256": digest([query["question"] for query in queries]),
        "distractor_accessions": sorted(
            {chunk.get("accession") for chunk in chunks} - positive_accessions, key=str
        ),
        "unlabeled_chunk_ids_sha256": digest(
            sorted(chunk["chunk_id"] for chunk in chunks if chunk["chunk_id"] not in relevant)
        ),
    }


def _check_models(models: dict, corpus: dict) -> None:
    """Model fingerprints must describe the frozen corpus representation."""
    from sec_rag.index.local_embedder import validate_fingerprint

    actual = corpus.get("evidence_kind") == "actual_sec_corpus"
    for name, fingerprint in models.items():
        declared = "parser_version" in fingerprint or "chunker_version" in fingerprint
        if (actual or declared) and (
            fingerprint.get("parser_version") != corpus["parser_version"]
            or fingerprint.get("chunker_version") != corpus["chunker_version"]
        ):
            raise ValueError(
                f"model fingerprint {name} does not match the frozen corpus parser/chunker versions"
            )
        if "sha256" in fingerprint:
            validate_fingerprint(fingerprint, fingerprint)


def _history_entry_continues(report: dict) -> bool:
    if report.get("report_kind") == "candidate_stage_report":
        return report.get("stage_action") == "expand"
    return report.get("decision") == "inconclusive"


def freeze(
    protocol: dict,
    corpus: dict,
    gold: dict,
    models: dict,
    history: list[dict],
    *,
    hybrid_config: dict | None = None,
    settings: dict | None = None,
) -> dict:
    """Create the receipt before retrieval; no agent-only confirmatory freeze."""
    if gold.get("pending_query_ids"):
        status = gold.get("review_status", {}).get("summary", "")
        raise ValueError(f"human review incomplete; questions still proposed. {status}".strip())
    coverage_claim = gold.get("judgment_coverage")
    if (corpus.get("evidence_kind") == "actual_sec_corpus" or coverage_claim is not None) and (
        coverage_claim is None or coverage_claim != protocol.get("judgment_coverage")
    ):
        raise ValueError(
            "gold judgment coverage disclosure does not match the protocol (use quality_protocol.v2)"
        )
    coverage = validate_dataset(corpus, gold, protocol, require_human=True, settings=settings)
    stage = coverage["clusters"]
    targets = protocol["cluster_targets"]
    if stage not in targets or len(history) != targets.index(stage):
        raise ValueError("missing predeclared stage history or unplanned cluster count")
    current_ids = {query["query_id"] for query in gold["queries"]}
    current_clusters = {query["cluster_id"] for query in gold["queries"]}
    for index, report in enumerate(history):
        if (
            report["clusters"] != targets[index]
            or not _history_entry_continues(report)
            or report["protocol_sha256"] != digest(protocol)
            or not set(report["query_ids"]) <= current_ids
            or not set(report["cluster_ids"]) <= current_clusters
        ):
            raise ValueError(
                "expansion must preserve earlier queries/bundles after inconclusive stages"
            )
        current_query_specs = {
            query["query_id"]: digest(
                {key: value for key, value in query.items() if key != "review"}
            )
            for query in gold["queries"]
        }
        current_chunk_specs = {chunk["chunk_id"]: digest(chunk) for chunk in corpus["chunks"]}
        if any(
            current_query_specs.get(key) != value
            for key, value in report["query_spec_sha256"].items()
        ) or any(
            current_chunk_specs.get(key) != value
            for key, value in report["chunk_spec_sha256"].items()
        ):
            raise ValueError("expansion changed previously frozen questions, judgments or chunks")
    if "baseline" not in models or len(models) < 2:
        raise ValueError("baseline and local model fingerprints are required")
    if models["baseline"]["model"] != protocol["baseline"]["model"]:
        raise ValueError("wrong baseline model")
    _check_models(models, corpus)
    receipt = {
        "schema_version": protocol["schema_version"],
        "protocol_id": protocol["protocol_id"],
        "created_at": datetime.now(UTC).isoformat(),
        "protocol_sha256": digest(protocol),
        "corpus_sha256": digest(corpus),
        "gold_sha256": digest(gold),
        "models": models,
        "coverage": coverage,
        "history_sha256": digest(history),
        "k": protocol["k"],
        "retrieval": {"dense": protocol["dense"], "hybrid": hybrid_config},
        "evidence_kind": corpus["evidence_kind"],
        "identity": corpus_identity(corpus, gold),
        "judgment_coverage": protocol.get("judgment_coverage"),
        "confirmatory_eligible": corpus["evidence_kind"]
        == gold["evidence_kind"]
        == "actual_sec_corpus",
    }
    receipt["freeze_sha256"] = digest(receipt)
    return receipt


def check_receipt(receipt, protocol, corpus, gold):
    body = {key: value for key, value in receipt.items() if key != "freeze_sha256"}
    if digest(body) != receipt["freeze_sha256"]:
        raise ValueError("freeze receipt hash mismatch")
    for key, value in (("protocol", protocol), ("corpus", corpus), ("gold", gold)):
        if receipt[f"{key}_sha256"] != digest(value):
            raise ValueError(f"frozen {key} changed")


def _rankings(envelope, receipt, mode, model, corpus, gold):
    if (
        envelope["freeze_sha256"] != receipt["freeze_sha256"]
        or envelope["corpus_sha256"] != receipt["corpus_sha256"]
        or envelope["model_fingerprint_sha256"] != digest(receipt["models"][model])
        or envelope["retrieval_config_sha256"] != digest(receipt["retrieval"][mode])
        or envelope["mode"] != mode
    ):
        raise ValueError("rankings do not match frozen corpus/model/mode")
    if "identity" in receipt:
        if envelope.get("identity") != receipt["identity"]:
            raise ValueError(
                "ranking identity does not match the frozen chunks/questions/distractors"
            )
        if envelope.get("corpus_chunks_encoded") != receipt["identity"]["chunk_count"]:
            raise ValueError("rankings were not produced from the entire frozen corpus")
    ranks = envelope["rankings"]
    if set(ranks) != {query["query_id"] for query in gold["queries"]}:
        raise ValueError("rankings must cover exactly the frozen queries")
    known = {chunk["chunk_id"] for chunk in corpus["chunks"]}
    for ranked in ranks.values():
        _unique(ranked, "ranking IDs")
        if not set(ranked) <= known:
            raise ValueError("unknown ranking chunk ID")
    return ranks


def _diagnostics(query, ranked, by_id, k):
    relevant = [by_id[key] for key in query["relevant_chunk_ids"]]
    accessions = {chunk["accession"] for chunk in relevant}
    sections = {(chunk["accession"], chunk["section"]) for chunk in relevant}
    top = [by_id[key] for key in ranked[:k]]
    preferred = query["preferred_accession"]
    precedence = None
    if preferred is not None:
        applicable = {chunk["chunk_id"] for chunk in relevant if chunk["accession"] == preferred}
        competing = [
            chunk["accession"]
            for chunk in top
            if chunk["chunk_id"] in applicable.union(query["superseded_chunk_ids"])
        ]
        precedence = bool(competing and competing[0] == preferred)
    return {
        "accession_recall_at_5": len(accessions.intersection(chunk["accession"] for chunk in top))
        / len(accessions),
        "section_correctness_at_5": (
            sum((chunk["accession"], chunk["section"]) in sections for chunk in top) / len(top)
        )
        if top
        else 0.0,
        "source_correctness_at_5": sum(chunk["accession"] in accessions for chunk in top) / len(top)
        if top
        else 0.0,
        "amendment_precedence_at_5": precedence,
        "sources": [
            {
                key: chunk[key]
                for key in ("chunk_id", "accession", "section", "source_url", "source_sha256")
            }
            for chunk in top
        ],
    }


def evaluate_pair(
    receipt: dict,
    protocol: dict,
    corpus: dict,
    gold: dict,
    local: dict,
    baseline: dict,
    *,
    local_model: str,
    mode: str,
    settings: dict | None = None,
) -> dict:
    """Score one model/mode pair; hybrid diagnostics never decide dense quality."""
    if mode not in {"dense", "hybrid"} or local_model == "baseline":
        raise ValueError("invalid comparison mode or local model")
    check_receipt(receipt, protocol, corpus, gold)
    if mode == "hybrid" and receipt["retrieval"]["hybrid"] is None:
        raise ValueError("production hybrid configuration was not frozen")
    coverage = validate_dataset(corpus, gold, protocol, require_human=True, settings=settings)
    k = protocol["k"]
    local_ranks = _rankings(local, receipt, mode, local_model, corpus, gold)
    baseline_ranks = _rankings(baseline, receipt, mode, "baseline", corpus, gold)
    by_id = {chunk["chunk_id"]: chunk for chunk in corpus["chunks"]}
    rows = []
    for query in gold["queries"]:
        query_id = query["query_id"]
        local_score = recall_at_k(query["relevant_chunk_ids"], local_ranks[query_id], k=k)
        baseline_score = recall_at_k(query["relevant_chunk_ids"], baseline_ranks[query_id], k=k)
        relevant = [by_id[key] for key in query["relevant_chunk_ids"]]
        rows.append(
            {
                "query_id": query_id,
                "cluster_id": query["cluster_id"],
                "local_recall_at_5": local_score,
                "baseline_recall_at_5": baseline_score,
                "difference": local_score - baseline_score,
                "forms": sorted({chunk["form"] for chunk in relevant}),
                "filed_years": sorted({chunk["filed_year"] for chunk in relevant}),
                "size_buckets": sorted({chunk["size_bucket"] for chunk in relevant}),
                "table": any(chunk["is_table"] for chunk in relevant),
                "local_diagnostics": _diagnostics(query, local_ranks[query_id], by_id, k),
                "baseline_diagnostics": _diagnostics(query, baseline_ranks[query_id], by_id, k),
            }
        )
    interval = cluster_bootstrap(
        [row["difference"] for row in rows],
        [row["cluster_id"] for row in rows],
        replicates=protocol["bootstrap_replicates"],
        seed=protocol["seed"],
        confidence=protocol["confidence"],
    )
    decision = classify(interval["lower"], interval["upper"], protocol["margin"])
    return {
        "schema_version": protocol["schema_version"],
        "mode": mode,
        "gate_eligible": mode == "dense" and receipt["confirmatory_eligible"],
        "evidence_kind": receipt["evidence_kind"],
        "local_model": local_model,
        "judgment_coverage": protocol.get("judgment_coverage"),
        "freeze_sha256": receipt["freeze_sha256"],
        "protocol_sha256": digest(protocol),
        "rankings_sha256": {"local": digest(local), "baseline": digest(baseline)},
        "local_mean_recall_at_5": fmean(row["local_recall_at_5"] for row in rows),
        "baseline_mean_recall_at_5": fmean(row["baseline_recall_at_5"] for row in rows),
        **interval,
        "margin": protocol["margin"],
        "decision": decision if mode == "dense" else "diagnostic_only",
        "diagnostic_comparison": decision,
        "stopping": next_stage(coverage["clusters"], decision, protocol)
        if mode == "dense"
        else None,
        "query_ids": [row["query_id"] for row in rows],
        "cluster_ids": sorted({row["cluster_id"] for row in rows}),
        "query_spec_sha256": {
            query["query_id"]: digest(
                {key: value for key, value in query.items() if key != "review"}
            )
            for query in gold["queries"]
        },
        "chunk_spec_sha256": {chunk["chunk_id"]: digest(chunk) for chunk in corpus["chunks"]},
        "coverage": coverage,
        "per_query": rows,
    }


def normalized_vectors(
    vectors: list[list[float]], expected: int, dimension: int
) -> list[list[float]]:
    """Validate count, dimension, finiteness and nonzero norm; return unit vectors."""
    if len(vectors) != expected:
        raise ValueError("embedding count mismatch")
    group = []
    for vector in vectors:
        if len(vector) != dimension or not all(math.isfinite(value) for value in vector):
            raise ValueError("invalid embedding dimension or nonfinite value")
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            raise ValueError("zero embedding vector")
        group.append([value / norm for value in vector])
    return group


def rank_vectors(
    document_vectors: list[list[float]],
    query_vectors: list[list[float]],
    chunk_ids: list[str],
    query_ids: list[str],
    *,
    depth: int,
) -> dict[str, list[str]]:
    """Exact cosine ranking over every document vector; ties break by ascending chunk ID."""
    if not document_vectors or not query_vectors:
        raise ValueError("vectors must be nonempty")
    dimension = len(document_vectors[0])
    documents = normalized_vectors(document_vectors, len(chunk_ids), dimension)
    queries = normalized_vectors(query_vectors, len(query_ids), dimension)
    _unique(chunk_ids, "chunk IDs")
    _unique(query_ids, "query IDs")
    ranks = {}
    for query_id, vector in zip(query_ids, queries, strict=True):
        scored = [
            (sum(a * b for a, b in zip(vector, doc, strict=True)), chunk_id)
            for chunk_id, doc in zip(chunk_ids, documents, strict=True)
        ]
        ranks[query_id] = [
            key for _, key in sorted(scored, key=lambda pair: (-pair[0], pair[1]))[:depth]
        ]
    return ranks


def dense_rankings(corpus: dict, gold: dict, embedder, receipt: dict, model: str) -> dict:
    """Exact cosine retrieval on the whole frozen corpus, deterministic ID ties."""
    if digest(corpus) != receipt["corpus_sha256"] or digest(gold) != receipt["gold_sha256"]:
        raise ValueError("corpus or gold changed after freeze")
    identity = corpus_identity(corpus, gold)
    if "identity" in receipt and receipt["identity"] != identity:
        raise ValueError("corpus/question identity differs from the freeze receipt")
    actual_fingerprint = embedder.index_fingerprint(
        corpus["parser_version"], corpus["chunker_version"]
    )
    if actual_fingerprint != receipt["models"][model]:
        raise ValueError("loaded embedder does not match frozen model fingerprint")
    chunks = corpus["chunks"]
    queries = gold["queries"]
    documents = embedder.embed_documents([chunk["text"] for chunk in chunks])
    questions = embedder.embed_queries([query["question"] for query in queries])
    dimension = embedder.dimensions
    normalized_vectors(documents, len(chunks), dimension)
    normalized_vectors(questions, len(queries), dimension)
    ranks = rank_vectors(
        documents,
        questions,
        [chunk["chunk_id"] for chunk in chunks],
        [query["query_id"] for query in queries],
        depth=receipt["k"],
    )
    return {
        "mode": "dense",
        "freeze_sha256": receipt["freeze_sha256"],
        "corpus_sha256": receipt["corpus_sha256"],
        "model_fingerprint_sha256": digest(receipt["models"][model]),
        "retrieval_config_sha256": digest(receipt["retrieval"]["dense"]),
        "identity": identity,
        "document_vectors_sha256": digest(documents),
        "query_vectors_sha256": digest(questions),
        "corpus_chunks_encoded": len(chunks),
        "rankings": ranks,
    }


class BoundedOpenAIBaseline:
    """Role-aware bounded baseline; settings supplies secrets, never a fallback."""

    def __init__(self, config: dict, *, client):
        self.config = config
        self.client = client
        self.dimensions = config["dimensions"]

    def index_fingerprint(self, parser_version, chunker_version):
        return {
            "provider": "openai",
            "model": self.config["model"],
            "dimensions": self.dimensions,
            "document_encoding": "unprompted",
            "query_encoding": "unprompted",
            "parser_version": parser_version,
            "chunker_version": chunker_version,
        }

    @classmethod
    def from_secret_storage(cls, config):
        from openai import OpenAI

        from sec_rag.config import Settings

        settings = Settings(_env_file=config["secret_file"])
        return cls(config, client=OpenAI(api_key=settings.OPENAI_API_KEY))

    def _embed(self, texts, limit):
        if not texts or len(texts) > limit:
            raise ValueError("baseline input exceeds the bounded sample")
        vectors = []
        for offset in range(0, len(texts), self.config["batch_size"]):
            batch = texts[offset : offset + self.config["batch_size"]]
            response = self.client.embeddings.create(
                input=batch, model=self.config["model"], dimensions=self.dimensions
            )
            data = sorted(response.data, key=lambda item: item.index)
            if [item.index for item in data] != list(range(len(batch))):
                raise ValueError("baseline response indices do not match inputs")
            vectors.extend(item.embedding for item in data)
        return vectors

    def embed_documents(self, texts):
        return self._embed(texts, self.config["max_corpus_chunks"])

    def embed_queries(self, texts):
        return self._embed(texts, self.config["max_queries"])


def gate_summary(decisions: dict[str, str], *, gate_eligible: bool, confidence: float) -> dict:
    """Per-candidate gate outcome; never a winner, ranking or selection.

    ``gate_passed_candidates`` is populated only for gate-eligible evidence and
    only with candidates whose decision is ``pass``; it is the gate result, not
    a superiority ranking, and multiple passing candidates are not ordered.
    """
    groups = {
        outcome: sorted(name for name, value in decisions.items() if value == outcome)
        for outcome in ("pass", "fail", "inconclusive")
    }
    if set(decisions.values()) - set(groups):
        raise ValueError("unknown gate decision")
    passed = groups["pass"] if gate_eligible else []
    if not gate_eligible:
        statement = (
            "Not gate-eligible: the evidence is not a frozen, human-verified actual SEC corpus, so no "
            "candidate is accepted regardless of interval outcomes."
        )
    elif passed:
        statement = (
            "Gate result only: the listed candidates met the prespecified non-inferiority criterion "
            f"({confidence * 100:g}% lower bound >= margin) against the baseline. This is not a "
            "superiority ranking and does not choose between passing candidates."
        )
    else:
        statement = (
            "No candidate passed the gate; no model is accepted. Inconclusive candidates continue only "
            "under the frozen stopping rule; failed candidates are rejected."
        )
    return {
        **groups,
        "gate_eligible": gate_eligible,
        "gate_passed_candidates": passed,
        "statement": statement,
    }


def stage_plan(
    clusters: int, decisions: dict[str, str], protocol: dict, *, previously_stopped: dict[str, str]
) -> dict:
    """Apply the frozen stopping rule per candidate; earlier pass/fail decisions are never re-looked."""
    targets = protocol["cluster_targets"]
    if clusters not in targets:
        raise ValueError("unplanned stage cluster count")
    if any(value not in {"pass", "fail"} for value in previously_stopped.values()):
        raise ValueError("only pass/fail decisions stop a candidate")
    gate_decisions = {
        name: previously_stopped.get(name, decision) for name, decision in decisions.items()
    }
    gate_decisions.update(
        {name: value for name, value in previously_stopped.items() if name not in gate_decisions}
    )
    inconclusive = sorted(name for name, value in gate_decisions.items() if value == "inconclusive")
    position = targets.index(clusters) + 1
    if inconclusive and position < len(targets):
        next_clusters = targets[position]
        return {
            "stage_action": "expand",
            "continuing_candidates": inconclusive,
            "next_clusters": next_clusters,
            "additional_bundles_required": next_clusters - clusters,
            "gate_decisions": gate_decisions,
            "final_inconclusive": [],
            "instructions": (
                f"Freeze a new common corpus that keeps all {clusters} current issuer/report bundles, "
                f"questions, judgments and chunks unchanged and adds {next_clusters - clusters} new bundles; "
                "obtain human review for the new questions; rerun every candidate and the baseline on the "
                "whole new corpus; pass this report to run-freeze as --history. Stopped candidates keep "
                "their earlier gate decision."
            ),
        }
    return {
        "stage_action": "stop",
        "continuing_candidates": [],
        "next_clusters": None,
        "additional_bundles_required": 0,
        "gate_decisions": gate_decisions,
        "final_inconclusive": inconclusive,
        "instructions": None,
    }


def _per_form(rows: list[dict]) -> dict:
    forms: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        for form in row["forms"]:
            forms[form].append(row)
    return {
        form: {
            "queries": len(items),
            "local_mean_recall_at_5": fmean(row["local_recall_at_5"] for row in items),
            "baseline_mean_recall_at_5": fmean(row["baseline_recall_at_5"] for row in items),
            "mean_difference": fmean(row["difference"] for row in items),
        }
        for form, items in sorted(forms.items())
    }


def evaluate_candidates(
    receipt: dict,
    protocol: dict,
    corpus: dict,
    gold: dict,
    dense: dict[str, dict],
    baseline_dense: dict,
    *,
    hybrid: dict[str, dict] | None = None,
    baseline_hybrid: dict | None = None,
    history: list[dict] = (),
    settings: dict | None = None,
) -> dict:
    """Stage report: each local candidate is compared with the same baseline and reported separately."""
    check_receipt(receipt, protocol, corpus, gold)
    if digest(list(history)) != receipt["history_sha256"]:
        raise ValueError("stage history does not match the freeze receipt")
    if not dense or "baseline" in dense:
        raise ValueError("at least one local candidate (excluding the baseline) is required")
    candidates, decisions = {}, {}
    for name in sorted(dense):
        dense_result = evaluate_pair(
            receipt,
            protocol,
            corpus,
            gold,
            dense[name],
            baseline_dense,
            local_model=name,
            mode="dense",
            settings=settings,
        )
        hybrid_result = None
        if hybrid is not None and baseline_hybrid is not None and name in hybrid:
            hybrid_result = evaluate_pair(
                receipt,
                protocol,
                corpus,
                gold,
                hybrid[name],
                baseline_hybrid,
                local_model=name,
                mode="hybrid",
                settings=settings,
            )
        decisions[name] = dense_result["decision"]
        candidates[name] = {
            "dense": dense_result,
            "hybrid": hybrid_result,
            "hybrid_status": "diagnostic_only" if hybrid_result else "not_run",
            "per_form_dense": _per_form(dense_result["per_query"]),
        }
    stopped: dict[str, str] = {}
    for report in history:
        for name, value in report.get("gate_decisions", {}).items():
            if value in {"pass", "fail"}:
                stopped.setdefault(name, value)
    clusters = len({query["cluster_id"] for query in gold["queries"]})
    plan = stage_plan(clusters, decisions, protocol, previously_stopped=stopped)
    for name, entry in candidates.items():
        entry["gate_decision"] = plan["gate_decisions"][name]
        entry["stopped_at_earlier_stage"] = name in stopped
    gate_eligible = bool(receipt["confirmatory_eligible"])
    first = next(iter(candidates.values()))["dense"]
    return {
        "schema_version": protocol["schema_version"],
        "report_kind": "candidate_stage_report",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": digest(protocol),
        "freeze_sha256": receipt["freeze_sha256"],
        "evidence_kind": receipt["evidence_kind"],
        "gate_eligible": gate_eligible,
        "metric": protocol["metric"],
        "margin": protocol["margin"],
        "judgment_coverage": protocol.get("judgment_coverage"),
        "judgment_disclosure": protocol.get("judgment_disclosure"),
        "sequential_interpretation": protocol["sequential_interpretation"],
        "identity": receipt["identity"],
        "clusters": clusters,
        "stage_index": len(history),
        "baseline_rankings_sha256": {
            "dense": digest(baseline_dense),
            "hybrid": digest(baseline_hybrid) if baseline_hybrid else None,
        },
        "candidates": candidates,
        "gate_decisions": plan["gate_decisions"],
        "gate_summary": gate_summary(
            plan["gate_decisions"], gate_eligible=gate_eligible, confidence=protocol["confidence"]
        ),
        "stage_plan": plan,
        "stage_action": plan["stage_action"],
        "continuing_candidates": plan["continuing_candidates"],
        "query_ids": first["query_ids"],
        "cluster_ids": first["cluster_ids"],
        "query_spec_sha256": first["query_spec_sha256"],
        "chunk_spec_sha256": first["chunk_spec_sha256"],
    }


def _write_output(path: Path, result: Any) -> None:
    from sec_rag.bulk.quality_corpus import write_new_json

    write_new_json(path, result)


def _legacy_parser(subparsers) -> None:
    for name in ("validate", "freeze", "retrieve", "score"):
        command = subparsers.add_parser(name, help=f"legacy explicit-file {name} operation")
        for flag in ("--protocol", "--corpus", "--gold", "--output"):
            command.add_argument(flag, required=True, type=Path)
        for flag in (
            "--models",
            "--history",
            "--hybrid-config",
            "--receipt",
            "--local",
            "--baseline",
            "--model-config",
        ):
            command.add_argument(flag, type=Path)
        command.add_argument("--local-model")
        command.add_argument("--model-kind", choices=("local", "openai"))
        command.add_argument("--mode", choices=("dense", "hybrid"))


def _legacy(args, parser) -> Any:
    protocol, corpus, gold = (
        load_protocol(args.protocol),
        read_json(args.corpus),
        read_json(args.gold),
    )
    if args.command == "validate":
        return validate_dataset(corpus, gold, protocol, require_human=False)
    if args.command == "freeze":
        if args.models is None or args.history is None:
            parser.error("freeze requires --models and --history (empty JSON list for first stage)")
        return freeze(
            protocol,
            corpus,
            gold,
            read_json(args.models),
            read_json(args.history),
            hybrid_config=read_json(args.hybrid_config) if args.hybrid_config else None,
        )
    if args.command == "retrieve":
        if any(value is None for value in (args.receipt, args.local_model, args.model_kind)):
            parser.error("retrieve requires --receipt --local-model --model-kind")
        receipt = read_json(args.receipt)
        check_receipt(receipt, protocol, corpus, gold)
        validate_dataset(corpus, gold, protocol, require_human=True)
        if args.model_kind == "openai":
            if args.local_model != "baseline":
                parser.error("OpenAI retrieval must use the baseline identity")
            embedder = BoundedOpenAIBaseline.from_secret_storage(protocol["baseline"])
        else:
            if args.model_config is None or args.local_model == "baseline":
                parser.error("local retrieval requires --model-config and a local identity")
            from sec_rag.index.local_embedder import LocalEmbedder, LocalEmbeddingConfig

            embedder = LocalEmbedder(LocalEmbeddingConfig.from_path(args.model_config))
        return dense_rankings(corpus, gold, embedder, receipt, args.local_model)
    if any(
        value is None
        for value in (args.receipt, args.local, args.baseline, args.local_model, args.mode)
    ):
        parser.error("score requires --receipt --local --baseline --local-model --mode")
    return evaluate_pair(
        read_json(args.receipt),
        protocol,
        corpus,
        gold,
        read_json(args.local),
        read_json(args.baseline),
        local_model=args.local_model,
        mode=args.mode,
    )


def _run_parser(subparsers) -> None:
    def add(name, help_text, *, run_dir=True):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument(
            "--profile", required=True, type=Path, help="versioned quality run profile JSON"
        )
        if run_dir:
            command.add_argument("--run-dir", required=True, type=Path, help="run directory")
        return command

    command = add(
        "review-template", "write a blank human decision file for the bound packet", run_dir=False
    )
    command.add_argument("--output", required=True, type=Path)
    command = add(
        "review-status", "print approval progress and blockers for decision files", run_dir=False
    )
    command.add_argument("--decisions", required=True, nargs="+", type=Path, help="oldest first")
    command = add(
        "apply-review",
        "validate decision files and write harness gold (exit 3 if not freeze-ready)",
        run_dir=False,
    )
    command.add_argument("--decisions", required=True, nargs="+", type=Path, help="oldest first")
    command.add_argument("--output", required=True, type=Path)
    command = add("run-status", "print prerequisites and run progress as JSON", run_dir=False)
    command.add_argument("--run-dir", type=Path)
    command.add_argument("--decisions", nargs="*", default=[], type=Path)
    command.add_argument(
        "--skip-secret-check",
        action="store_true",
        help="do not load settings to check OpenAI key presence",
    )
    add(
        "preflight-baseline",
        "check OpenAI key presence via settings; sends no request (exit 4 if absent)",
        run_dir=False,
    )
    add("run-init", "create a new run directory with the adapted frozen corpus")
    command = add(
        "run-embed", "encode the whole corpus or the frozen questions with one model (live)"
    )
    command.add_argument("--model", required=True)
    command.add_argument("--part", required=True, choices=("documents", "queries"))
    command = add(
        "run-freeze", "freeze human-verified gold, model fingerprints and retrieval settings"
    )
    command.add_argument("--gold", required=True, type=Path)
    command.add_argument(
        "--history",
        nargs="*",
        default=[],
        type=Path,
        help="earlier stage reports with stage_action=expand, oldest first",
    )
    command = add("run-rank", "exact dense rankings from persisted vectors")
    command.add_argument("--model", required=True)
    command = add(
        "run-hybrid", "production hybrid rankings in a new Qdrant collection (live, diagnostic)"
    )
    command.add_argument("--model", required=True)
    add("run-score", "paired clustered stage report for every candidate against the baseline")


def _run(args) -> tuple[Any, int]:
    from sec_rag.bulk import quality_review, quality_run

    profile = quality_run.load_profile(args.profile)
    if args.command == "review-template":
        return _write_output(args.output, quality_review.review_template(profile)), 0
    if args.command in {"review-status", "apply-review"}:
        gold = quality_review.apply_review(profile, args.decisions)
        if args.command == "apply-review":
            _write_output(args.output, gold)
        return gold["review_status"], 0 if gold["review_status"]["freeze_ready"] else 3
    if args.command == "run-status":
        return quality_run.run_status(
            profile, args.run_dir, args.decisions, secret_check=not args.skip_secret_check
        ), 0
    if args.command == "preflight-baseline":
        result = quality_run.preflight_baseline(profile["protocol_config"])
        return result, 0 if result["key_present"] else 4
    if args.command == "run-init":
        return quality_run.init_run(profile, args.run_dir), 0
    if args.command == "run-embed":
        return quality_run.embed(profile, args.run_dir, args.model, args.part), 0
    if args.command == "run-freeze":
        receipt = quality_run.freeze_run(profile, args.run_dir, args.gold, args.history)
        return {
            "freeze_sha256": receipt["freeze_sha256"],
            "confirmatory_eligible": receipt["confirmatory_eligible"],
            "coverage": receipt["coverage"],
        }, 0
    if args.command == "run-rank":
        envelope = quality_run.rank(profile, args.run_dir, args.model)
        return {
            key: envelope[key]
            for key in ("mode", "model", "freeze_sha256", "corpus_chunks_encoded")
        }, 0
    if args.command == "run-hybrid":
        envelope = quality_run.hybrid(profile, args.run_dir, args.model)
        return {
            key: envelope[key]
            for key in ("mode", "model", "qdrant_collection", "corpus_chunks_encoded")
        }, 0
    report = quality_run.score_run(profile, args.run_dir)
    return {
        "gate_eligible": report["gate_eligible"],
        "gate_summary": report["gate_summary"],
        "stage_plan": report["stage_plan"],
    }, 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _legacy_parser(subparsers)
    _run_parser(subparsers)
    args = parser.parse_args(argv)
    try:
        if args.command in {"validate", "freeze", "retrieve", "score"}:
            _write_output(args.output, _legacy(args, parser))
            return 0
        result, code = _run(args)
    except (ValueError, FileExistsError, FileNotFoundError, KeyError) as error:
        print(json.dumps({"error": type(error).__name__, "detail": str(error)}), file=sys.stderr)
        raise SystemExit(2) from None
    if result is not None:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
