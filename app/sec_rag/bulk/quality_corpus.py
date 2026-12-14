"""Adapt the frozen primary-document corpus to the paired-evaluation corpus shape.

The frozen corpus (``corpus_manifest.json`` plus per-accession chunk archives)
is read-only input. Every byte identity is checked before use: the pinned
manifest digest, each chunk archive digest, chunk counts and ID-list digests,
and the human-review packet/catalog the reviewer actually saw. Derived fields:

* ``cluster_id`` joins the configured metadata fields (issuer CIK and report
  period), matching the review packet's question bundles; it must map one-to-one
  to the corpus ``bundle_id`` so originals and amendments share one bundle.
* ``size_bucket`` follows the protocol size definition on the packet's recorded
  sampled primaries (per form, lower half by raw bytes is short, ties by
  accession); non-sampled companions use the configured comparison rule. A later
  stage keeps every earlier document's recorded bucket (read from the previous
  frozen stage's evidence, failing closed when unavailable) and buckets new
  documents against the original thresholds with the same comparison rule.
* ``is_table`` marks chunks containing the parser's table-cell separator (the
  parser collapses all other whitespace, so the separator only arises from
  HTML ``td``/``th`` boundaries).
* ``amendment_of`` names the in-corpus original of an ``/A`` form.

No network, model, Qdrant or secret access occurs here.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

from sec_rag.bulk import evaluation

NON_SAMPLED_RULES = {"long_if_at_least_smallest_sampled_long_of_same_form"}
AMENDMENT_SUFFIX = "/A"  # SEC form-type protocol token


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact_sha256_matches(path: str | Path, expected: str) -> bool:
    """Line-ending-insensitive identity for repository-tracked text artifacts.

    Git ``core.autocrlf`` may check out LF files as CRLF (or the reverse); the
    pinned digest is accepted for the raw bytes or either line-ending form.
    """
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    candidates = {
        hashlib.sha256(value).hexdigest() for value in (raw, lf, lf.replace(b"\n", b"\r\n"))
    }
    return isinstance(expected, str) and expected.lower() in candidates


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluation_settings(profile: dict) -> dict:
    """Evaluator validation settings with the run profile as the single source of the SEC prefix."""
    return evaluation.validate_settings(
        {
            **evaluation.load_settings(),
            "required_source_url_prefix": profile["corpus_adapter"]["required_source_url_prefix"],
        }
    )


def write_new_json(path: str | Path, value: Any, *, indent: int | None = 2) -> Path:
    """Write JSON to a path that must not already exist (never overwrite)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    separators = None if indent else (",", ":")
    text = json.dumps(
        value, indent=indent, separators=separators, ensure_ascii=False, allow_nan=False
    )
    with target.open("x", encoding="utf-8") as handle:
        handle.write(text + "\n")
    return target


def load_bound_artifacts(profile: dict, *, check_binding: bool = True) -> dict:
    """Load manifest, review packet and catalog after checking every pinned identity."""
    manifest_path = profile["corpus_manifest"]["path"]
    manifest_bytes = Path(manifest_path).read_bytes()
    manifest_pin = profile["corpus_manifest"]["sha256"]
    if hashlib.sha256(manifest_bytes).hexdigest() != manifest_pin:
        raise ValueError(
            "frozen corpus manifest digest does not match the run profile (corpus manifest digest)"
        )
    if not artifact_sha256_matches(
        profile["review_packet"]["path"], profile["review_packet"]["sha256"]
    ):
        raise ValueError("review packet digest does not match the run profile (packet digest)")
    if not artifact_sha256_matches(
        profile["review_catalog"]["path"], profile["review_catalog"]["sha256"]
    ):
        raise ValueError("review catalog digest does not match the run profile (catalog digest)")
    bound = {
        "manifest": json.loads(manifest_bytes),
        "manifest_dir": Path(manifest_path).parent,
        "packet": read_json(profile["review_packet"]["path"]),
        "catalog": read_json(profile["review_catalog"]["path"]),
    }
    if check_binding:
        _check_binding(bound, profile)
    return bound


def _check_binding(bound: dict, profile: dict) -> None:
    manifest_pin = profile["corpus_manifest"]["sha256"]
    binding = bound["packet"]["corpus_binding"]
    if (
        binding["source_corpus_manifest_sha256"] != manifest_pin
        or bound["catalog"]["source_corpus_manifest_sha256"] != manifest_pin
    ):
        raise ValueError("review packet/catalog are bound to a different corpus manifest digest")
    if binding["corpus_catalog_sha256"] != profile["review_catalog"]["sha256"]:
        raise ValueError("review packet is bound to a different catalog digest")
    packet_protocol = bound["packet"]["protocol"]["sha256"]
    superseded = (profile["protocol_config"].get("supersedes_protocol") or {}).get("sha256")
    if packet_protocol != superseded and not artifact_sha256_matches(
        profile["protocol_path"], packet_protocol
    ):
        raise ValueError(
            "review packet was prepared under a protocol that is neither the run protocol "
            "nor the protocol it explicitly supersedes"
        )


def _archive_chunks(source: dict, manifest_dir: Path) -> list[dict]:
    path = Path(source["chunk_archive_path"])
    if not path.is_absolute():
        path = manifest_dir / path
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != source["chunk_archive_sha256"]:
        raise ValueError(f"chunk archive digest mismatch for {source['accession']}")
    chunks = json.loads(data)
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(chunks) != source["common_chunks"]:
        raise ValueError(f"chunk count mismatch for {source['accession']}")
    if (
        "chunk_ids_sha256" in source
        and hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest() != source["chunk_ids_sha256"]
    ):
        raise ValueError(f"chunk ID list digest mismatch for {source['accession']}")
    for chunk in chunks:
        metadata = chunk["metadata"]
        if (
            chunk["accession"] != source["accession"]
            or metadata["accession"] != source["accession"]
            or chunk["source_url"] != source["primary_url"]
            or chunk["source_sha256"] != source["raw_sha256"]
            or metadata["form"] != source["form"]
            or metadata["filed_date"] != source["filed_date"]
        ):
            raise ValueError(f"chunk provenance disagrees with manifest for {source['accession']}")
        if (
            chunk["text_end"] - chunk["text_start"] != len(chunk["text"])
            or not chunk["text"].strip()
        ):
            raise ValueError(f"chunk offsets/text invalid for {chunk['chunk_id']}")
    return chunks


def _size_buckets(sources: list[dict], packet: dict, rule: str) -> dict[str, str]:
    """Protocol size strata on recorded sampled primaries; companions by configured rule."""
    if rule not in NON_SAMPLED_RULES:
        raise ValueError(f"unsupported non-sampled size rule {rule!r}")
    by_accession = {source["accession"]: source for source in sources}
    recorded = packet["source_batch"]["raw_size_strata_by_form"]
    buckets: dict[str, str] = {}
    smallest_long: dict[str, int] = {}
    for form, strata in recorded.items():
        members = []
        for accession in strata:
            source = by_accession.get(accession)
            if source is None or source["form"] != form:
                raise ValueError(
                    f"sampled primary {accession} is not a {form} document in the corpus"
                )
            members.append(source)
        members.sort(key=lambda source: (source["raw_bytes"], source["accession"]))
        half = len(members) // 2
        for position, source in enumerate(members):
            buckets[source["accession"]] = "short" if position < half else "long"
        if {key: buckets[key] for key in strata} != strata:
            raise ValueError(
                f"recorded {form} size strata disagree with the protocol size definition"
            )
        longs = [source["raw_bytes"] for source in members[half:]]
        if longs:
            smallest_long[form] = min(longs)
    for source in sources:
        if source["accession"] in buckets:
            continue
        if source["form"] not in smallest_long:
            raise ValueError(
                f"no sampled {source['form']} primaries to classify {source['accession']}"
            )
        buckets[source["accession"]] = (
            "long" if source["raw_bytes"] >= smallest_long[source["form"]] else "short"
        )
    return buckets


def _pinned_stage_json(entry: dict, label: str) -> Any:
    path = Path(entry["path"])
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ValueError(f"previous stage evidence is unavailable: {label} ({path})") from error
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"previous stage evidence digest mismatch: {label}")
    return json.loads(data)


def previous_stage_documents(evidence: dict | None) -> dict[str, dict]:
    """Per-document size evidence recorded by the previous frozen stage; fails closed.

    The previous run corpus is accepted only when every chunk reproduces the
    chunk digest the previous stage report froze, so the recorded buckets are
    exactly the ones that stage was scored with.
    """
    if not evidence:
        raise ValueError(
            "a later stage requires previous stage evidence (corpus_adapter.previous_stage_evidence)"
        )
    corpus = _pinned_stage_json(evidence["run_corpus"], "previous run corpus")
    report = _pinned_stage_json(evidence["stage_report"], "previous stage report")
    frozen = report["chunk_spec_sha256"]
    chunks = {chunk["chunk_id"]: chunk for chunk in corpus["chunks"]}
    if set(chunks) != set(frozen) or any(
        evaluation.digest(chunk) != frozen[key] for key, chunk in chunks.items()
    ):
        raise ValueError("previous run corpus does not reproduce the chunks its stage report froze")
    documents: dict[str, dict] = {}
    for chunk in chunks.values():
        entry = {
            "form": chunk["form"],
            "raw_bytes": chunk["raw_bytes"],
            "size_bucket": chunk["size_bucket"],
        }
        if documents.setdefault(chunk["accession"], entry) != entry:
            raise ValueError(
                f"previous stage size evidence is inconsistent for {chunk['accession']}"
            )
    return documents


def _expansion_size_buckets(
    sources: list[dict], packet: dict, rule: str, previous: dict[str, dict]
) -> tuple[dict[str, str], dict]:
    """Size buckets for a stage that keeps every earlier document and adds new ones.

    Earlier documents keep the bucket their stage recorded. A new document is
    bucketed against the original thresholds, by the same rule the first stage
    used for non-sampled documents: long iff its raw bytes are at least the
    smallest raw size of an earlier long document of the same form. The
    threshold and actual bytes of every new document are returned as the basis.
    """
    if rule not in NON_SAMPLED_RULES:
        raise ValueError(f"unsupported non-sampled size rule {rule!r}")
    by_accession = {source["accession"]: source for source in sources}
    missing = sorted(set(previous) - set(by_accession))
    if missing:
        raise ValueError(f"expansion dropped documents of the previous stage: {', '.join(missing)}")
    for accession, entry in previous.items():
        source = by_accession[accession]
        if source["form"] != entry["form"] or source["raw_bytes"] != entry["raw_bytes"]:
            raise ValueError(f"expansion changed the previous stage document {accession}")
    recorded = packet["source_batch"]["raw_size_strata_by_form"]
    if any(
        previous.get(accession, {}).get("size_bucket") != bucket
        for strata in recorded.values()
        for accession, bucket in strata.items()
    ):
        raise ValueError(
            "review packet size strata disagree with the previous stage's recorded buckets"
        )
    thresholds: dict[str, int] = {}
    for entry in previous.values():
        if entry["size_bucket"] == "long":
            thresholds[entry["form"]] = min(
                thresholds.get(entry["form"], entry["raw_bytes"]), entry["raw_bytes"]
            )
    buckets = {accession: entry["size_bucket"] for accession, entry in previous.items()}
    added = {}
    for source in sources:
        if source["accession"] in previous:
            continue
        if source["form"] not in thresholds:
            raise ValueError(
                f"no earlier long {source['form']} document to classify {source['accession']}"
            )
        threshold = thresholds[source["form"]]
        bucket = "long" if source["raw_bytes"] >= threshold else "short"
        buckets[source["accession"]] = bucket
        added[source["accession"]] = {
            "form": source["form"],
            "raw_bytes": source["raw_bytes"],
            "threshold_bytes": threshold,
            "size_bucket": bucket,
        }
    basis = {
        "rule": rule,
        "previous_stage_documents": len(previous),
        "thresholds_by_form": dict(sorted(thresholds.items())),
        "new_documents": added,
    }
    return buckets, basis


def build_corpus(profile: dict) -> dict:
    """Return the deterministic evaluation corpus for the pinned frozen corpus."""
    bound = load_bound_artifacts(profile, check_binding=False)
    manifest, packet, catalog = bound["manifest"], bound["packet"], bound["catalog"]
    adapter = profile["corpus_adapter"]
    if manifest.get("failures") or manifest.get("complete") is not True:
        raise ValueError("frozen corpus manifest is incomplete or records failures")
    sources = manifest["raw_sources"]
    accessions = [source["accession"] for source in sources]
    if len(accessions) != len(set(accessions)):
        raise ValueError("duplicate accession in corpus manifest")
    archives = {
        source["accession"]: _archive_chunks(source, bound["manifest_dir"]) for source in sources
    }
    _check_binding(
        bound, profile
    )  # after manifest-internal integrity, so tampering is named precisely
    size_basis = None
    if profile["stage_index"] == 0:
        if adapter.get("previous_stage_evidence"):
            raise ValueError("the first stage has no previous stage evidence")
        buckets = _size_buckets(sources, packet, adapter["non_sampled_size_rule"])
    else:
        buckets, size_basis = _expansion_size_buckets(
            sources,
            packet,
            adapter["non_sampled_size_rule"],
            previous_stage_documents(adapter.get("previous_stage_evidence")),
        )
    versions = {
        (chunk["parser_version"], chunk["chunker_version"])
        for chunks in archives.values()
        for chunk in chunks
    }
    if len(versions) != 1:
        raise ValueError("frozen corpus mixes parser/chunker versions")
    parser_version, chunker_version = versions.pop()

    separator = adapter["cluster_id_separator"]
    clusters: dict[str, str] = {}
    cluster_bundle: dict[str, str] = {}
    bundle_cluster: dict[str, str] = {}
    for source in sources:
        metadata = archives[source["accession"]][0]["metadata"]
        cluster = separator.join(str(metadata[field]) for field in adapter["cluster_id_fields"])
        bundle = metadata["bundle_id"]
        if (
            cluster_bundle.setdefault(cluster, bundle) != bundle
            or bundle_cluster.setdefault(bundle, cluster) != cluster
        ):
            raise ValueError("issuer/report cluster IDs do not map one-to-one to corpus bundle IDs")
        clusters[source["accession"]] = cluster

    amendment_of: dict[str, str | None] = {}
    for source in sources:
        related = archives[source["accession"]][0]["metadata"]["amendment_relationship"][
            "related_accessions"
        ]
        if source["form"].endswith(AMENDMENT_SUFFIX):
            originals = [accession for accession in related if accession in archives]
            if len(originals) > 1:
                raise ValueError(f"ambiguous original for amendment {source['accession']}")
            if originals and clusters[originals[0]] != clusters[source["accession"]]:
                raise ValueError(
                    f"amendment {source['accession']} and its original are in different bundles"
                )
            amendment_of[source["accession"]] = originals[0] if originals else None
        else:
            amendment_of[source["accession"]] = None

    prefix = adapter["required_source_url_prefix"]
    table_separator = adapter["table_cell_separator"]
    chunks = []
    for source in sources:
        for chunk in archives[source["accession"]]:
            metadata = chunk["metadata"]
            if not chunk["source_url"].startswith(prefix):
                raise ValueError(
                    f"chunk {chunk['chunk_id']} source is not a primary SEC archive document"
                )
            if metadata.get("bundle_id") != cluster_bundle[clusters[source["accession"]]]:
                raise ValueError(f"chunk {chunk['chunk_id']} bundle metadata is inconsistent")
            chunks.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "accession": source["accession"],
                    "form": source["form"],
                    "issuer_id": metadata["cik"],
                    "report_period": metadata["report_period"],
                    "cluster_id": clusters[source["accession"]],
                    "filed_year": date.fromisoformat(source["filed_date"]).year,
                    "size_bucket": buckets[source["accession"]],
                    "raw_bytes": source["raw_bytes"],
                    "section": chunk["section_id"],
                    "section_title": chunk["section_title"],
                    "is_table": table_separator in chunk["text"],
                    "amendment_of": amendment_of[source["accession"]],
                    "source_url": chunk["source_url"],
                    "source_sha256": chunk["source_sha256"],
                    "text_start": chunk["text_start"],
                    "text_end": chunk["text_end"],
                }
            )
    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ID in frozen corpus")
    catalog_texts = {chunk["chunk_id"]: chunk["text"] for chunk in catalog["chunks"]}
    if catalog_texts != {chunk["chunk_id"]: chunk["text"] for chunk in chunks}:
        raise ValueError("review catalog chunks differ from the frozen corpus")
    for query in packet["queries"]:
        if clusters.get(query["accession"]) != query["cluster_id"]:
            raise ValueError(
                f"packet question {query['query_id']} bundle disagrees with the corpus"
            )
    corpus = {
        "schema_version": 1,
        "corpus_kind": "secrag_quality_evaluation_corpus",
        "evidence_kind": profile["evidence_kind"],
        "corpus_version": manifest["corpus_version"],
        "parser_version": parser_version,
        "chunker_version": chunker_version,
        "source_manifest_sha256": profile["corpus_manifest"]["sha256"],
        "review_catalog_sha256": profile["review_catalog"]["sha256"],
        "adapter": adapter,
        "chunks": chunks,
    }
    if size_basis is not None:
        corpus["size_bucket_basis"] = size_basis
    return corpus
