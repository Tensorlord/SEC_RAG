"""Versioned, auditable execution of the paired retrieval-quality protocol.

A run directory holds every intermediate artifact so scoring can be repeated
and audited: the adapted corpus, per-model document and query vectors, the
freeze receipt, dense rankings, separate production-hybrid rankings and the
candidate stage report. Every output is created exclusively; nothing is ever
overwritten. Live steps (local GPU encoding, the bounded OpenAI baseline and
the Qdrant-backed hybrid path) run only when explicitly invoked; importing this
module loads no model, secret, network client or GPU library.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sec_rag.bulk import evaluation
from sec_rag.bulk.quality_corpus import (
    artifact_sha256_matches,
    build_corpus,
    evaluation_settings,
    file_sha256,
    read_json,
    write_new_json,
)

__all__ = ["artifact_sha256_matches"]

PROFILE_KINDS = {"actual_sec_corpus", "synthetic_test_only"}
BASELINE = "baseline"


# --------------------------------------------------------------------------- profile


def load_profile(path: str | Path, override: dict | None = None) -> dict:
    """Load a run profile; relative paths resolve against the profile's directory."""
    source = Path(path).resolve()
    raw = copy.deepcopy(override) if override is not None else read_json(source)
    if raw.get("schema_version") != 1:
        raise ValueError("unsupported quality run profile schema")
    if raw.get("evidence_kind") not in PROFILE_KINDS:
        raise ValueError("profile evidence_kind must be actual_sec_corpus or synthetic_test_only")
    base = source.parent

    def resolve(value: str | None) -> Path | None:
        if value is None:
            return None
        candidate = Path(value)
        return candidate if candidate.is_absolute() else (base / candidate).resolve()

    profile = copy.deepcopy(raw)
    profile["profile_path"] = source
    profile["profile_sha256"] = evaluation.digest(raw)
    profile["protocol_path"] = resolve(raw["protocol"])
    profile["protocol_config"] = evaluation.load_protocol(profile["protocol_path"])
    stage_index = raw.get("stage_index")
    if (
        isinstance(stage_index, bool)
        or not isinstance(stage_index, int)
        or not 0 <= stage_index < len(profile["protocol_config"]["cluster_targets"])
    ):
        raise ValueError("profile stage_index must select one of the protocol cluster_targets")
    for key in ("corpus_manifest", "review_packet", "review_catalog"):
        profile[key] = {"path": resolve(raw[key]["path"]), "sha256": raw[key]["sha256"]}
    profile["output_root"] = resolve(raw["output_root"])
    names = []
    for candidate in profile["candidates"]:
        if candidate["kind"] != "local" or candidate["name"] == BASELINE:
            raise ValueError("candidates must be local models with non-baseline names")
        candidate["config"] = resolve(candidate["config"])
        names.append(candidate["name"])
    if not names or len(names) != len(set(names)):
        raise ValueError("candidate names must be nonempty and unique")
    if profile["baseline"] != {"name": BASELINE, "kind": "openai"}:
        raise ValueError("baseline must be the bounded OpenAI identity 'baseline'")
    if profile["hybrid"]["filters"] != {}:
        raise ValueError("hybrid comparisons must not use source filters")
    return profile


def model_names(profile: dict) -> list[str]:
    return [candidate["name"] for candidate in profile["candidates"]] + [BASELINE]


def config_fingerprints(paths: dict[str, Path], parser_version: str, chunker_version: str) -> dict:
    """Config-only fingerprints; LocalEmbeddingConfig does not import torch or load assets."""
    from sec_rag.index.local_embedder import LocalEmbeddingConfig

    return {
        name: LocalEmbeddingConfig.from_path(path).index_fingerprint(
            parser_version, chunker_version
        )
        for name, path in paths.items()
    }


def expected_fingerprint(profile: dict, model: str, corpus: dict) -> dict:
    """Fingerprint the frozen model identity from configuration, failing closed on drift."""
    parser_version, chunker_version = corpus["parser_version"], corpus["chunker_version"]
    if model == BASELINE:
        baseline = evaluation.BoundedOpenAIBaseline(
            profile["protocol_config"]["baseline"], client=None
        )
        return baseline.index_fingerprint(parser_version, chunker_version)
    candidate = next((item for item in profile["candidates"] if item["name"] == model), None)
    if candidate is None:
        raise ValueError(f"unknown model {model!r}")
    fingerprint = config_fingerprints(
        {model: candidate["config"]}, parser_version, chunker_version
    )[model]
    if fingerprint["sha256"] != candidate["expected_fingerprint_sha256"]:
        raise ValueError(
            f"configured fingerprint for {model} is {fingerprint['sha256']}, profile expects "
            f"{candidate['expected_fingerprint_sha256']} (model fingerprint drift)"
        )
    return fingerprint


def frozen_hybrid_config(profile: dict) -> dict:
    protocol = profile["protocol_config"]
    hybrid = profile["hybrid"]
    return {
        "source": protocol["hybrid"]["source"],
        "gate_eligible": protocol["hybrid"]["gate_eligible"],
        "implementation": hybrid["implementation"],
        "fusion": "rrf_dense_plus_bm25_sparse",
        "top_k": protocol["k"],
        "filters": hybrid["filters"],
        "vector_source": hybrid["vector_source"],
    }


def default_embedder_factory(profile: dict) -> Callable[[str], Any]:
    """Live adapters: pinned local model on its configured device, or the bounded OpenAI baseline."""

    def factory(model: str):
        if model == BASELINE:
            return evaluation.BoundedOpenAIBaseline.from_secret_storage(
                profile["protocol_config"]["baseline"]
            )
        from sec_rag.index.local_embedder import LocalEmbedder, LocalEmbeddingConfig

        candidate = next(item for item in profile["candidates"] if item["name"] == model)
        return LocalEmbedder(LocalEmbeddingConfig.from_path(candidate["config"]))

    return factory


# --------------------------------------------------------------------------- run directory


def _paths(run_dir: Path) -> dict[str, Path]:
    return {
        "manifest": run_dir / "run_manifest.json",
        "corpus": run_dir / "corpus.json",
        "gold": run_dir / "gold.json",
        "models": run_dir / "models.json",
        "history": run_dir / "history.json",
        "receipt": run_dir / "receipt.json",
    }


def _vectors_path(run_dir: Path, model: str, part: str) -> Path:
    return run_dir / "vectors" / f"{model}.{part}.json"


def _rankings_path(run_dir: Path, model: str, mode: str) -> Path:
    return run_dir / "rankings" / f"{model}.{mode}.json"


def init_run(profile: dict, run_dir: str | Path) -> dict:
    """Create a new run directory with the adapted, digest-checked corpus."""
    run_dir = Path(run_dir).resolve()
    root = profile["output_root"]
    if root is not None and not run_dir.is_relative_to(root):
        raise ValueError(f"run directory must be inside the profile output root {root}")
    corpus = build_corpus(profile)
    run_dir.mkdir(parents=True, exist_ok=False)
    paths = _paths(run_dir)
    write_new_json(paths["corpus"], corpus)
    manifest = {
        "schema_version": 1,
        "run_id": run_dir.name,
        "created_at": datetime.now(UTC).isoformat(),
        "profile_id": profile["profile_id"],
        "profile_sha256": profile["profile_sha256"],
        "protocol_id": profile["protocol_config"]["protocol_id"],
        "protocol_sha256": evaluation.digest(profile["protocol_config"]),
        "corpus_manifest_sha256": profile["corpus_manifest"]["sha256"],
        "review_packet_sha256": profile["review_packet"]["sha256"],
        "review_catalog_sha256": profile["review_catalog"]["sha256"],
        "corpus_sha256": evaluation.digest(corpus),
        "evidence_kind": profile["evidence_kind"],
        "corpus_chunks": len(corpus["chunks"]),
    }
    write_new_json(paths["manifest"], manifest)
    return manifest


def _load_run(profile: dict, run_dir: Path) -> tuple[dict, dict]:
    paths = _paths(run_dir)
    manifest = read_json(paths["manifest"])
    corpus = read_json(paths["corpus"])
    if (
        manifest["protocol_sha256"] != evaluation.digest(profile["protocol_config"])
        or manifest["corpus_manifest_sha256"] != profile["corpus_manifest"]["sha256"]
        or manifest["evidence_kind"] != profile["evidence_kind"]
        or manifest["corpus_sha256"] != evaluation.digest(corpus)
    ):
        raise ValueError(
            "run directory belongs to a different protocol/corpus or its corpus changed"
        )
    return manifest, corpus


def _load_frozen(profile: dict, run_dir: Path) -> tuple[dict, dict, dict, list]:
    _, corpus = _load_run(profile, run_dir)
    paths = _paths(run_dir)
    receipt, gold, history = (
        read_json(paths["receipt"]),
        read_json(paths["gold"]),
        read_json(paths["history"]),
    )
    evaluation.check_receipt(receipt, profile["protocol_config"], corpus, gold)
    if receipt["history_sha256"] != evaluation.digest(history):
        raise ValueError("stage history does not match the freeze receipt")
    return receipt, corpus, gold, history


# --------------------------------------------------------------------------- freeze


def freeze_run(
    profile: dict, run_dir: str | Path, gold_path: str | Path, history_paths: Iterable[str | Path]
) -> dict:
    """Freeze questions, judgments, corpus, model fingerprints and retrieval settings."""
    from sec_rag.bulk import quality_review

    run_dir = Path(run_dir).resolve()
    _, corpus = _load_run(profile, run_dir)
    protocol = profile["protocol_config"]
    gold = read_json(gold_path)
    if gold.get("corpus_sha256") != evaluation.digest(corpus):
        raise ValueError("gold file was produced for a different evaluation corpus")
    history = [read_json(path) for path in history_paths]
    if len(history) != profile["stage_index"]:
        raise ValueError(
            f"{len(history)} earlier stage reports supplied but the profile stage_index is "
            f"{profile['stage_index']}; the stage history must match the profile stage"
        )
    status = quality_review.review_status(
        gold,
        corpus,
        protocol,
        stage_index=profile["stage_index"],
        settings=evaluation_settings(profile),
    )
    if not status["freeze_ready"]:
        raise ValueError(status["summary"])
    models = {name: expected_fingerprint(profile, name, corpus) for name in model_names(profile)}
    for name in models:
        vectors = _vectors_path(run_dir, name, "documents")
        if vectors.exists() and read_json(vectors)["fingerprint"] != models[name]:
            raise ValueError(f"persisted {name} document vectors use a different model fingerprint")
    receipt = evaluation.freeze(
        protocol,
        corpus,
        gold,
        models,
        history,
        hybrid_config=frozen_hybrid_config(profile),
        settings=evaluation_settings(profile),
    )
    paths = _paths(run_dir)
    write_new_json(paths["gold"], gold)
    write_new_json(paths["models"], models)
    write_new_json(paths["history"], history)
    write_new_json(paths["receipt"], receipt)
    return receipt


# --------------------------------------------------------------------------- encoding


def embed(
    profile: dict,
    run_dir: str | Path,
    model: str,
    part: str,
    *,
    embedder_factory: Callable[[str], Any] | None = None,
) -> dict:
    """Encode the whole frozen corpus (``documents``) or the frozen questions (``queries``)."""
    run_dir = Path(run_dir).resolve()
    if model not in model_names(profile) or part not in {"documents", "queries"}:
        raise ValueError("unknown model or encoding part")
    _, corpus = _load_run(profile, run_dir)
    output = _vectors_path(run_dir, model, part)
    if output.exists():
        raise FileExistsError(f"{output} already exists; start a new run instead of overwriting")
    fingerprint = expected_fingerprint(profile, model, corpus)
    if part == "documents":
        texts = [chunk["text"] for chunk in corpus["chunks"]]
        ids = [chunk["chunk_id"] for chunk in corpus["chunks"]]
        binding = {
            "corpus_sha256": evaluation.digest(corpus),
            "chunk_ids": ids,
            "document_texts_sha256": evaluation.digest(texts),
        }
    else:
        receipt, _, gold, _ = _load_frozen(profile, run_dir)
        if receipt["models"][model] != fingerprint:
            raise ValueError(f"{model} fingerprint differs from the freeze receipt")
        texts = [query["question"] for query in gold["queries"]]
        ids = [query["query_id"] for query in gold["queries"]]
        binding = {
            "freeze_sha256": receipt["freeze_sha256"],
            "query_ids": ids,
            "questions_sha256": evaluation.digest(texts),
        }
    if model == BASELINE:
        bounds = profile["protocol_config"]["baseline"]
        limit = bounds["max_corpus_chunks"] if part == "documents" else bounds["max_queries"]
        if len(texts) > limit:
            raise ValueError("baseline input exceeds the bounded sample")
    embedder = (embedder_factory or default_embedder_factory(profile))(model)
    actual = embedder.index_fingerprint(corpus["parser_version"], corpus["chunker_version"])
    if actual != fingerprint:
        raise ValueError(
            f"loaded {model} embedder fingerprint does not match the frozen configuration"
        )
    vectors = (
        embedder.embed_documents(texts) if part == "documents" else embedder.embed_queries(texts)
    )
    dimensions = (
        fingerprint["dimensions"] if model == BASELINE else fingerprint["embedding"]["dimensions"]
    )
    evaluation.normalized_vectors(vectors, len(texts), dimensions)
    artifact = {
        "schema_version": 1,
        "artifact_kind": f"{part}_vectors",
        "model": model,
        "run_id": run_dir.name,
        "created_at": datetime.now(UTC).isoformat(),
        "fingerprint": fingerprint,
        "fingerprint_sha256": evaluation.digest(fingerprint),
        **binding,
        "dimensions": len(vectors[0]),
        "vectors_sha256": evaluation.digest(vectors),
        "vectors": vectors,
    }
    write_new_json(output, artifact, indent=None)
    return {key: value for key, value in artifact.items() if key != "vectors"}


def _verified_vectors(
    run_dir: Path, model: str, receipt: dict, corpus: dict, gold: dict
) -> tuple[dict, dict]:
    documents = read_json(_vectors_path(run_dir, model, "documents"))
    queries = read_json(_vectors_path(run_dir, model, "queries"))
    frozen = receipt["models"][model]
    for artifact in (documents, queries):
        if (
            artifact["fingerprint_sha256"] != evaluation.digest(frozen)
            or artifact["fingerprint"] != frozen
        ):
            raise ValueError(f"{model} vector artifact fingerprint does not match the frozen model")
        if artifact["vectors_sha256"] != evaluation.digest(artifact["vectors"]):
            raise ValueError(f"{model} vector digest mismatch")
    chunk_ids = [chunk["chunk_id"] for chunk in corpus["chunks"]]
    if (
        documents["chunk_ids"] != chunk_ids
        or documents["corpus_sha256"] != receipt["corpus_sha256"]
        or documents["document_texts_sha256"]
        != evaluation.digest([chunk["text"] for chunk in corpus["chunks"]])
    ):
        raise ValueError(f"{model} vector artifact chunk IDs differ from the frozen corpus")
    query_ids = [query["query_id"] for query in gold["queries"]]
    if (
        queries["query_ids"] != query_ids
        or queries["freeze_sha256"] != receipt["freeze_sha256"]
        or queries["questions_sha256"]
        != evaluation.digest([query["question"] for query in gold["queries"]])
    ):
        raise ValueError(f"{model} query vectors do not match the frozen questions")
    return documents, queries


def rank(profile: dict, run_dir: str | Path, model: str) -> dict:
    """Exact cosine rankings over the entire frozen corpus from persisted vectors."""
    run_dir = Path(run_dir).resolve()
    output = _rankings_path(run_dir, model, "dense")
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    receipt, corpus, gold, _ = _load_frozen(profile, run_dir)
    documents, queries = _verified_vectors(run_dir, model, receipt, corpus, gold)
    rankings = evaluation.rank_vectors(
        documents["vectors"],
        queries["vectors"],
        documents["chunk_ids"],
        queries["query_ids"],
        depth=profile["protocol_config"]["k"],
    )
    envelope = {
        "mode": "dense",
        "model": model,
        "freeze_sha256": receipt["freeze_sha256"],
        "corpus_sha256": receipt["corpus_sha256"],
        "model_fingerprint_sha256": evaluation.digest(receipt["models"][model]),
        "retrieval_config_sha256": evaluation.digest(receipt["retrieval"]["dense"]),
        "identity": evaluation.corpus_identity(corpus, gold),
        "corpus_chunks_encoded": len(documents["chunk_ids"]),
        "document_vectors_sha256": documents["vectors_sha256"],
        "query_vectors_sha256": queries["vectors_sha256"],
        "vector_artifact_sha256": {
            part: file_sha256(_vectors_path(run_dir, model, part))
            for part in ("documents", "queries")
        },
        "rankings": rankings,
    }
    write_new_json(output, envelope)
    return envelope


# --------------------------------------------------------------------------- production hybrid


def collection_name(profile: dict, run_dir: str | Path, model: str) -> str:
    raw = f"{profile['hybrid']['collection_prefix']}{Path(run_dir).name}_{model}".lower()
    return re.sub(r"[^a-z0-9_]", "_", raw)


class _PersistedDocumentVectors:
    """Feeds frozen document vectors to the production upsert path (no re-encoding)."""

    def __init__(self, texts: list[str], vectors: list[list[float]]):
        self.texts, self.vectors, self.dimensions = texts, vectors, len(vectors[0])

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if texts != self.texts:
            raise ValueError("hybrid indexing received texts other than the frozen corpus")
        return self.vectors


class _PersistedQueryVectors:
    """Feeds frozen query vectors to the production hybrid search (query role only)."""

    def __init__(self, questions: list[str], vectors: list[list[float]]):
        if len(set(questions)) != len(questions):
            raise ValueError("hybrid query lookup requires unique questions")
        self.lookup = dict(zip(questions, vectors, strict=True))
        self.dimensions = len(vectors[0])

    def embed_query(self, text: str) -> list[float]:
        return self.lookup[text]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        # Older hybrid_search calls embed_texts for the query; answer with query vectors.
        return [self.lookup[text] for text in texts]


def hybrid(profile: dict, run_dir: str | Path, model: str) -> dict:
    """Production-style hybrid rankings (dense + BM25 sparse, RRF) as a separate diagnostic.

    A new Qdrant collection is created from the persisted frozen vectors; an
    existing collection of the same name is never reused or overwritten.
    """
    from sec_rag.index import vector_store

    run_dir = Path(run_dir).resolve()
    url = profile["hybrid"]["qdrant_url"]
    if not url:
        raise ValueError("hybrid qdrant_url is not configured in the run profile")
    output = _rankings_path(run_dir, model, "hybrid")
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    receipt, corpus, gold, _ = _load_frozen(profile, run_dir)
    documents, queries = _verified_vectors(run_dir, model, receipt, corpus, gold)
    frozen = receipt["retrieval"]["hybrid"]
    name = collection_name(profile, run_dir, model)
    client = vector_store._make_client(url)
    if name in {collection.name for collection in client.get_collections().collections}:
        raise FileExistsError(
            f"Qdrant collection {name} already exists; refusing to reuse or overwrite it"
        )
    chunks = corpus["chunks"]
    vector_store.ensure_collection(url, documents["dimensions"], collection_name=name)
    upserted = vector_store.upsert_chunks(
        chunks,
        _PersistedDocumentVectors([chunk["text"] for chunk in chunks], documents["vectors"]),
        url,
        collection_name=name,
    )
    if upserted != len(chunks) or client.count(collection_name=name, exact=True).count != len(
        chunks
    ):
        raise ValueError("hybrid collection does not contain exactly the frozen corpus")
    encoder = _PersistedQueryVectors(
        [query["question"] for query in gold["queries"]], queries["vectors"]
    )
    known = {chunk["chunk_id"] for chunk in chunks}
    rankings = {}
    for query in gold["queries"]:
        results = vector_store.hybrid_search(
            query["question"],
            encoder,
            url,
            filters=frozen["filters"] or None,
            top_k=frozen["top_k"],
            collection_name=name,
        )
        ids = [result["chunk_id"] for result in results]
        if len(ids) != len(set(ids)) or not set(ids) <= known or len(ids) > frozen["top_k"]:
            raise ValueError("hybrid search returned unknown, duplicate or excess chunk IDs")
        rankings[query["query_id"]] = ids
    envelope = {
        "mode": "hybrid",
        "model": model,
        "freeze_sha256": receipt["freeze_sha256"],
        "corpus_sha256": receipt["corpus_sha256"],
        "model_fingerprint_sha256": evaluation.digest(receipt["models"][model]),
        "retrieval_config_sha256": evaluation.digest(frozen),
        "identity": evaluation.corpus_identity(corpus, gold),
        "corpus_chunks_encoded": len(chunks),
        "qdrant_collection": name,
        "document_vectors_sha256": documents["vectors_sha256"],
        "query_vectors_sha256": queries["vectors_sha256"],
        "rankings": rankings,
    }
    write_new_json(output, envelope)
    return envelope


# --------------------------------------------------------------------------- scoring


def score_run(profile: dict, run_dir: str | Path) -> dict:
    """Paired, clustered stage report for every candidate against the same baseline."""
    run_dir = Path(run_dir).resolve()
    receipt, corpus, gold, history = _load_frozen(profile, run_dir)
    dense, hybrid_rankings = {}, {}
    for name in model_names(profile):
        path = _rankings_path(run_dir, name, "dense")
        if not path.exists():
            raise ValueError(f"missing dense rankings for {name}")
        dense[name] = read_json(path)
        hybrid_path = _rankings_path(run_dir, name, "hybrid")
        if hybrid_path.exists():
            hybrid_rankings[name] = read_json(hybrid_path)
    baseline_dense = dense.pop(BASELINE)
    baseline_hybrid = hybrid_rankings.pop(BASELINE, None)
    report = evaluation.evaluate_candidates(
        receipt,
        profile["protocol_config"],
        corpus,
        gold,
        dense,
        baseline_dense,
        hybrid=hybrid_rankings if baseline_hybrid else None,
        baseline_hybrid=baseline_hybrid,
        history=history,
        settings=evaluation_settings(profile),
    )
    report["run"] = {
        "run_id": run_dir.name,
        "profile_id": profile["profile_id"],
        "receipt_file_sha256": file_sha256(_paths(run_dir)["receipt"]),
        "rankings_file_sha256": {
            path.name: file_sha256(path) for path in sorted((run_dir / "rankings").glob("*.json"))
        },
    }
    output = run_dir / "reports" / f"stage-{report['clusters']}.json"
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    write_new_json(output, report)
    return report


# --------------------------------------------------------------------------- status and preflight


SECRET_VARIABLE = "OPENAI_API_KEY"


def _env_shadow(secret_file: str, environ: Mapping[str, str]) -> bool:
    """True when the process environment would override the key stored in the secret file.

    Settings give an environment variable precedence over the dotenv file, so a
    variable that exists and differs from the file's key silently replaces it.
    Only the boolean is returned, never either value.
    """
    if SECRET_VARIABLE not in environ:
        return False
    from dotenv import dotenv_values

    path = Path(secret_file)
    stored = dotenv_values(path).get(SECRET_VARIABLE) if path.is_file() else None
    return environ[SECRET_VARIABLE] != stored


def preflight_baseline(
    protocol: dict,
    *,
    settings_factory: Callable[[str], Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict:
    """Report whether the baseline key is available through existing settings.

    Sends no provider request and never returns the key or any settings input value.
    ``env_shadow`` is true when the process environment holds a different key than
    the secret file, in which case the baseline would not use the file's key.
    """
    if settings_factory is None:

        def settings_factory(path):
            from sec_rag.config import Settings

            return Settings(_env_file=path)

    baseline = protocol["baseline"]
    result = {
        "provider": baseline["provider"],
        "model": baseline["model"],
        "secret_file": baseline["secret_file"],
        "key_present": False,
        "env_shadow": _env_shadow(
            baseline["secret_file"], os.environ if environ is None else environ
        ),
        "status": "blocked_on_user",
        "invalid_settings_fields": [],
        "requests_sent": 0,
        "note": (
            "Key presence is not key validity: the key is not verified here, and the provider may "
            "still reject it. No embedding or other provider request was sent and no secret value "
            "is reported."
        ),
    }
    try:
        settings = settings_factory(baseline["secret_file"])
    except Exception as error:  # noqa: BLE001 - report the failure class/field names only
        errors = getattr(error, "errors", None)
        if callable(errors):
            result["invalid_settings_fields"] = sorted(
                {str(item["loc"][0]) for item in errors() if item.get("loc")}
            )
        result["settings_error_type"] = type(error).__name__
        return result
    key = getattr(settings, "OPENAI_API_KEY", None)
    if isinstance(key, str) and key.strip():
        result["key_present"] = True
        result["status"] = "key_present_unverified"
    return result


def _state(path: Path) -> str:
    return "done" if path.exists() else "missing"


def run_status(
    profile: dict,
    run_dir: str | Path | None = None,
    decision_paths: Iterable[str | Path] = (),
    *,
    settings_factory: Callable[[str], Any] | None = None,
    secret_check: bool = True,
) -> dict:
    """Prerequisites and run progress as JSON-ready data (no model, GPU, Qdrant or provider access)."""
    from sec_rag.bulk import quality_review

    prerequisites: dict[str, dict] = {}
    corpus = None
    try:
        corpus = build_corpus(profile)
        prerequisites["corpus_manifest_digest"] = {
            "met": True,
            "detail": f"{len(corpus['chunks'])} chunks; manifest {profile['corpus_manifest']['sha256']}; "
            f"evaluation corpus digest {evaluation.digest(corpus)}",
        }
    except (ValueError, OSError, KeyError) as error:
        prerequisites["corpus_manifest_digest"] = {"met": False, "detail": str(error)}
    decision_paths = list(decision_paths)
    if corpus is None or not decision_paths:
        prerequisites["gold_approval"] = {
            "met": False,
            "detail": "no human decision files supplied"
            if corpus is not None
            else "corpus prerequisite unmet",
        }
    else:
        try:
            status = quality_review.apply_review(profile, decision_paths)["review_status"]
            prerequisites["gold_approval"] = {
                "met": status["freeze_ready"],
                "detail": status["summary"],
            }
        except (ValueError, OSError, KeyError) as error:
            prerequisites["gold_approval"] = {"met": False, "detail": str(error)}
    models = {}
    for candidate in profile["candidates"]:
        try:
            versions = corpus or {"parser_version": None, "chunker_version": None}
            fingerprint = expected_fingerprint(profile, candidate["name"], versions)
            models[candidate["name"]] = {"met": True, "detail": fingerprint["sha256"]}
        except (ValueError, OSError, KeyError, TypeError) as error:
            models[candidate["name"]] = {"met": False, "detail": str(error)}
    prerequisites["model_configs"] = {
        "met": all(item["met"] for item in models.values()),
        "models": models,
    }
    if secret_check:
        preflight = preflight_baseline(
            profile["protocol_config"], settings_factory=settings_factory
        )
        prerequisites["openai_key_present"] = {
            "met": preflight["key_present"],
            "detail": preflight["status"],
            "invalid_settings_fields": preflight["invalid_settings_fields"],
        }
    else:
        prerequisites["openai_key_present"] = {"met": None, "state": "not_checked"}
    prerequisites["gpu"] = {
        "met": None,
        "state": "not_checked",
        "detail": "not checked by the preflight; verified only at live local encoding",
    }
    prerequisites["qdrant"] = {
        "met": None,
        "state": "not_checked",
        "configured": bool(profile["hybrid"]["qdrant_url"]),
    }
    steps: dict[str, Any] = {}
    if run_dir is not None:
        run_dir = Path(run_dir).resolve()
        paths = _paths(run_dir)
        steps = {key: _state(paths[key]) for key in ("corpus", "receipt")}
        for name in model_names(profile):
            steps[name] = {
                f"{part}_vectors": _state(_vectors_path(run_dir, name, part))
                for part in ("documents", "queries")
            }
            steps[name].update(
                {
                    f"{mode}_rankings": _state(_rankings_path(run_dir, name, mode))
                    for mode in ("dense", "hybrid")
                }
            )
        steps["reports"] = sorted(path.name for path in (run_dir / "reports").glob("*.json"))
    return {
        "profile_id": profile["profile_id"],
        "evidence_kind": profile["evidence_kind"],
        "protocol_id": profile["protocol_config"]["protocol_id"],
        "prerequisites": prerequisites,
        "steps": steps,
    }
