"""Operator entry point: python -m sec_rag.bulk.runner_cli run|resume|status|report."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import httpx

from sec_rag.bulk.process_memory import process_memory
from sec_rag.bulk.runner import (
    BulkRunner,
    RetryableError,
    UnavailablePrimary,
    atomic_write,
    canonical,
    load_config,
    validate_manifest,
)


class SecSource:
    """Resolve and fetch only through the shared, cross-process SEC client.

    Request-level counts are observed through public httpx event hooks, so the
    shared limiter/retry client stays the only code that talks to SEC.
    ``drain_telemetry`` returns and resets the counts accumulated since its
    previous call.
    """

    def __init__(self, client, filing_index_url_template, *, clock=time.perf_counter):
        self.client = client
        self.filing_index_url_template = filing_index_url_template
        self._clock = clock
        self._reset()
        hooks = getattr(getattr(client, "client", None), "event_hooks", None)
        if hooks is not None:
            hooks["request"].append(self._on_request)
            hooks["response"].append(self._on_response)

    def _reset(self):
        self._totals = {
            "calls": 0, "requests": 0, "retries": 0, "redirects": 0, "transport_errors": 0,
            "status_counts": {}, "first_request_wait_seconds": 0.0,
            "inter_request_gap_seconds": 0.0, "retry_after_headers": [],
        }
        self._call = None

    def _on_request(self, request):
        call, now = self._call, self._clock()
        if call is None:
            return
        if call["awaiting_response"]:
            self._totals["transport_errors"] += 1
        wait = now - call["mark"]
        key = "inter_request_gap_seconds" if call["requests"] else "first_request_wait_seconds"
        self._totals[key] += wait
        call["requests"] += 1
        call["awaiting_response"] = True

    def _on_response(self, response):
        call = self._call
        if call is None:
            return
        call["mark"] = self._clock()
        call["awaiting_response"] = False
        counts = self._totals["status_counts"]
        status = str(response.status_code)
        counts[status] = counts.get(status, 0) + 1
        if 300 <= response.status_code < 400:
            call["redirects"] += 1
        retry_after = response.headers.get("retry-after")
        if retry_after is not None:
            self._totals["retry_after_headers"].append(retry_after)

    def drain_telemetry(self):
        totals = self._totals
        self._reset()
        totals["status_counts"] = dict(sorted(totals["status_counts"].items()))
        return totals

    def get(self, url):
        call = {"mark": self._clock(), "requests": 0, "redirects": 0, "awaiting_response": False}
        self._call = call
        self._totals["calls"] += 1
        try:
            return self._get(url)
        finally:
            self._totals["requests"] += call["requests"]
            self._totals["redirects"] += call["redirects"]
            self._totals["retries"] += max(0, call["requests"] - call["redirects"] - 1)
            self._totals["transport_errors"] += call["awaiting_response"]
            self._call = None

    def _get(self, url):
        try:
            return self.client.get(url)
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status == 404:
                raise UnavailablePrimary(str(error)) from error
            if status == 429 or status >= 500:
                raise RetryableError(str(error)) from error
            raise
        except httpx.TransportError as error:
            raise RetryableError(str(error)) from error

    def resolve_primary(self, manifest):
        from sec_rag.bulk.population import build_filing_index_url, resolve_primary_document

        url = build_filing_index_url(manifest, self.filing_index_url_template)
        index = self.get(url)
        result = resolve_primary_document(index.content, manifest)
        if result["primary_document_status"] == "ambiguous":
            raise ValueError("ambiguous primary document; operator inspection required")
        return result["primary_document_url"]


class QdrantStore:
    """Version-isolated collection with exact accession verification."""

    def __init__(self, config, *, client=None):
        from qdrant_client import QdrantClient, models

        self.config = config
        self.client = client if client is not None else QdrantClient(
            url=config["qdrant_url"], timeout=config["qdrant_timeout_seconds"]
        )
        collection = config["collection"]
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection,
                vectors_config={"dense": models.VectorParams(
                    size=config["dimensions"], distance=models.Distance.COSINE
                )},
                sparse_vectors_config={"sparse": models.SparseVectorParams()},
            )
        info = self.client.get_collection(collection)
        dense = info.config.params.vectors
        if not isinstance(dense, dict) or set(dense) != {"dense"} or (
            dense["dense"].size != config["dimensions"]
            or dense["dense"].distance != models.Distance.COSINE
            or set(info.config.params.sparse_vectors or {}) != {"sparse"}
        ):
            raise ValueError("incompatible live Qdrant vector schema")

    def _filter(self, accession):
        from qdrant_client import models

        return models.Filter(must=[models.FieldCondition(
            key="accession", match=models.MatchValue(value=accession)
        )])

    def upsert(self, points):
        from qdrant_client import models
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

        from sec_rag.index.vector_store import _bm25_sparse

        try:
            self.client.upsert(self.config["collection"], points=[
                models.PointStruct(id=point["id"], payload=point["payload"], vector={
                    "dense": point["vector"], "sparse": _bm25_sparse(point["payload"]["text"])
                }) for point in points
            ], wait=True)
        except (httpx.TransportError, ResponseHandlingException) as error:
            raise RetryableError(str(error)) from error
        except UnexpectedResponse as error:
            if error.status_code == 429 or error.status_code >= 500:
                raise RetryableError(str(error)) from error
            raise

    def delete_accession(self, accession):
        """Erase partial writes for an accession before reporting it failed."""
        from qdrant_client import models
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

        try:
            self.client.delete(
                self.config["collection"],
                points_selector=models.FilterSelector(filter=self._filter(accession)),
                wait=True,
            )
            return self.client.count(
                self.config["collection"], count_filter=self._filter(accession), exact=True
            ).count == 0
        except (httpx.TransportError, ResponseHandlingException) as error:
            raise RetryableError(str(error)) from error
        except UnexpectedResponse as error:
            if error.status_code == 429 or error.status_code >= 500:
                raise RetryableError(str(error)) from error
            raise

    def verify(self, accession, points):
        from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

        from sec_rag.index.vector_store import _bm25_sparse

        try:
            count = self.client.count(self.config["collection"],
                                      count_filter=self._filter(accession), exact=True).count
            if count != len(points):
                return False
            size = self.config["upsert_batch_size"]
            found = {}
            for offset in range(0, len(points), size):
                records = self.client.retrieve(
                    self.config["collection"], ids=[point["id"] for point in points[offset:offset + size]],
                    with_payload=True, with_vectors=True,
                )
                found.update({str(record.id): record for record in records})
            for point in points:
                actual = found.get(point["id"])
                if actual is None or actual.payload != point["payload"]:
                    return False
                dense = actual.vector.get("dense")
                if dense is None or len(dense) != len(point["vector"]):
                    return False
                if not all(math.isclose(left, right,
                                        rel_tol=self.config["vector_relative_tolerance"],
                                        abs_tol=self.config["vector_absolute_tolerance"])
                           for left, right in zip(dense, point["vector"], strict=True)):
                    return False
                sparse = actual.vector.get("sparse")
                expected = _bm25_sparse(point["payload"]["text"])
                if sparse is None or sparse.indices != expected.indices or len(sparse.values) != len(expected.values):
                    return False
                if not all(math.isclose(left, right,
                                        rel_tol=self.config["vector_relative_tolerance"],
                                        abs_tol=self.config["vector_absolute_tolerance"])
                           for left, right in zip(sparse.values, expected.values, strict=True)):
                    return False
            return len(found) == len(points)
        except (httpx.TransportError, ResponseHandlingException) as error:
            raise RetryableError(str(error)) from error
        except UnexpectedResponse as error:
            if error.status_code == 429 or error.status_code >= 500:
                raise RetryableError(str(error)) from error
            raise


class InstrumentedParse:
    """Parse then chunk, accumulating stage timings for ``drain_telemetry``.

    ``parse_fn(raw, metadata)`` and ``chunk_fn(document, counters)`` are the parser and
    chunker entry points of ``sec_rag.bulk.parsing``; ``counters`` are the exact tokenizer
    counters.
    """

    def __init__(self, parse_fn, chunk_fn, counters, *, clock=time.perf_counter):
        self.parse_fn = parse_fn
        self.chunk_fn = chunk_fn
        self.counters = counters
        self.clock = clock
        self._reset()

    def _reset(self):
        self._telemetry = {"parse_primary_seconds": 0.0, "chunk_seconds": 0.0,
                           "token_counter_calls": 0, "token_counter_seconds": 0.0}

    def _counting(self, counter):
        def count(text):
            start = self.clock()
            try:
                return counter(text)
            finally:
                self._telemetry["token_counter_calls"] += 1
                self._telemetry["token_counter_seconds"] += self.clock() - start

        return count

    def __call__(self, raw, manifest):
        metadata = {**manifest, "form_type": manifest["form"]}
        start = self.clock()
        try:
            document = self.parse_fn(raw, metadata)
        finally:
            self._telemetry["parse_primary_seconds"] += self.clock() - start
        start = self.clock()
        try:
            chunks = self.chunk_fn(
                document, {name: self._counting(counter) for name, counter in self.counters.items()}
            )
        finally:
            self._telemetry["chunk_seconds"] += self.clock() - start
        return asdict(document), [asdict(chunk) for chunk in chunks]

    def drain_telemetry(self):
        telemetry = self._telemetry
        self._reset()
        return telemetry


def assemble(config, base):
    from sec_rag.bulk.parsing import ChunkingConfig, ParsingConfig, chunk_primary, parse_primary
    from sec_rag.index.local_embedder import LocalEmbedder, LocalEmbeddingConfig

    parsing = ParsingConfig.from_path(base / config["parsing_config"])
    chunking = ChunkingConfig.from_path(base / config["chunking_config"])
    model_config = LocalEmbeddingConfig.from_path(base / config["embedding_config"])
    if config.get("embed_batch_size") == "embedding_config":
        config = {**config, "embed_batch_size": model_config.batch_size}
    config = {**config,
              "dimensions": model_config.dimensions,
              "collection": model_config.collection_name(parsing.parser_version, chunking.chunker_version),
              "index_fingerprint": model_config.index_fingerprint(parsing.parser_version, chunking.chunker_version)}
    embedder = LocalEmbedder(model_config)
    models = {}
    for name, path in config["chunk_embedding_configs"].items():
        other = LocalEmbeddingConfig.from_path(base / path)
        models[name] = embedder if other == model_config else LocalEmbedder(other)
    if set(models) != set(chunking.token_limits):
        raise ValueError("all configured chunk token limits require exact local tokenizer counters")

    counters = {name: (lambda text, model=model: model.token_lengths([text], role="document")[0])
                for name, model in models.items()}
    parse = InstrumentedParse(
        lambda raw, metadata: parse_primary(raw, metadata, config=parsing),
        lambda document, token_counters: chunk_primary(
            document, config=chunking, token_counters=token_counters
        ),
        counters,
    )

    return config, embedder, parse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "resume", "status", "report"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--table-output", type=Path,
                        help="report only: also write the raw per-accession/per-stage attempt table")
    parser.add_argument("--fault-profile", type=Path,
                        help="run/resume only: named stop-point profile for restart evidence")
    parser.add_argument("--fault", help="run/resume only: fault name from --fault-profile")
    args = parser.parse_args(argv)
    if bool(args.fault) != bool(args.fault_profile):
        parser.error("--fault and --fault-profile must be supplied together")
    if args.fault and args.command not in ("run", "resume"):
        parser.error("fault injection applies only to run/resume")
    if args.table_output and args.command != "report":
        parser.error("--table-output applies only to report")
    raw_config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.command in ("status", "report"):
        resolved = load_config(Path(raw_config["root"]) / raw_config["resolved_config_filename"])
        runner = BulkRunner(resolved, sec=None, parser=None, embedder=None, store=None)
        if args.command == "report":
            if args.output is None:
                parser.error("report requires --output inside the run root")
            result = runner.report(args.output, table_destination=args.table_output)
        else:
            result = runner.status()
    else:
        if args.manifest is None:
            parser.error("run/resume requires --manifest")
        from sec_rag.bulk.sec_http import SecHttpClient, load_access_config

        # Refuse an unusable manifest before the model loads or the store creates a collection.
        manifest = validate_manifest(
            [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
             if line.strip()],
            raw_config,
        )
        assembly_start = time.perf_counter()
        config, embedder, parse = assemble(raw_config, args.config.resolve().parent)
        assembly_seconds = time.perf_counter() - assembly_start
        from sec_rag.bulk.runner import validate_config

        validate_config(config)
        resolved_path = Path(config["root"]) / config["resolved_config_filename"]
        if resolved_path.exists() and json.loads(resolved_path.read_text()) != config:
            raise ValueError("resolved run configuration differs; use the original profile")
        if args.command == "resume" and not resolved_path.exists():
            raise ValueError("resume requires an existing resolved run profile")
        with SecHttpClient(load_access_config(args.config.parent / config["sec_access_config"])) as client:
            store_start = time.perf_counter()
            store = QdrantStore(config)
            session_info = {"assemble_seconds": assembly_seconds,
                            "store_init_seconds": time.perf_counter() - store_start}
            boundary = None
            if args.fault:
                from sec_rag.bulk.runner_faults import build_fault_boundary, load_fault_profile

                boundary = build_fault_boundary(
                    load_fault_profile(args.fault_profile), args.fault,
                    sorted(row["accession"] for row in manifest), Path(config["root"]),
                )
            runner = BulkRunner(config, sec=SecSource(client, config["filing_index_url_template"]),
                                parser=parse, embedder=embedder, store=store, boundary=boundary,
                                memory_probe=process_memory, session_info=session_info)
            atomic_write(resolved_path, canonical(config))
            result = runner.run(manifest)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
