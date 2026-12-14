"""Production composition for the transport-neutral application."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sec_rag.errors import ConfigurationError
from sec_rag.pipeline.application import Application
from sec_rag.pipeline.company_directory import CompanyDirectory, CompanyDirectoryConfig
from sec_rag.secrets import resolve_process_secrets
from sec_rag.service_configuration import SCHEMA_VERSION

_SECRETS_CONFIG_NAME = "secrets.json"
# Keys the runtime itself reads in the sections it consumes directly. The ``http``,
# ``catalog``, ``company_directory`` and ``facts`` sections are declared by their loaders
# (HttpConfig, CatalogConfig, CompanyDirectoryConfig, FactsConfig).
_TOP_LEVEL_VALUE_KEYS = frozenset({"schema_version", "hosted_reranker_endpoint", "hosted_reranker_model"})
# The ``retrieval`` section is read whole by ``RetrievalConfig``, which names the key it refuses.
PIPELINE_KEYS = frozenset({"sec_total_rate", "sec_foreground_share"})
OPERATIONS_KEYS = frozenset({"foreground_timeout_seconds", "response_reserve_seconds", "poll_interval_seconds"})
# The only secret SEC access reads (the database); the SEC contact is not a secret.
SEC_ACCESS_SECRETS = ("DATABASE_URL",)


def _positive_finite_seconds(value) -> bool:
    """A real number of seconds above zero: not a bool, NaN or infinity."""
    return type(value) in {int, float} and math.isfinite(value) and value > 0


def configuration_keys() -> dict[str, frozenset[str]]:
    """The keys the loaders read, per scope: ``""`` is the document, the rest are sections."""
    from dataclasses import fields

    from sec_rag.catalog import CatalogConfig
    from sec_rag.facts.query import FactsConfig
    from sec_rag.pipeline.http_transport import HttpConfig
    from sec_rag.pipeline.retrieval_config import RETRIEVAL_KEYS

    sections = {
        "retrieval": RETRIEVAL_KEYS,
        "pipeline": PIPELINE_KEYS,
        "operations": OPERATIONS_KEYS,
        "http": frozenset(field.name for field in fields(HttpConfig)),
        "catalog": frozenset(field.name for field in fields(CatalogConfig)),
        "company_directory": frozenset(field.name for field in fields(CompanyDirectoryConfig)),
        "facts": frozenset(field.name for field in fields(FactsConfig)),
    }
    return {"": _TOP_LEVEL_VALUE_KEYS | frozenset(sections), **sections}


def build_company_directory(settings: CompanyDirectoryConfig, http, ticker_url: str) -> CompanyDirectory:
    """The directory whose download is one foreground GET of the ticker file through ``http``."""
    from sec_rag.pipeline.request_budget import RequestPriority

    async def download() -> dict:
        return await http.get_json(ticker_url, priority=RequestPriority.FOREGROUND)

    return CompanyDirectory(settings, download)


def _reject_unknown_keys(config: dict) -> None:
    for scope, declared in configuration_keys().items():
        if scope == "retrieval":
            continue  # RetrievalConfig refuses an unknown key and names it
        if set(config if not scope else config[scope]) - declared:
            raise ValueError("Unknown configuration key")


def _load_configuration(config_path: str | None, secret_store, secret_names=None) -> tuple[Path, dict]:
    """Resolve the process secrets, then read the operator configuration and reject unread keys."""
    if not config_path:
        raise ValueError("SEC_RAG_CONFIG is required")
    path = Path(config_path).resolve()
    resolve_process_secrets(path.parent / _SECRETS_CONFIG_NAME, store=secret_store,
                            names=secret_names)
    config = json.loads(path.read_text(encoding="utf-8"))
    if type(config.get("schema_version")) is not int or config["schema_version"] != SCHEMA_VERSION:
        raise ValueError
    _reject_unknown_keys(config)
    return path, config


def _build_sec_http(path: Path, config: dict, database_url: str, user_agent: str):
    """The database engine, the shared SEC request budget kept in it, and the SEC client."""
    pipeline_config = config["pipeline"]
    if any(type(pipeline_config[key]) is not int
           for key in ("sec_total_rate", "sec_foreground_share")):
        raise ValueError
    from sec_rag.catalog import CatalogConfig
    from sec_rag.pipeline.database import create_pipeline_engine
    from sec_rag.pipeline.sec_http import (
        SEC_RETRY_ATTEMPTS,
        SEC_RETRY_BACKOFF_SECONDS,
        SecHttpClient,
        build_request_budget,
    )

    catalog_settings = CatalogConfig.load(path)
    engine = create_pipeline_engine(database_url)
    budget = build_request_budget(engine, pipeline_config)
    http = SecHttpClient(
        budget, timeout_seconds=catalog_settings.http_timeout_seconds,
        retry_attempts=SEC_RETRY_ATTEMPTS,
        retry_backoff_seconds=SEC_RETRY_BACKOFF_SECONDS,
        user_agent=user_agent,
    )
    return engine, budget, http, catalog_settings


@dataclass(frozen=True)
class SecAccess:
    """The SEC client and the database URL; ``resources`` are closed when the process ends."""

    http: Any
    database_url: str
    resources: tuple[Any, ...]


def create_sec_access(config_path: str | None, *, secret_store=None) -> SecAccess:
    """Compose SEC access for a process that loads SEC data into the database.

    It reads the ``pipeline`` and ``catalog`` sections, ``DATABASE_URL`` (the only secret
    it resolves) and ``SEC_USER_AGENT``: no provider key, Qdrant or model is needed.
    """
    try:
        path, config = _load_configuration(config_path, secret_store, SEC_ACCESS_SECRETS)
        from sec_rag.config import SecAccessSettings

        settings = SecAccessSettings()
        engine, budget, http, _ = _build_sec_http(
            path, config, settings.DATABASE_URL, settings.SEC_USER_AGENT)
        return SecAccess(http=http, database_url=settings.DATABASE_URL,
                         resources=(engine, http, budget))
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError("SEC access configuration is unavailable or invalid") from exc


def create_application(config_path: str | None, *, secret_store=None):
    """Compose pipeline capabilities from operator configuration and secret env.

    Secrets come first: with the ``bitwarden`` source in the ``secrets.json`` next to the
    operator configuration they are fetched into the process environment before any
    setting is read, so a missing name is a ``ConfigurationError`` and ``app/.env`` cannot
    stand in for it.
    """
    try:
        path, config = _load_configuration(config_path, secret_store)
        operations_config = config["operations"]
        foreground_timeout_seconds = operations_config["foreground_timeout_seconds"]
        response_reserve_seconds = operations_config["response_reserve_seconds"]
        if (not all(_positive_finite_seconds(value) for value in (
                foreground_timeout_seconds, response_reserve_seconds,
                operations_config["poll_interval_seconds"]))
                or response_reserve_seconds >= foreground_timeout_seconds):
            raise ValueError
        reranker_endpoint = config["hosted_reranker_endpoint"]
        reranker_model = config["hosted_reranker_model"]
        if not isinstance(reranker_endpoint, str) or not reranker_endpoint.strip():
            raise ValueError
        if not isinstance(reranker_model, str) or not reranker_model.strip():
            raise ValueError
        from sec_rag.pipeline.retrieval_config import RetrievalConfig

        retrieval = RetrievalConfig.from_mapping(config.get("retrieval"))
        # Voyage serves the reranker and, when configured, the embeddings.
        if (retrieval.rerank or retrieval.embedding.provider == "voyage") and not os.environ.get(
                "VOYAGE_API_KEY"):
            raise ValueError
        from sec_rag.config import get_settings

        settings = get_settings()
        from sec_rag.pipeline.job_store import PostgresJobStore
        from sec_rag.pipeline.sec_http import PipelineDocumentFetcher, PrimaryDocumentFetcher
        from sec_rag.pipeline.state_stores import PostgresStateStores

        engine, budget, http, catalog_settings = _build_sec_http(
            path, config, settings.DATABASE_URL, settings.SEC_USER_AGENT)
        stores = PostgresStateStores(engine)
        jobs = PostgresJobStore(engine)
        from sec_rag.facts.loading import MissingFactsLoader
        from sec_rag.facts.query import FactsConfig, FactsService
        from sec_rag.pipeline.facts_refresh import load_published_company_facts

        facts_settings = FactsConfig.from_mapping(config["facts"])
        company_settings = CompanyDirectoryConfig.from_mapping(config["company_directory"])
        request_deadline_seconds = config["http"]["request_deadline_seconds"]
        # A download that may outlast the request deadline would never answer in time.
        if (not _positive_finite_seconds(request_deadline_seconds)
                or company_settings.download_wait_seconds >= request_deadline_seconds):
            raise ValueError
        from sec_rag.pipeline.catalog_refresh import CatalogRefresher
        from sec_rag.pipeline.catalog_search import CatalogSearch

        catalog = CatalogRefresher(catalog_settings, http, stores)
        from sec_rag.bulk.parsing import ChunkingConfig, ParsingConfig
        from sec_rag.pipeline.chunk_index import CHUNK_COLLECTION_NAME
        from sec_rag.pipeline.chunker import build_chunker
        from sec_rag.pipeline.deferred_chunk_index import DeferredChunkIndex
        from sec_rag.pipeline.embedder import build_embedder
        from sec_rag.pipeline.parser import HtmlFilingParser
        from sec_rag.pipeline.reranker import VoyageReranker
        from sec_rag.pipeline.worker import Pipeline
        from sec_rag.pipeline.worker import PipelineConfig as WorkerConfig

        root = path.resolve().parent.parent
        parser = HtmlFilingParser(ParsingConfig.from_path(root / "config" / "bulk" / "parsing.json"))
        chunking = ChunkingConfig.from_path(root / "config" / "bulk" / "chunking.json")
        chunker = build_chunker(chunking.max_characters, retrieval.chunking)
        embedder = build_embedder(retrieval.embedding, settings)
        reranker = (
            VoyageReranker(
                endpoint=reranker_endpoint,
                model=reranker_model,
                api_key=os.environ["VOYAGE_API_KEY"],
            )
            if retrieval.rerank else None
        )
        if not settings.QDRANT_URL:
            raise ValueError

        def build_index():
            from sec_rag.pipeline.qdrant_chunk_index import QdrantChunkIndex

            return QdrantChunkIndex(settings.QDRANT_URL, CHUNK_COLLECTION_NAME)

        index = DeferredChunkIndex(build_index)
        pipeline = Pipeline(
            store=jobs,
            fetcher=PipelineDocumentFetcher(PrimaryDocumentFetcher(
                http, catalog_settings.primary_document_url
            )),
            parser=parser,
            chunker=chunker,
            embedder=embedder, index=index, budget=budget,
            config=WorkerConfig(vector_size=embedder.dimensions),
        )
        from functools import partial

        from sec_rag.pipeline.retrieval import search_evidence

        application = Application(
            catalog=stores, catalog_search=CatalogSearch(stores, catalog_settings, jobs),
            catalog_refresher=catalog, pipeline=pipeline,
            worker=None,
            jobs=jobs, embedder=embedder, index=index,
            retrieval=partial(
                search_evidence, candidate_pool=retrieval.candidate_pool,
                passage_limit=retrieval.passage_limit, lexical=retrieval.lexical),
            reranker=reranker, facts=FactsService(facts_settings),
            facts_loader=MissingFactsLoader(
                database_url=facts_settings.database_url,
                load=partial(load_published_company_facts, http)),
            foreground_timeout_seconds=foreground_timeout_seconds,
            poll_interval_seconds=operations_config["poll_interval_seconds"],
            response_reserve_seconds=response_reserve_seconds,
            operation_store=stores, selection_store=stores,
            company_directory=build_company_directory(
                company_settings, http, catalog_settings.ticker_url),
        )
        application._runtime_resources = (engine, http, index, reranker, embedder, budget)
        return application
    except ConfigurationError:
        raise
    except Exception as exc:
        raise ConfigurationError("Pipeline application configuration is unavailable or invalid") from exc
