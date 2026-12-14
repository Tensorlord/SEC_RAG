"""Builders for the tests of the run profiles: loaded cases and retrieval runs made by hand, so
that a test states the score of every case and variant itself."""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable, Sequence

from sec_rag.case_approval import Approval, content_sha256
from sec_rag.pipeline.retrieval import EvidenceStages
from sec_rag.pipeline_eval.cases import (
    CompaniesCase,
    FactsCase,
    FilingsCase,
    LoadedCase,
    RetrievalCase,
)
from sec_rag.pipeline_eval.retrieval_metrics import CaseMetrics
from sec_rag.pipeline_eval.retrieval_run import (
    CaseResult,
    FilingBuild,
    IndexBuild,
    Passage,
    RetrievalRun,
    VariantResult,
    collection_name,
)
from sec_rag.pipeline_eval.variants import Variant

PARSER_VERSION = "parser-1"
_MODELS = {"retrieval": RetrievalCase, "facts": FactsCase, "filings": FilingsCase,
           "companies": CompaniesCase}


def accession(number: int) -> str:
    return f"{number:010d}-24-{number:06d}"


def loaded(kind: str, content: dict, *, approved: bool = True) -> LoadedCase:
    case = _MODELS[kind].model_validate_json(json.dumps(content), strict=True)
    digest = content_sha256(content)
    approval = Approval(date=datetime.date(2026, 12, 10),
                        content_sha256=digest if approved else "0" * 64)
    return LoadedCase(kind, case, content, digest, approval)


def retrieval(case_id: str, filing: int, *, split: str = "tuning", language: str = "en",
              gating: bool = True, approved: bool = True) -> LoadedCase:
    number = accession(filing)
    return loaded("retrieval", {
        "id": case_id, "question": f"Question {case_id}?", "language": language, "split": split,
        "filings": [number], "gating": gating,
        "evidence": [{"alternatives": [{"accession": number, "start": 0, "end": 10,
                                        "quote": "0123456789"}]}],
    }, approved=approved)


def facts(case_id: str, *, gating: bool = True, approved: bool = True) -> LoadedCase:
    return loaded("facts", {
        "id": case_id, "gating": gating,
        "request": {"company": "0000000001", "concept": "Revenues", "period": "FY2024"},
        "expected_status": "no_match"}, approved=approved)


def companies(case_id: str, *, gating: bool = True, approved: bool = True) -> LoadedCase:
    return loaded("companies", {"id": case_id, "gating": gating, "query": "acme",
                                "expected_cik": "0000000001"}, approved=approved)


Score = Callable[[str, str], float]


def case_result(variant: Variant, case: LoadedCase, recall: float, *,
                seconds: float = 0.1, fallback: bool = False) -> CaseResult:
    reranked = variant.query.reranker is not None
    return CaseResult(
        case_id=case.id,
        approved=case.approved,
        passages=(Passage(case.case.filings[0], 0, 10, "Item 1"),),
        metrics=CaseMetrics(recall, recall, recall, 1000),
        stages=EvidenceStages(embed_seconds=seconds, search_seconds=seconds,
                              rerank_seconds=seconds if reranked else None,
                              candidate_count=10, passage_count=10, embedding_tokens=5,
                              rerank_tokens=100 if reranked else None),
        attempts=1,
        reranker_fallback=fallback,
    )


def variant_result(variant: Variant, cases: Sequence[LoadedCase], score: Score, *,
                   status: str = "ok", fallbacks: int = 0) -> VariantResult:
    results = () if status != "ok" else tuple(
        case_result(variant, case, score(variant.name, case.id)) for case in cases)
    reranked = variant.query.reranker is not None
    return VariantResult(
        name=variant.name, index_variant=variant.index.name, query_variant=variant.query.name,
        status=status, reason=None if status == "ok" else "provider failed after 3 attempts",
        cases=results, metrics=None, approved_cases=sum(case.approved for case in cases),
        embedding_tokens=5 * len(results) if results else None,
        rerank_tokens=(100 * len(results) if reranked else 0) if results else None,
        reranker_fallbacks=fallbacks)


def index_build(variant: Variant, cases: Sequence[LoadedCase], *,
                tokens_per_filing: int = 1000) -> IndexBuild:
    digest = variant.index.digest(PARSER_VERSION)
    filings = sorted({number for case in cases for number in case.case.filings})
    built = tuple(FilingBuild(
        accession=number, parsed_sha256="a" * 64, chunks=50, characters=60000,
        embedding_tokens=tokens_per_filing, chunk_seconds=0.1, embed_seconds=1.0,
        write_seconds=0.2, verify_seconds=0.0, reused=False) for number in filings)
    return IndexBuild(
        name=variant.index.name, digest=digest, collection=collection_name(digest), status="ok",
        reason=None, filings=built, chunks=50 * len(built),
        embedding_tokens=tokens_per_filing * len(built), chunk_seconds=0.1, embed_seconds=1.0,
        write_seconds=0.2, verify_seconds=0.0)


def retrieval_run(variants: Sequence[Variant], cases: Sequence[LoadedCase], score: Score, *,
                  not_run: Sequence[str] = ()) -> RetrievalRun:
    builds: dict[str, IndexBuild] = {}
    for variant in variants:
        build = index_build(variant, cases)
        builds.setdefault(build.digest, build)
    return RetrievalRun(
        parser_version=PARSER_VERSION,
        parse_seconds={number: 0.1 for case in cases for number in case.case.filings},
        builds=tuple(builds.values()),
        variants=tuple(variant_result(variant, cases, score,
                                      status="not_run" if variant.name in not_run else "ok")
                       for variant in variants),
    )
