"""Independent JSON scenarios for the paired chunk-recall protocol."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from sec_rag import statistics
from sec_rag.bulk import evaluation

FIXTURES = Path(__file__).parent / "fixtures" / "bulk_quality"
PROTOCOL = Path(__file__).parents[1] / "config" / "bulk" / "quality_protocol.v1.json"


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_recall_counts_all_judged_relevant_chunks():
    for case in load("metric_cases.v1.json")["recall"]:
        assert evaluation.recall_at_5(case["relevant"], case["ranking"]) == case["expected"]


def test_invalid_recall_rejected():
    for case in load("metric_cases.v1.json")["invalid_recall"]:
        with pytest.raises(ValueError, match=case["error"]):
            evaluation.recall_at_5(case["relevant"], case["ranking"])


def test_bundle_bootstrap_preserves_queries_within_sampled_clusters():
    case = load("metric_cases.v1.json")["clustered"]
    result = statistics.cluster_bootstrap(
        case["differences"],
        case["clusters"],
        replicates=case["replicates"],
        seed=case["seed"],
        confidence=case["confidence"],
    )
    assert result["mean_difference"] == pytest.approx(case["expected_mean"])
    assert result["lower"] == case["expected_lower"]
    assert result["upper"] == case["expected_upper"]
    assert result == statistics.cluster_bootstrap(
        case["differences"],
        case["clusters"],
        replicates=case["replicates"],
        seed=case["seed"],
        confidence=case["confidence"],
    )


def test_margin_and_stopping_are_exact():
    protocol = evaluation.load_protocol(PROTOCOL)
    cases = load("metric_cases.v1.json")
    for case in cases["gates"]:
        assert (
            evaluation.classify(case["lower"], case["upper"], protocol["margin"])
            == case["expected"]
        )
    for case in cases["stopping"]:
        assert (
            evaluation.next_stage(case["clusters"], case["decision"], protocol) == case["expected"]
        )


def paired_case():
    case = load("paired_dataset.v1.json")
    protocol = evaluation.load_protocol(PROTOCOL)
    receipt = evaluation.freeze(
        protocol,
        case["corpus"],
        case["gold"],
        case["models"],
        case["history"],
        hybrid_config=case["hybrid_config"],
    )
    envelopes = {}
    for model, ranks in case["rankings"].items():
        envelopes[model] = {
            "mode": "dense",
            "freeze_sha256": receipt["freeze_sha256"],
            "corpus_sha256": receipt["corpus_sha256"],
            "model_fingerprint_sha256": evaluation.digest(case["models"][model]),
            "retrieval_config_sha256": evaluation.digest(receipt["retrieval"]["dense"]),
            # Producers attach what they encoded; scoring rejects envelopes without it.
            "identity": evaluation.corpus_identity(case["corpus"], case["gold"]),
            "corpus_chunks_encoded": len(case["corpus"]["chunks"]),
            "rankings": ranks,
        }
    return case, protocol, receipt, envelopes


def mutate(value, scenario):
    result = deepcopy(value)
    current = result
    for component in scenario["path"][:-1]:
        current = current[component]
    current[scenario["path"][-1]] = scenario["value"]
    return result


def test_paired_full_result_and_diagnostics():
    case, protocol, receipt, envelopes = paired_case()
    result = evaluation.evaluate_pair(
        receipt,
        protocol,
        case["corpus"],
        case["gold"],
        envelopes["local"],
        envelopes["baseline"],
        local_model="local",
        mode="dense",
    )
    expected = case["expected"]
    assert result["local_mean_recall_at_5"] == expected["local_mean"]
    assert result["baseline_mean_recall_at_5"] == expected["baseline_mean"]
    assert result["mean_difference"] == expected["difference"]
    assert result["lower"] == expected["lower"]
    assert result["upper"] == expected["upper"]
    assert result["decision"] == expected["decision"]
    assert result["gate_eligible"] is False  # Synthetic fixture must never imply live quality.
    assert all(
        row["baseline_diagnostics"]["source_correctness_at_5"] == score
        for row, score in zip(
            result["per_query"], case["diagnostic_expected"]["baseline_source"], strict=True
        )
    )
    assert [
        row["local_diagnostics"]["amendment_precedence_at_5"] for row in result["per_query"]
    ] == case["diagnostic_expected"]["local_precedence"]


def test_human_gate_and_provenance_reject_bad_annotations():
    case = load("paired_dataset.v1.json")
    protocol = evaluation.load_protocol(PROTOCOL)
    for scenario in load("validation_cases.v1.json")["dataset_mutations"]:
        changed = mutate(case, scenario)
        with pytest.raises(ValueError, match=scenario["error"]):
            evaluation.freeze(
                protocol, changed["corpus"], changed["gold"], changed["models"], changed["history"]
            )


def test_core_freeze_refuses_incomplete_review_undisclosed_coverage_and_foreign_fingerprints():
    case = load("paired_dataset.v1.json")
    protocol = evaluation.load_protocol(PROTOCOL)
    for scenario in load("core_freeze_cases.v1.json")["cases"]:
        changed = mutate(case, scenario)
        with pytest.raises(ValueError, match=scenario["error"]):
            evaluation.freeze(
                protocol, changed["corpus"], changed["gold"], changed["models"], changed["history"]
            )


def test_foreign_or_invalid_rankings_cannot_be_scored():
    case, protocol, receipt, envelopes = paired_case()
    for scenario in load("validation_cases.v1.json")["ranking_mutations"]:
        changed = mutate(envelopes["local"], scenario)
        with pytest.raises(ValueError, match=scenario["error"]):
            evaluation.evaluate_pair(
                receipt,
                protocol,
                case["corpus"],
                case["gold"],
                changed,
                envelopes["baseline"],
                local_model="local",
                mode="dense",
            )


def test_post_freeze_question_changes_are_rejected():
    case, protocol, receipt, envelopes = paired_case()
    scenario = load("validation_cases.v1.json")
    case["gold"]["queries"][0]["question"] = scenario["changed_question"]
    with pytest.raises(ValueError, match=scenario["changed_question_error"]):
        evaluation.evaluate_pair(
            receipt,
            protocol,
            case["corpus"],
            case["gold"],
            envelopes["local"],
            envelopes["baseline"],
            local_model="local",
            mode="dense",
        )


def test_hybrid_is_separate_and_never_gate_eligible():
    case, protocol, receipt, envelopes = paired_case()
    for envelope in envelopes.values():
        envelope["mode"] = "hybrid"
        envelope["retrieval_config_sha256"] = evaluation.digest(case["hybrid_config"])
    result = evaluation.evaluate_pair(
        receipt,
        protocol,
        case["corpus"],
        case["gold"],
        envelopes["local"],
        envelopes["baseline"],
        local_model="local",
        mode="hybrid",
    )
    assert result["decision"] == load("validation_cases.v1.json")["hybrid_expected_decision"]
    assert result["gate_eligible"] is False
    assert result["stopping"] is None


class FixtureEmbedder:
    def __init__(self, case):
        self.case = case
        self.dimensions = case["model_fingerprint"]["dimensions"]
        self.document_inputs = None

    def index_fingerprint(self, parser_version, chunker_version):
        return self.case["model_fingerprint"]

    def embed_documents(self, texts):
        self.document_inputs = texts
        return [self.case["vectors"][text] for text in texts]

    def embed_queries(self, texts):
        return [self.case["vectors"][text] for text in texts]


def dense_case(case):
    return {
        "corpus_sha256": evaluation.digest(case["corpus"]),
        "gold_sha256": evaluation.digest(case["gold"]),
        "freeze_sha256": evaluation.digest(case),
        "models": {case["model_name"]: case["model_fingerprint"]},
        "retrieval": case["retrieval"],
        "k": case["frozen_k"],
    }


def test_dense_encodes_distractors_and_breaks_cosine_ties_by_id():
    case = load("dense_vectors.v1.json")
    embedder = FixtureEmbedder(case)
    result = evaluation.dense_rankings(
        case["corpus"], case["gold"], embedder, dense_case(case), case["model_name"]
    )
    assert result["rankings"][case["gold"]["queries"][0]["query_id"]] == case["expected_ranking"]
    assert len(embedder.document_inputs) == case["expected_document_count"]
    assert embedder.document_inputs == [chunk["text"] for chunk in case["corpus"]["chunks"]]


def test_dense_rejects_invalid_model_vectors():
    original = load("dense_vectors.v1.json")
    for scenario in original["invalid_vectors"]:
        case = deepcopy(original)
        case["vectors"][scenario["text"]] = scenario["value"]
        with pytest.raises(ValueError, match=scenario["error"]):
            evaluation.dense_rankings(
                case["corpus"],
                case["gold"],
                FixtureEmbedder(case),
                dense_case(case),
                case["model_name"],
            )


def test_unplanned_stopping_is_rejected():
    protocol = evaluation.load_protocol(PROTOCOL)
    case = load("validation_cases.v1.json")
    with pytest.raises(ValueError, match="unplanned"):
        evaluation.next_stage(case["unplanned_clusters"], case["unknown_decision"], protocol)


class FixtureProvider:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.embeddings = self
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        return SimpleNamespace(data=[SimpleNamespace(**item) for item in response["data"]])


def test_bounded_baseline_encodes_same_corpus_and_handles_provider_order():
    case = load("baseline_provider.v1.json")
    provider = FixtureProvider(case["responses"])
    baseline = evaluation.BoundedOpenAIBaseline(case["config"], client=provider)
    assert baseline.embed_documents(case["documents"]) == case["expected_document_vectors"]
    assert baseline.embed_queries(case["queries"]) == case["expected_query_vectors"]
    assert [call["input"] for call in provider.calls] == case["expected_batches"]
    assert all(
        call["model"] == case["config"]["model"]
        and call["dimensions"] == case["config"]["dimensions"]
        for call in provider.calls
    )
    with pytest.raises(ValueError, match="bounded sample"):
        baseline.embed_queries(case["excess_queries"])


def test_baseline_rejects_duplicate_provider_indices():
    case = load("baseline_provider.v1.json")
    provider = FixtureProvider(case["invalid_responses"])
    baseline = evaluation.BoundedOpenAIBaseline(case["config"], client=provider)
    with pytest.raises(ValueError, match="indices"):
        baseline.embed_documents(case["documents"])
