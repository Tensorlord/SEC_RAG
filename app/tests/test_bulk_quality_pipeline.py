"""Hermetic quality-pipeline scenarios: frozen corpus -> review -> freeze -> retrieve -> score.

All inputs and expected outcomes come from named JSON fixtures under
``fixtures/bulk_quality/pipeline_v1``. No network, GPU, model assets, Qdrant
service, SEC request, OpenAI request or ambient settings are used: local models
and the OpenAI provider are fixture fakes, settings are injected fakes, and the
production hybrid code runs against qdrant-client's in-process memory mode.
"""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from sec_rag.bulk import evaluation, quality_corpus, quality_review, quality_run

FIXTURES = Path(__file__).parent / "fixtures" / "bulk_quality" / "pipeline_v1"
CONFIG = Path(__file__).parents[1] / "config" / "bulk"
PROFILE = FIXTURES / "run_profile.json"
CORE_FIXTURES = FIXTURES.parent


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def core(name):
    return json.loads((CORE_FIXTURES / name).read_text(encoding="utf-8"))


def mutate(value, scenario):
    result = deepcopy(value)
    current = result
    for component in scenario["path"][:-1]:
        current = current[component]
    current[scenario["path"][-1]] = scenario["value"]
    return result


def profile_variant(scenario):
    """Load the fixture profile with one fixture-defined mutation, resolved beside the fixtures."""
    return quality_run.load_profile(PROFILE, override=mutate(load("run_profile.json"), scenario))


@pytest.fixture
def isolated_settings(monkeypatch):
    """Fail the test if anything tries to read ambient settings or secrets."""

    def forbidden(*args, **kwargs):
        raise AssertionError("ambient Settings/.env access is forbidden in hermetic tests")

    monkeypatch.setattr("sec_rag.config.Settings", forbidden)
    monkeypatch.setattr("sec_rag.config.get_settings", forbidden)


def decisions(*names):
    return [FIXTURES / name for name in names]


# --------------------------------------------------------------------------- protocol


def test_protocol_v2_differs_from_v1_only_in_label_policy_and_disclosure():
    v1 = json.loads((CONFIG / "quality_protocol.v1.json").read_text(encoding="utf-8"))
    v2 = json.loads((CONFIG / "quality_protocol.v2.json").read_text(encoding="utf-8"))
    allowed = set(load("expectations.json")["protocol_v2_allowed_differences"])
    changed = {key for key in set(v1) | set(v2) if v1.get(key) != v2.get(key)}
    assert changed == allowed
    assert (
        evaluation.load_protocol(CONFIG / "quality_protocol.v2.json")["judgment_coverage"]
        == (load("expectations.json")["gold"]["judgment_coverage"])
    )
    assert quality_run.artifact_sha256_matches(
        CONFIG / "quality_protocol.v1.json", v2["supersedes_protocol"]["sha256"]
    )


def test_actual_model_configs_fingerprint_the_frozen_corpus_versions():
    expected = load("expectations.json")["fingerprints"]
    versions = expected["actual_corpus_versions"]
    actual = quality_run.config_fingerprints(
        {
            "harrier": CONFIG / "embeddings_harrier.json",
            "e5_small": CONFIG / "embeddings_e5_small.json",
        },
        versions["parser_version"],
        versions["chunker_version"],
    )
    assert {name: value["sha256"] for name, value in actual.items()} == {
        "harrier": expected["harrier"],
        "e5_small": expected["e5_small"],
    }
    assert expected["harrier"] != expected["stale_synthetic_version_values"]["harrier"]
    live = quality_run.load_profile(CONFIG / "quality_run_profile.v1.json")
    pinned = {
        candidate["name"]: candidate["expected_fingerprint_sha256"]
        for candidate in live["candidates"]
    }
    assert pinned == {"harrier": expected["harrier"], "e5_small": expected["e5_small"]}


# --------------------------------------------------------------------------- corpus adapter


def test_corpus_adapter_derives_harness_fields_from_frozen_manifest():
    expected = load("expectations.json")["corpus"]
    corpus = quality_corpus.build_corpus(quality_run.load_profile(PROFILE))
    chunks = corpus["chunks"]
    by_accession = {chunk["accession"]: chunk for chunk in chunks}
    assert len(chunks) == expected["chunk_count"]
    assert len(by_accession) == expected["accession_count"]
    for key in ("parser_version", "chunker_version", "evidence_kind"):
        assert corpus[key] == expected[key]
    assert sorted({chunk["cluster_id"] for chunk in chunks}) == sorted(expected["cluster_ids"])
    assert {key: by_accession[key]["size_bucket"] for key in by_accession} == expected[
        "size_bucket_by_accession"
    ]
    for accession, original in expected["amendment_of_by_accession"].items():
        assert by_accession[accession]["amendment_of"] == original
    for accession, year in expected["filed_year_by_accession"].items():
        assert by_accession[accession]["filed_year"] == year
    for accession, issuer in expected["issuer_by_accession"].items():
        assert by_accession[accession]["issuer_id"] == issuer
    assert (
        sorted(chunk["chunk_id"] for chunk in chunks if chunk["is_table"])
        == expected["table_chunk_ids"]
    )
    sections = {chunk["chunk_id"]: chunk["section"] for chunk in chunks}
    assert all(sections[key] == value for key, value in expected["section_by_chunk"].items())
    assert quality_corpus.build_corpus(quality_run.load_profile(PROFILE)) == corpus


def test_corpus_and_review_identities_fail_closed():
    for scenario in load("profile_mutations.json")["corpus_cases"]:
        with pytest.raises(ValueError, match=scenario["error"]):
            quality_corpus.build_corpus(profile_variant(scenario))


# --------------------------------------------------------------------------- human review ingestion


def test_review_template_is_blank_and_cannot_approve(tmp_path):
    profile = quality_run.load_profile(PROFILE)
    template = quality_review.review_template(profile)
    expected = load("expectations.json")["template"]
    assert len(template["decisions"]) == expected["decision_count"]
    assert template["reviewer"] == {"name": None, "kind": None}
    assert template["review_date"] is None and template["evidence_reference"] is None
    assert all(
        item["decision"] is None and item["relevant_chunk_ids"] == []
        for item in template["decisions"]
    )
    assert (
        sorted(
            item["query_id"]
            for item in template["decisions"]
            if item["amendment_review"] is not None
        )
        == expected["amendment_question_ids"]
    )
    path = tmp_path / "blank_template.json"
    path.write_text(json.dumps(template), encoding="utf-8")
    with pytest.raises(ValueError, match="reviewer kind must be human"):
        quality_review.apply_review(profile, [path])


@pytest.mark.parametrize(
    ("files", "scenario"),
    [
        (("decisions_stage_a.json",), "stage_a_only"),
        (("decisions_stage_a.json", "decisions_stage_b.json"), "stage_a_b"),
        (
            ("decisions_stage_a.json", "decisions_stage_b.json", "decisions_stage_c_reject.json"),
            "stage_a_b_c",
        ),
    ],
)
def test_staged_review_status_reports_progress_and_blockers(files, scenario):
    expected = load("expectations.json")["review_status"][scenario]
    gold = quality_review.apply_review(quality_run.load_profile(PROFILE), decisions(*files))
    status = gold["review_status"]
    for key in ("approved", "pending", "rejected", "total", "freeze_ready"):
        assert status[key] == expected[key]
    assert status["summary"].startswith(expected["summary_prefix"])
    assert [reason["code"] for reason in status["blocked_reasons"]] == expected[
        "blocked_reason_codes"
    ]
    assert all(query["review"]["status"] == "human_verified" for query in gold["queries"])
    assert len(gold["queries"]) == expected["approved"]


def test_merged_review_keeps_history_and_builds_harness_gold():
    expected = load("expectations.json")["gold"]
    gold = quality_review.apply_review(
        quality_run.load_profile(PROFILE),
        decisions("decisions_stage_a.json", "decisions_stage_b.json"),
    )
    queries = {query["query_id"]: query for query in gold["queries"]}
    superseded = queries[expected["superseded_query"]]
    assert superseded["relevant_chunk_ids"] == expected["superseded_query_final_ids"]
    history = gold["review_history"][expected["superseded_query"]]
    assert [entry["decision"] for entry in history] == expected[
        "superseded_query_history_decisions"
    ]
    assert [len(entry["relevant_chunk_ids"]) for entry in history] == expected[
        "superseded_query_history_id_counts"
    ]
    amendment = queries[expected["amendment_query"]]
    assert amendment["preferred_accession"] == expected["amendment_preferred_accession"]
    assert amendment["superseded_chunk_ids"] == expected["amendment_superseded_chunk_ids"]
    assert queries[expected["no_supersession_query"]]["preferred_accession"] is None
    assert queries["q-fx-1"]["evidence"][0]["quote"] == expected["proposed_quote_q1"]
    assert gold["judgment_coverage"] == expected["judgment_coverage"]
    assert gold["evidence_kind"] == expected["evidence_kind"]
    corpus = quality_corpus.build_corpus(quality_run.load_profile(PROFILE))
    protocol = evaluation.load_protocol(CONFIG / "quality_protocol.v2.json")
    coverage = evaluation.validate_dataset(corpus, gold, protocol, require_human=True)
    assert coverage["distractor_accessions"] == expected["distractor_accessions"]


def test_invalid_review_decisions_fail_closed(tmp_path):
    cases = load("decision_mutations.json")
    base = load(cases["base_file"])
    profile = quality_run.load_profile(PROFILE)
    for scenario in cases["cases"]:
        path = tmp_path / f"{scenario['name']}.json"
        path.write_text(json.dumps(mutate(base, scenario)), encoding="utf-8")
        with pytest.raises(ValueError, match=scenario["error"]):
            quality_review.apply_review(profile, [path])


def test_review_files_must_be_applied_in_chronological_order():
    with pytest.raises(ValueError, match="chronological"):
        quality_review.apply_review(
            quality_run.load_profile(PROFILE),
            decisions("decisions_stage_b.json", "decisions_stage_a.json"),
        )


# --------------------------------------------------------------------------- gate and stage logic


def test_gate_summary_never_selects_without_eligible_pass():
    for case in load("expectations.json")["gate_cases"]:
        summary = evaluation.gate_summary(
            case["decisions"],
            gate_eligible=case["gate_eligible"],
            confidence=evaluation.load_protocol(CONFIG / "quality_protocol.v2.json")["confidence"],
        )
        assert summary["gate_passed_candidates"] == case["expected_passed"], case["name"]
        assert {key: summary[key] for key in ("pass", "fail", "inconclusive")} == case[
            "expected_summary"
        ]
        assert not {"winner", "selected_model", "best_model"} & set(summary)


def test_stage_plan_follows_frozen_stopping_rule():
    protocol = evaluation.load_protocol(CONFIG / "quality_protocol.v2.json")
    for case in load("expectations.json")["stage_cases"]:
        plan = evaluation.stage_plan(
            case["clusters"],
            case["decisions"],
            protocol,
            previously_stopped=case["previously_stopped"],
        )
        for key, value in case["expected"].items():
            assert plan[key] == value, case["name"]


# --------------------------------------------------------------------------- run pipeline


class FixtureLocalEmbedder:
    """Fake local adapter: real LocalEmbeddingConfig fingerprint, fixture vectors, no torch."""

    def __init__(self, config_path, vectors):
        from sec_rag.index.local_embedder import LocalEmbeddingConfig

        self.config = LocalEmbeddingConfig.from_path(config_path)
        self.dimensions = self.config.dimensions
        self.vectors = vectors
        self.document_calls = []

    def index_fingerprint(self, parser_version, chunker_version):
        return self.config.index_fingerprint(parser_version, chunker_version)

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [self.vectors[text] for text in texts]

    def embed_queries(self, texts):
        return [self.vectors[text] for text in texts]


class FixtureOpenAIClient:
    """Fake OpenAI embeddings client; answers each batch in reversed index order."""

    def __init__(self, vectors):
        self.vectors = vectors
        self.embeddings = self
        self.calls = []

    def create(self, *, input, model, dimensions):
        self.calls.append({"count": len(input), "model": model, "dimensions": dimensions})
        data = [
            SimpleNamespace(
                index=index,
                embedding=self.vectors[text] + [0.0] * (dimensions - len(self.vectors[text])),
            )
            for index, text in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))


def fixture_factory(profile, embedders):
    vectors = load("vectors.json")["vectors"]

    def factory(name):
        if name == "baseline":
            client = FixtureOpenAIClient(vectors["baseline"])
            embedders.setdefault(name, []).append(client)
            return evaluation.BoundedOpenAIBaseline(
                profile["protocol_config"]["baseline"], client=client
            )
        candidate = next(item for item in profile["candidates"] if item["name"] == name)
        embedders.setdefault(name, []).append(
            FixtureLocalEmbedder(candidate["config"], vectors[name])
        )
        return embedders[name][-1]

    return factory


@pytest.fixture
def memory_qdrant(monkeypatch):
    from qdrant_client import QdrantClient

    client = QdrantClient(":memory:")
    monkeypatch.setattr("sec_rag.index.vector_store._make_client", lambda url: client)
    return client


def run_pipeline(
    tmp_path, embedders, *, review=("decisions_stage_a.json", "decisions_stage_b.json")
):
    profile = quality_run.load_profile(PROFILE)
    run_dir = tmp_path / "run-stage-8"
    quality_run.init_run(profile, run_dir)
    factory = fixture_factory(profile, embedders)
    names = [candidate["name"] for candidate in profile["candidates"]] + ["baseline"]
    for name in names:  # Corpus vectors may be produced before the human freeze.
        quality_run.embed(profile, run_dir, name, "documents", embedder_factory=factory)
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(
        json.dumps(quality_review.apply_review(profile, decisions(*review))), encoding="utf-8"
    )
    quality_run.freeze_run(profile, run_dir, gold_path, history_paths=[])
    for name in names:
        quality_run.embed(profile, run_dir, name, "queries", embedder_factory=factory)
        quality_run.rank(profile, run_dir, name)
        quality_run.hybrid(profile, run_dir, name)
    return profile, run_dir, names


def test_end_to_end_reports_each_candidate_against_the_same_baseline(
    tmp_path, isolated_settings, memory_qdrant
):
    expected = load("expectations.json")
    embedders = {}
    profile, run_dir, names = run_pipeline(tmp_path, embedders)
    corpus = json.loads((run_dir / "corpus.json").read_text(encoding="utf-8"))
    texts = [chunk["text"] for chunk in corpus["chunks"]]
    for name in names[:-1]:  # first adapter instance encoded documents, the second the questions
        assert embedders[name][0].document_calls == [texts]  # whole corpus including distractors
        assert embedders[name][1].document_calls == []
    assert sum(call["count"] for call in embedders["baseline"][0].calls) == len(
        texts
    )  # same corpus, bounded
    assert memory_qdrant.count(
        quality_run.collection_name(profile, run_dir, "baseline"), exact=True
    ).count == len(texts)

    report = quality_run.score_run(profile, run_dir)
    scoring = expected["scoring"]
    assert report["gate_eligible"] is False  # synthetic evidence can never become a quality gate
    assert report["judgment_coverage"] == expected["gold"]["judgment_coverage"]
    assert not set(scoring["forbidden_report_keys"]) & set(report)
    for name, values in scoring["candidates"].items():
        dense = report["candidates"][name]["dense"]
        assert dense["local_model"] == name
        assert dense["local_mean_recall_at_5"] == values["local_mean"]
        assert dense["baseline_mean_recall_at_5"] == values["baseline_mean"]
        assert dense["mean_difference"] == pytest.approx(values["difference"])
        assert dense["lower"] == values["lower"] and dense["upper"] == values["upper"]
        assert dense["decision"] == values["decision"]
        assert (
            sorted(row["query_id"] for row in dense["per_query"] if row["local_recall_at_5"] < 1)
            == values["missed_queries"]
        )
        assert all(
            row["baseline_recall_at_5"] == scoring["baseline_recall_per_query"]
            for row in dense["per_query"]
        )
        hybrid = report["candidates"][name]["hybrid"]
        assert hybrid["decision"] == "diagnostic_only" and hybrid["gate_eligible"] is False
        assert (
            report["candidates"][name]["dense"]["rankings_sha256"]["baseline"]
            == (report["candidates"][names[0]]["dense"]["rankings_sha256"]["baseline"])
        )
    assert {
        key: report["gate_summary"][key] for key in ("pass", "fail", "inconclusive")
    } == scoring["gate_summary"]
    assert report["gate_summary"]["gate_passed_candidates"] == scoring["gate_passed_candidates"]
    for key in (
        "stage_action",
        "continuing_candidates",
        "next_clusters",
        "additional_bundles_required",
    ):
        assert report["stage_plan"][key] == scoring[key]
    assert (
        report["identity"]
        == json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))["identity"]
    )


def test_rankings_with_foreign_identity_fail_closed(tmp_path, isolated_settings, memory_qdrant):
    profile, run_dir, _ = run_pipeline(tmp_path, {})
    path = run_dir / "rankings" / "fake-harrier.dense.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    for scenario in load("profile_mutations.json")["ranking_identity_cases"]:
        path.write_text(json.dumps(mutate(original, scenario)), encoding="utf-8")
        with pytest.raises(ValueError, match=scenario["error"]):
            quality_run.score_run(profile, run_dir)


def test_persisted_vectors_are_checked_before_ranking(tmp_path, isolated_settings, memory_qdrant):
    profile, run_dir, _ = run_pipeline(tmp_path, {})
    path = run_dir / "vectors" / "fake-e5.documents.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    for scenario in load("profile_mutations.json")["vector_artifact_cases"]:
        path.write_text(json.dumps(mutate(original, scenario)), encoding="utf-8")
        (run_dir / "rankings" / "fake-e5.dense.json").unlink()
        with pytest.raises(ValueError, match=scenario["error"]):
            quality_run.rank(profile, run_dir, "fake-e5")
        path.write_text(json.dumps(original), encoding="utf-8")
        quality_run.rank(profile, run_dir, "fake-e5")


def test_freeze_refuses_incomplete_review_with_status(tmp_path):
    profile = quality_run.load_profile(PROFILE)
    run_dir = tmp_path / "run"
    quality_run.init_run(profile, run_dir)
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(
        json.dumps(quality_review.apply_review(profile, decisions("decisions_stage_a.json"))),
        encoding="utf-8",
    )
    expected = load("expectations.json")["review_status"]["stage_a_only"]["summary_prefix"]
    with pytest.raises(ValueError, match=expected):
        quality_run.freeze_run(profile, run_dir, gold_path, history_paths=[])
    assert not (run_dir / "receipt.json").exists()


def test_freeze_validates_model_fingerprints_against_configs(tmp_path):
    for scenario in load("profile_mutations.json")["freeze_cases"]:
        profile = profile_variant(scenario)
        run_dir = tmp_path / scenario["name"]
        quality_run.init_run(profile, run_dir)
        gold_path = tmp_path / f"{scenario['name']}.gold.json"
        gold_path.write_text(
            json.dumps(
                quality_review.apply_review(
                    profile, decisions("decisions_stage_a.json", "decisions_stage_b.json")
                )
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=scenario["error"]):
            quality_run.freeze_run(profile, run_dir, gold_path, history_paths=[])


def test_run_outputs_are_never_overwritten(tmp_path):
    profile = quality_run.load_profile(PROFILE)
    run_dir = tmp_path / "run"
    quality_run.init_run(profile, run_dir)
    with pytest.raises(FileExistsError):
        quality_run.init_run(profile, run_dir)
    scenario = load("profile_mutations.json")["output_root_case"]
    with pytest.raises(ValueError, match=scenario["error"]):
        quality_run.init_run(profile_variant(scenario), tmp_path / "elsewhere")


def test_status_lists_prerequisites_without_secret_values(tmp_path):
    cases = load("preflight_cases.json")
    profile = quality_run.load_profile(PROFILE)
    run_dir = tmp_path / "run"
    quality_run.init_run(profile, run_dir)
    settings = cases["cases"][0]["settings"]
    status = quality_run.run_status(
        profile,
        run_dir,
        decisions("decisions_stage_a.json"),
        settings_factory=lambda path: SimpleNamespace(**settings),
    )
    rendered = json.dumps(status)
    assert cases["secret_marker"] not in rendered
    assert status["prerequisites"]["corpus_manifest_digest"]["met"] is True
    assert status["prerequisites"]["gold_approval"]["met"] is False
    assert status["prerequisites"]["openai_key_present"]["met"] is True
    assert status["prerequisites"]["gpu"]["state"] == "not_checked"
    assert status["steps"]["corpus"] == "done" and status["steps"]["receipt"] == "missing"


def test_baseline_preflight_reports_presence_without_key_or_request():
    from pydantic import ValidationError, create_model

    cases = load("preflight_cases.json")
    protocol = evaluation.load_protocol(CONFIG / "quality_protocol.v2.json")
    for case in cases["cases"]:
        if "settings" in case:

            def factory(path, values=case["settings"]):
                return SimpleNamespace(**values)
        else:

            def factory(path, case=case):
                model = create_model(
                    "FixtureSettings", **{name: (int, ...) for name in case["invalid_fields"]}
                )
                try:
                    model.model_validate(case["invalid_input"])
                except ValidationError as error:
                    raise error from None

        result = quality_run.preflight_baseline(protocol, settings_factory=factory)
        for key, value in case["expected"].items():
            assert result[key] == value, case["name"]
        assert cases["secret_marker"] not in json.dumps(result)
        assert result["requests_sent"] == 0


def _preflight_with_env(tmp_path, *, file_key, environ):
    """Preflight against an in-test .env and an injected process environment."""
    secret_file = tmp_path / ".env"
    secret_file.write_text(
        "SEC_USER_AGENT=Test test@example.com\n"
        + (f"OPENAI_API_KEY={file_key}\n" if file_key is not None else ""),
        encoding="utf-8",
    )
    protocol = deepcopy(evaluation.load_protocol(CONFIG / "quality_protocol.v2.json"))
    protocol["baseline"]["secret_file"] = str(secret_file)
    return quality_run.preflight_baseline(
        protocol,
        settings_factory=lambda path: SimpleNamespace(OPENAI_API_KEY=file_key),
        environ=environ,
    )


@pytest.mark.parametrize(
    ("file_key", "environ", "shadowed"),
    [
        ("sk-test-file-key", {}, False),
        ("sk-test-file-key", {"OPENAI_API_KEY": "sk-test-file-key"}, False),
        ("sk-test-file-key", {"OPENAI_API_KEY": "sk-test-other-key"}, True),
        ("sk-test-file-key", {"OPENAI_API_KEY": ""}, True),
        (None, {"OPENAI_API_KEY": "sk-test-other-key"}, True),
        ("sk-test-file-key", {"UNRELATED": "x"}, False),
    ],
)
def test_baseline_preflight_flags_process_env_key_that_shadows_the_secret_file(
    tmp_path, file_key, environ, shadowed
):
    result = _preflight_with_env(tmp_path, file_key=file_key, environ=environ)
    assert result["env_shadow"] is shadowed
    rendered = json.dumps(result)
    assert "sk-test" not in rendered


def test_cli_review_commands_round_trip(tmp_path, capsys):
    template_path = tmp_path / "template.json"
    evaluation.main(["review-template", "--profile", str(PROFILE), "--output", str(template_path)])
    assert json.loads(template_path.read_text(encoding="utf-8"))["reviewer"]["kind"] is None
    with pytest.raises(SystemExit):
        evaluation.main(
            ["review-template", "--profile", str(PROFILE), "--output", str(template_path)]
        )
    gold_path = tmp_path / "gold.json"
    code = evaluation.main(
        [
            "apply-review",
            "--profile",
            str(PROFILE),
            "--decisions",
            str(FIXTURES / "decisions_stage_a.json"),
            "--output",
            str(gold_path),
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    assert (
        printed["approved"]
        == load("expectations.json")["review_status"]["stage_a_only"]["approved"]
    )
    assert code == 3 and gold_path.exists()  # written, but not freeze-ready


# --------------------------------------------------------------------------- settings from configuration


def test_evaluation_settings_are_loaded_from_versioned_config_and_validated(tmp_path):
    cases = core("config_rule_cases.v1.json")["evaluation_settings"]
    loaded = evaluation.load_settings()
    assert {key: loaded[key] for key in cases["default_expected"]} == cases["default_expected"]
    for scenario in cases["invalid"]:
        path = tmp_path / f"{scenario['name']}.json"
        path.write_text(json.dumps(scenario["value"]), encoding="utf-8")
        with pytest.raises(ValueError, match=scenario["error"]):
            evaluation.load_settings(path)


def test_source_url_prefix_is_a_loaded_setting_not_a_code_constant(tmp_path):
    cases = core("config_rule_cases.v1.json")["evaluation_settings"]
    paired = core("paired_dataset.v1.json")
    protocol = evaluation.load_protocol(CONFIG / "quality_protocol.v1.json")
    evaluation.validate_dataset(paired["corpus"], paired["gold"], protocol, require_human=True)
    path = tmp_path / "alternate_settings.json"
    path.write_text(json.dumps(cases["alternate"]), encoding="utf-8")
    alternate = evaluation.load_settings(path)
    with pytest.raises(ValueError, match=cases["alternate_error"]):
        evaluation.validate_dataset(
            paired["corpus"], paired["gold"], protocol, require_human=True, settings=alternate
        )
    with pytest.raises(ValueError, match=cases["alternate_error"]):
        evaluation.freeze(
            protocol,
            paired["corpus"],
            paired["gold"],
            paired["models"],
            paired["history"],
            settings=alternate,
        )


def test_recall_cutoff_is_an_explicit_argument():
    cutoff = core("config_rule_cases.v1.json")["cutoff"]
    for case in cutoff["recall_cases"]:
        result = evaluation.recall_at_k(case["relevant"], case["ranking"], k=case["k"])
        assert result == case["expected"]
    for invalid in cutoff["invalid_cutoffs"]:
        with pytest.raises(ValueError, match="cutoff"):
            evaluation.recall_at_k(["a"], ["a"], k=invalid)


def test_scoring_and_diagnostics_use_the_protocol_cutoff():
    cutoff = core("config_rule_cases.v1.json")["cutoff"]
    paired = core("paired_dataset.v1.json")
    protocol = evaluation.load_protocol(CONFIG / "quality_protocol.v1.json")
    protocol = {**protocol, "k": cutoff["protocol_k"]}
    receipt = evaluation.freeze(
        protocol,
        paired["corpus"],
        paired["gold"],
        paired["models"],
        paired["history"],
        hybrid_config=paired["hybrid_config"],
    )
    assert receipt["k"] == cutoff["protocol_k"]
    envelopes = {}
    for model, ranks in paired["rankings"].items():
        if model == "local":
            ranks = {**ranks, cutoff["scored_query"]: cutoff["scored_local_ranking"]}
        envelopes[model] = {
            "mode": "dense",
            "freeze_sha256": receipt["freeze_sha256"],
            "corpus_sha256": receipt["corpus_sha256"],
            "model_fingerprint_sha256": evaluation.digest(paired["models"][model]),
            "retrieval_config_sha256": evaluation.digest(receipt["retrieval"]["dense"]),
            "identity": evaluation.corpus_identity(paired["corpus"], paired["gold"]),
            "corpus_chunks_encoded": len(paired["corpus"]["chunks"]),
            "rankings": ranks,
        }
    result = evaluation.evaluate_pair(
        receipt,
        protocol,
        paired["corpus"],
        paired["gold"],
        envelopes["local"],
        envelopes["baseline"],
        local_model="local",
        mode="dense",
    )
    row = next(item for item in result["per_query"] if item["query_id"] == cutoff["scored_query"])
    assert row["local_recall_at_5"] == cutoff["scored_expected_local_recall"]
    assert len(row["local_diagnostics"]["sources"]) == cutoff["scored_expected_sources"]


def test_dense_retrieval_depth_comes_from_the_frozen_receipt():
    cutoff = core("config_rule_cases.v1.json")["cutoff"]
    case = core("dense_vectors.v1.json")

    class Embedder:
        dimensions = case["model_fingerprint"]["dimensions"]

        def index_fingerprint(self, parser_version, chunker_version):
            return case["model_fingerprint"]

        def embed_documents(self, texts):
            return [case["vectors"][text] for text in texts]

        def embed_queries(self, texts):
            return [case["vectors"][text] for text in texts]

    receipt = {
        "corpus_sha256": evaluation.digest(case["corpus"]),
        "gold_sha256": evaluation.digest(case["gold"]),
        "freeze_sha256": evaluation.digest(case),
        "models": {case["model_name"]: case["model_fingerprint"]},
        "retrieval": case["retrieval"],
        "k": cutoff["frozen_dense_k"],
    }
    result = evaluation.dense_rankings(
        case["corpus"], case["gold"], Embedder(), receipt, case["model_name"]
    )
    query_id = case["gold"]["queries"][0]["query_id"]
    assert result["rankings"][query_id] == cutoff["frozen_dense_expected_ranking"]


def test_gate_statement_reports_the_loaded_confidence_level():
    cases = core("config_rule_cases.v1.json")["gate_statement"]
    for case in cases["cases"]:
        summary = evaluation.gate_summary(
            cases["decisions"], gate_eligible=True, confidence=case["confidence"]
        )
        assert case["expected_fragment"] in summary["statement"]
        assert case["absent_fragment"] not in summary["statement"]


def test_profile_stage_index_is_required_and_bounded():
    for scenario in core("config_rule_cases.v1.json")["stage_index"]["invalid_profile_values"]:
        raw = mutate(load("run_profile.json"), scenario)
        if scenario["value"] is None:
            del raw["stage_index"]
        with pytest.raises(ValueError, match=scenario["error"]):
            quality_run.load_profile(PROFILE, override=raw)


def test_review_status_requires_an_explicit_stage_index():
    profile = quality_run.load_profile(PROFILE)
    gold = quality_review.apply_review(profile, decisions("decisions_stage_a.json"))
    corpus = quality_corpus.build_corpus(profile)
    with pytest.raises(TypeError):
        quality_review.review_status(gold, corpus, profile["protocol_config"])


def previous_stage_evidence(tmp_path, corpus):
    """Evidence a frozen earlier stage leaves behind: its run corpus and the chunk digests it froze."""
    paths = {"run_corpus": tmp_path / "run_corpus.json", "stage_report": tmp_path / "report.json"}
    frozen = {chunk["chunk_id"]: evaluation.digest(chunk) for chunk in corpus["chunks"]}
    paths["run_corpus"].write_text(json.dumps(corpus), encoding="utf-8")
    paths["stage_report"].write_text(json.dumps({"chunk_spec_sha256": frozen}), encoding="utf-8")
    return {
        key: {"path": str(path), "sha256": quality_corpus.file_sha256(path)}
        for key, path in paths.items()
    }


def test_review_and_freeze_follow_the_profile_stage(tmp_path):
    case = core("config_rule_cases.v1.json")["stage_index"]["second_stage"]
    override = mutate(load("run_profile.json"), case["mutation"])
    override["corpus_adapter"]["previous_stage_evidence"] = previous_stage_evidence(
        tmp_path, quality_corpus.build_corpus(quality_run.load_profile(PROFILE))
    )
    profile = quality_run.load_profile(PROFILE, override=override)
    gold = quality_review.apply_review(profile, decisions(*case["decision_files"]))
    status = gold["review_status"]
    assert status["freeze_ready"] is False
    blocked = {reason["code"]: reason["message"] for reason in status["blocked_reasons"]}
    assert case["message_fragment"] in blocked[case["blocked_code"]]
    run_dir = tmp_path / "run"
    quality_run.init_run(profile, run_dir)
    gold_path = tmp_path / "gold.json"
    gold_path.write_text(json.dumps(gold), encoding="utf-8")
    with pytest.raises(ValueError, match=case["freeze_history_error"]):
        quality_run.freeze_run(profile, run_dir, gold_path, history_paths=[])
