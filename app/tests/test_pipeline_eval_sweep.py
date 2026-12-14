"""The staged sweep: the grids of the stages, selection on the tuning split
only, one evaluation on the confirmation split, and the decision with each condition's value.

The runner is a fake that scores each (variant, case) pair from a table the test states."""

from __future__ import annotations

import asyncio

import pytest

from sec_rag.pipeline_eval.decision import KEEP_PRODUCTION, RECOMMEND, DecisionRule
from sec_rag.pipeline_eval.settings import (
    SETTINGS_PATH,
    StageA,
    StageB,
    StageC,
    StatisticsSettings,
    Sweep,
    load_settings,
)
from sec_rag.pipeline_eval.stage_store import StageStore
from sec_rag.pipeline_eval.sweep import (
    run_sweep,
    stage_a_variants,
    stage_b_variants,
    stage_c_variants,
)
from sec_rag.pipeline_eval.variants import PRODUCTION, EmbeddingVariant, production_variant
from tests.pipeline_eval_run_support import retrieval, retrieval_run

SETTINGS = load_settings(SETTINGS_PATH)
PRODUCTION_VARIANT = production_variant()
VOYAGE_LITE = EmbeddingVariant(
    provider="voyage", model="voyage-4-lite", dimensions=1024,
    endpoint="https://api.voyageai.com/v1/embeddings", output_dimension_supported=True)
SMALL_GRID = Sweep(
    stage_a=StageA(max_characters=(1200, 2400), boundaries=("fixed",), overlap_shares=(0.0,)),
    stage_b=StageB(candidate_pools=(10, 20), lexical=(False,), rerankers=("rerank-3", None)),
    stage_c=StageC(embeddings=(PRODUCTION_VARIANT.index.embedding, VOYAGE_LITE)),
)
RULE = DecisionRule(min_improvement=0.05, max_latency_p95_ratio=1.5, max_query_cost_ratio=2.0,
                    max_index_cost_ratio=2.0)
STATISTICS = StatisticsSettings(bootstrap_replicates=200, seed=7, confidence=0.95)

TUNING = [retrieval("T1", 1), retrieval("T2", 1), retrieval("T3", 2), retrieval("T4", 3)]
CONFIRMATION = [retrieval("C1", 4, split="confirmation"), retrieval("C2", 5, split="confirmation"),
                retrieval("C3", 6, split="confirmation"), retrieval("C4", 6, split="confirmation")]

STAGE_A_BEST = "c2400f0"
STAGE_B_BEST = "c2400f0.p20-dense-rerank-3"
SELECTED = "c2400f0.voyage-4-lite-1024.p20-dense-rerank-3"


class FakeRunner:
    """Records every call (case ids, variant names) and scores from ``table`` (default 0.5);
    the confirmation cases from ``confirmation`` when it is given."""

    def __init__(self, table: dict[str, float], *, confirmation=None, not_run=()) -> None:
        self.table = table
        self.confirmation = table if confirmation is None else confirmation
        self.not_run = not_run
        self.calls: list[tuple[list[str], list[str]]] = []

    async def __call__(self, cases, variants):
        self.calls.append(([case.id for case in cases], [variant.name for variant in variants]))
        def score(name, case_id):
            table = self.confirmation if case_id.startswith("C") else self.table
            return table.get(name, 0.5)

        return retrieval_run(variants, cases, score, not_run=self.not_run)


def sweep(runner, cases=TUNING + CONFIRMATION, store=None):
    return asyncio.run(run_sweep(
        production=PRODUCTION_VARIANT, cases=cases, grid=SMALL_GRID,
        boundary_window_characters=SETTINGS.retrieval.boundary_window_characters,
        run_variants=runner, rule=RULE, statistics_settings=STATISTICS,
        prices=SETTINGS.prices, store=store))


# ---------------------------------------------------------------- grids


def test_stage_a_crosses_size_boundary_and_overlap_with_production_first():
    grid = SETTINGS.sweep.stage_a
    variants = stage_a_variants(PRODUCTION_VARIANT, grid, 200)
    chunkings = {(v.index.chunking.max_characters, v.index.chunking.boundary,
                  v.index.chunking.overlap_characters) for v in variants}

    # 5 sizes x 2 rules x 2 overlaps; the production chunker (1200, fixed, 0) is one of them.
    assert len(variants) == 20
    assert variants[0] is PRODUCTION_VARIANT
    assert (2400, "block", 360) in chunkings and (600, "fixed", 90) in chunkings
    assert all(v.query == PRODUCTION_VARIANT.query for v in variants)
    assert all(v.index.embedding == PRODUCTION_VARIANT.index.embedding for v in variants)
    block = next(v for v in variants if v.index.chunking.boundary == "block")
    assert block.index.chunking.boundary_window_characters == 200
    assert len({v.name for v in variants}) == 20


def test_stage_b_crosses_the_query_settings_on_each_chunker():
    chunkers = [PRODUCTION_VARIANT.index.chunking,
                stage_a_variants(PRODUCTION_VARIANT, SMALL_GRID.stage_a, 200)[1].index.chunking]
    variants = stage_b_variants(PRODUCTION_VARIANT, chunkers, SMALL_GRID.stage_b)

    # 2 chunkers x 2 pools x 1 lexical x 2 rerankers = 8, production among them.
    assert [v.name for v in variants][:1] == [PRODUCTION]
    assert len(variants) == 8
    unranked = [v for v in variants if v.query.reranker is None]
    assert len(unranked) == 4
    ranked = [v for v in variants if v.query.reranker is not None]
    assert {v.query.reranker.endpoint for v in ranked} == {
        PRODUCTION_VARIANT.query.reranker.endpoint}
    assert all(v.query.passage_limit == PRODUCTION_VARIANT.query.passage_limit for v in variants)


def test_stage_c_varies_the_embedding_on_the_best_chunker_and_query():
    best = stage_b_variants(PRODUCTION_VARIANT, [PRODUCTION_VARIANT.index.chunking],
                            SMALL_GRID.stage_b)[2]
    variants = stage_c_variants(PRODUCTION_VARIANT, best, SMALL_GRID.stage_c)

    assert [v.name for v in variants] == [PRODUCTION, best.name,
                                         f"c1200f0.voyage-4-lite-1024.{best.query.name}"]
    assert variants[2].query == best.query
    assert variants[2].index.chunking == best.index.chunking


def test_the_checked_in_grids_give_valid_variant_names():
    a = stage_a_variants(PRODUCTION_VARIANT, SETTINGS.sweep.stage_a, 200)
    b = stage_b_variants(PRODUCTION_VARIANT, [v.index.chunking for v in a[-2:]],
                         SETTINGS.sweep.stage_b)
    c = stage_c_variants(PRODUCTION_VARIANT, b[-1], SETTINGS.sweep.stage_c)

    # Built through the strict variant models, so every name satisfies their grammar.
    assert len(c) == 1 + len(SETTINGS.sweep.stage_c.embeddings)
    assert len({v.name for v in b}) == len(b)


# ---------------------------------------------------------------- the staged sweep


def test_each_stage_selects_on_the_tuning_split_and_confirmation_runs_once_at_the_end():
    runner = FakeRunner({STAGE_A_BEST: 0.8, STAGE_B_BEST: 0.85, SELECTED: 0.9,
                         PRODUCTION: 0.4})
    result = sweep(runner)

    tuning_ids = [case.id for case in TUNING]
    confirmation_ids = [case.id for case in CONFIRMATION]
    assert [call[0] for call in runner.calls] == [tuning_ids] * 3 + [confirmation_ids]
    assert [stage.selected for stage in result.stages] == [STAGE_A_BEST, STAGE_B_BEST, SELECTED]
    # Stage B ran on the production chunker and on stage A's best one.
    assert {name.split(".")[0] for name in runner.calls[1][1]} == {PRODUCTION, "c1200f0",
                                                                   "c2400f0"}
    assert runner.calls[-1][1] == [PRODUCTION, SELECTED]
    assert result.selected.name == SELECTED


def test_the_decision_on_confirmation_gives_every_condition_value():
    result = sweep(FakeRunner({STAGE_A_BEST: 0.8, STAGE_B_BEST: 0.85, SELECTED: 0.9},
                              confirmation={SELECTED: 0.6, PRODUCTION: 0.4}))

    # Every confirmation case improves by 0.2, so every bootstrap mean is 0.2.
    assert result.comparison["mean_difference"] == pytest.approx(0.2)
    assert result.comparison["lower"] == pytest.approx(0.2)
    assert result.comparison["clusters"] == 3
    conditions = {c.name: c for c in result.decision.conditions}
    assert conditions["mean_improvement"].value == pytest.approx(0.2)
    assert conditions["interval_lower_bound"].met
    # Same stage seconds for both; production reranks with rerank-3 as does the selected one,
    # and both embedding models cost 0.02 per million tokens: every ratio is 1.
    assert conditions["latency_p95_ratio"].value == pytest.approx(1.0)
    assert conditions["query_cost_ratio"].value == pytest.approx(1.0)
    assert conditions["index_cost_ratio"].value == pytest.approx(1.0)
    assert result.decision.outcome == RECOMMEND
    assert result.exit_code == 0


def test_a_small_gain_on_confirmation_keeps_production():
    result = sweep(FakeRunner({STAGE_A_BEST: 0.8, STAGE_B_BEST: 0.85, SELECTED: 0.9},
                              confirmation={SELECTED: 0.42, PRODUCTION: 0.4}))

    assert result.decision.outcome == KEEP_PRODUCTION
    assert not {c.name: c for c in result.decision.conditions}["mean_improvement"].met


def test_production_wins_a_tie_and_confirmation_runs_production_alone():
    runner = FakeRunner({})  # every variant scores 0.5
    result = sweep(runner)

    assert [stage.selected for stage in result.stages] == [PRODUCTION] * 3
    assert runner.calls[-1][1] == [PRODUCTION]
    assert result.decision.outcome == KEEP_PRODUCTION


def test_a_variant_that_did_not_run_is_not_selected():
    runner = FakeRunner({STAGE_A_BEST: 0.9}, not_run=(STAGE_A_BEST,))
    result = sweep(runner)

    assert result.stages[0].selected == PRODUCTION
    assert result.stages[0].intervals[STAGE_A_BEST] is None


def test_production_that_did_not_run_stops_the_sweep_before_confirmation():
    runner = FakeRunner({}, not_run=(PRODUCTION,))
    result = sweep(runner)

    assert len(runner.calls) == 1
    assert result.decision is None and result.confirmation is None
    assert result.exit_code == 2
    assert "stage_a" in result.incomplete[0]


def test_unapproved_cases_do_not_count_in_the_selection():
    unapproved = [retrieval("T9", 7, approved=False)]
    # The unapproved case would make stage A's variant best if it counted.
    runner = FakeRunner({})

    async def scored(cases, variants):
        runner.calls.append(([c.id for c in cases], [v.name for v in variants]))
        return retrieval_run(variants, cases,
                             lambda name, case: 1.0 if case == "T9" and name == STAGE_A_BEST
                             else 0.5)

    result = sweep(scored, TUNING + unapproved + CONFIRMATION)

    assert result.stages[0].selected == PRODUCTION


def test_no_approved_confirmation_case_runs_nothing():
    runner = FakeRunner({})
    result = sweep(runner, TUNING)

    assert runner.calls == []
    assert result.exit_code == 2
    assert "confirmation" in result.incomplete[0]


# ---------------------------------------------------------------- stored stages

SCORES = {STAGE_A_BEST: 0.8, STAGE_B_BEST: 0.85, SELECTED: 0.9, PRODUCTION: 0.4}
STAGE_FILES = ["stage_a", "stage_b", "stage_c", "confirmation"]


class Broken(RuntimeError):
    pass


class BreakingRunner(FakeRunner):
    """A ``FakeRunner`` whose call number ``failing`` (from 0) fails like a lost Qdrant."""

    def __init__(self, table, *, failing: int, **arguments) -> None:
        super().__init__(table, **arguments)
        self.failing = failing

    async def __call__(self, cases, variants):
        if len(self.calls) == self.failing:
            raise Broken("connection lost")
        return await super().__call__(cases, variants)


def store_in(directory, *, resume, secrets=None):
    return StageStore(directory, secrets or {}, resume=resume)


def stored_stages(directory):
    return sorted(path.stem for path in (directory / "stages").glob("*.json"))


@pytest.mark.parametrize("failing", [1, 2, 3], ids=["stage_b", "stage_c", "confirmation"])
def test_a_resumed_sweep_runs_only_what_is_left_and_decides_as_an_unbroken_one(tmp_path, failing):
    unbroken_runner = FakeRunner(SCORES)
    unbroken = sweep(unbroken_runner)
    with pytest.raises(Broken):
        sweep(BreakingRunner(SCORES, failing=failing),
              store=store_in(tmp_path, resume=False))
    assert stored_stages(tmp_path) == sorted(STAGE_FILES[:failing])

    runner = FakeRunner(SCORES)
    store = store_in(tmp_path, resume=True)
    resumed = sweep(runner, store=store)

    assert resumed == unbroken
    assert runner.calls == unbroken_runner.calls[failing:]
    assert store.reused == STAGE_FILES[:failing]
    assert stored_stages(tmp_path) == sorted(STAGE_FILES)


def test_a_fresh_sweep_reads_no_stored_stage(tmp_path):
    sweep(FakeRunner(SCORES), store=store_in(tmp_path, resume=False))

    runner = FakeRunner(SCORES)
    sweep(runner, store=store_in(tmp_path, resume=False))

    assert len(runner.calls) == 4


def test_a_stage_without_a_selection_is_not_stored_and_runs_again(tmp_path):
    sweep(FakeRunner({}, not_run=(PRODUCTION,)), store=store_in(tmp_path, resume=False))
    assert stored_stages(tmp_path) == []

    result = sweep(FakeRunner(SCORES), store=store_in(tmp_path, resume=True))

    assert result.exit_code == 0


def test_a_confirmation_with_a_variant_that_did_not_run_runs_again(tmp_path):
    class ConfirmationOutage(FakeRunner):
        async def __call__(self, cases, variants):
            self.not_run = (SELECTED,) if cases[0].id.startswith("C") else ()
            return await super().__call__(cases, variants)

    assert sweep(ConfirmationOutage(SCORES),
                 store=store_in(tmp_path, resume=False)).exit_code == 2
    assert stored_stages(tmp_path) == sorted(STAGE_FILES[:3])

    runner = FakeRunner(SCORES)
    result = sweep(runner, store=store_in(tmp_path, resume=True))

    assert result.exit_code == 0
    assert runner.calls == [([case.id for case in CONFIRMATION], [PRODUCTION, SELECTED])]


def test_a_stored_stage_of_other_variants_is_run_again(tmp_path):
    """After an earlier stage was removed by hand and chose differently, the later stages'
    stored runs are of variants that the sweep no longer asks for."""
    sweep(FakeRunner(SCORES), store=store_in(tmp_path, resume=False))
    (tmp_path / "stages" / "stage_a.json").unlink()

    runner = FakeRunner({})  # now production wins every stage
    store = store_in(tmp_path, resume=True)
    result = sweep(runner, store=store)

    assert result == sweep(FakeRunner({}))
    assert len(runner.calls) == 4 and store.reused == []


def test_a_stored_stage_holds_no_secret_value(tmp_path):
    secret = "provider failed after 3 attempts"  # what the fake writes as a reason
    sweep(FakeRunner(SCORES, not_run=(STAGE_A_BEST,)),
          store=store_in(tmp_path, resume=False, secrets={"SOME_KEY": secret}))

    text = (tmp_path / "stages" / "stage_a.json").read_text(encoding="utf-8")
    assert secret not in text and "SOME_KEY" in text
