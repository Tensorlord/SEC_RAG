"""The command line of the agent evaluation."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from sec_rag.agent_eval.__main__ import main
from sec_rag.agent_eval.comparison import ComparisonError
from sec_rag.agent_eval.runner import RunStopped
from sec_rag.agent_eval.settings import APP_DIRECTORY
from sec_rag.run_lock import run_lock
from tests.test_agent_eval_cases import (
    answer_case,
    approval_of,
    behaviour_case,
    trigger_case,
    write_cases,
)
from tests.test_agent_eval_settings import valid_settings


class Evaluation:
    """A configuration, a case directory and a recorder in place of the session runner."""

    def __init__(self, tmp_path):
        self.root = tmp_path
        self.document = valid_settings(tmp_path)
        self.settings_path = tmp_path / "agent_eval.json"
        self.write_settings()
        self.cases = tmp_path / "cases"
        approved = trigger_case()
        write_cases(
            self.cases,
            trigger=[approved, trigger_case(id="T2")],
            behaviour=[behaviour_case(id=identifier) for identifier in ("B1", "B2", "B3")],
            answers=[answer_case()],
            approvals=approval_of(approved),
        )
        self.plans = []

    def write_settings(self):
        self.settings_path.write_text(json.dumps(self.document), encoding="utf-8")

    def run_sessions(self, plan):
        self.plans.append(plan)
        return 0

    def main(self, *arguments, **replaced):
        options = {
            "settings_path": self.settings_path,
            "cases_directory": self.cases,
            "run_sessions": self.run_sessions,
            **replaced,
        }
        return main(list(arguments), **options)


@pytest.fixture
def evaluation(tmp_path):
    return Evaluation(tmp_path)


def test_run_prints_the_planned_sessions_before_the_first_session(evaluation, capsys):
    printed_before = []

    def run_sessions(plan):
        printed_before.append(capsys.readouterr().out)
        return 0

    assert evaluation.main("run", "--profile", "full", run_sessions=run_sessions) == 0

    output = printed_before[0]
    for agent in ("claude-small", "claude-large", "codex"):
        assert f"{agent} trigger: 6" in output
        assert f"{agent} behaviour: 9" in output
        assert f"{agent} answer: 3" in output
    assert "Total: 54 sessions" in output


def test_run_names_the_selected_cases_that_do_not_gate_for_lack_of_approval(evaluation, capsys):
    evaluation.main("run", "--profile", "quick")

    line = next(
        line for line in capsys.readouterr().out.splitlines() if line.startswith("Not approved")
    )
    assert line.endswith(": T2, B1, B2, B3")


def test_run_hands_the_resolved_plan_to_the_sessions(evaluation):
    code = evaluation.main("run", "--profile", "quick")

    (plan,) = evaluation.plans
    assert code == 0
    assert plan.profile.name == "quick"
    assert [agent.name for agent in plan.profile.agents] == ["claude-small"]
    assert {layer: [case.id for case in cases] for layer, cases in plan.cases.items()} == {
        "trigger": ["T1", "T2"],
        "behaviour": ["B1", "B2", "B3"],
    }
    assert plan.plugin_directory == APP_DIRECTORY.parent / "plugins" / "sec-rag"
    assert (plan.baseline_run_id, plan.langfuse_export) == (None, True)


def test_run_applies_every_override(evaluation, tmp_path, capsys):
    plugin = tmp_path / "plugin"
    (plugin / ".claude-plugin").mkdir(parents=True)
    (plugin / ".claude-plugin" / "plugin.json").write_text("{}", encoding="utf-8")
    (plugin / "skills" / "sec-rag").mkdir(parents=True)
    (plugin / "skills" / "sec-rag" / "SKILL.md").write_text("skill", encoding="utf-8")

    evaluation.main(
        "run",
        "--profile",
        "full",
        "--agents",
        "claude-large,codex",
        "--layers",
        "behaviour",
        "--cases",
        "B3,B1",
        "--runs",
        "5",
        "--plugin-dir",
        str(plugin),
        "--baseline",
        "run-2026",
        "--no-langfuse",
    )

    (plan,) = evaluation.plans
    assert [agent.name for agent in plan.profile.agents] == ["claude-large", "codex"]
    assert (plan.profile.runs, plan.profile.required_passes) == (5, 2)
    assert {layer: [case.id for case in cases] for layer, cases in plan.cases.items()} == {
        "behaviour": ["B1", "B3"]
    }
    assert plan.plugin_directory == plugin.resolve()
    assert (plan.baseline_run_id, plan.langfuse_export) == ("run-2026", False)
    assert "Total: 20 sessions" in capsys.readouterr().out


def test_the_export_is_off_when_the_configuration_switches_it_off(evaluation):
    evaluation.document["langfuse"]["enabled"] = False
    evaluation.write_settings()

    evaluation.main("run", "--profile", "quick")

    assert evaluation.plans[0].langfuse_export is False


def test_selected_cases_may_leave_a_layer_of_the_profile_without_sessions(evaluation, capsys):
    evaluation.main("run", "--profile", "quick", "--cases", "T2")

    assert "Total: 1 sessions" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "named"),
    [
        (("--profile", "nightly"), "--profile"),
        (("--profile", "quick", "--agents", "gemini"), "--agents"),
        (("--profile", "quick", "--layers", "answer"), "--layers"),
        (("--profile", "quick", "--cases", "B9"), "--cases"),
        (("--profile", "quick", "--cases", "A1"), "--cases"),
        (("--profile", "quick", "--cases", "B1,B1"), "--cases"),
        (("--profile", "quick", "--runs", "0"), "--runs"),
        (("--profile", "quick", "--baseline", "../elsewhere"), "--baseline"),
        (("--profile", "quick", "--plugin-dir", "no-such-directory"), "--plugin-dir"),
    ],
)
def test_run_exits_2_for_an_unusable_option(evaluation, capsys, arguments, named):
    assert evaluation.main("run", *arguments) == 2

    assert named in capsys.readouterr().err
    assert evaluation.plans == []


@pytest.mark.parametrize(
    "arguments",
    [
        (),
        ("run",),
        ("run", "--profile", "quick", "--runs", "two"),
        ("run", "--profile", "quick", "--agents", "codex,"),
        ("run", "--profile", "quick", "--unknown"),
        ("approve-cases",),
        ("delete-cases",),
    ],
)
def test_a_command_line_error_exits_2(evaluation, arguments):
    with pytest.raises(SystemExit) as raised:
        evaluation.main(*arguments)

    assert raised.value.code == 2


def test_run_exits_2_for_an_invalid_configuration_naming_the_field(evaluation, capsys):
    evaluation.document["repetition"]["required_passes"] = 4
    evaluation.write_settings()

    assert evaluation.main("run", "--profile", "quick") == 2

    captured = capsys.readouterr()
    assert "repetition.required_passes" in captured.err
    assert "Planned" not in captured.out
    assert evaluation.plans == []


def test_run_exits_2_for_an_invalid_case_even_in_an_unselected_layer(evaluation, capsys):
    (evaluation.cases / "answers.jsonl").write_text('{"id": "A1"}\n', encoding="utf-8")

    assert evaluation.main("run", "--profile", "quick") == 2

    assert "answers.jsonl:1" in capsys.readouterr().err
    assert evaluation.plans == []


@pytest.mark.parametrize("command", [("run", "--profile", "quick"), ("review-cases",)])
def test_service_data_that_the_scripted_service_rejects_exits_2(evaluation, capsys, command):
    case = behaviour_case(service={"companies": [], "faults": {"rate_limits": []}})
    write_cases(evaluation.cases, behaviour=[case])

    assert evaluation.main(*command) == 2

    assert "behaviour/B1.json: service.companies" in capsys.readouterr().err
    assert evaluation.plans == []


def test_run_exits_2_when_a_selected_layer_has_no_cases(evaluation, capsys):
    (evaluation.cases / "answers.jsonl").unlink()

    assert evaluation.main("run", "--profile", "full") == 2

    assert "answer" in capsys.readouterr().err
    assert evaluation.plans == []


def test_a_second_run_finds_the_run_lock_and_exits_2(evaluation, capsys):
    inner = []

    def run_sessions(plan):
        inner.append(evaluation.main("run", "--profile", "quick"))
        return 0

    assert evaluation.main("run", "--profile", "quick", run_sessions=run_sessions) == 0

    assert inner == [2]
    assert evaluation.plans == []
    assert "run lock" in capsys.readouterr().err


def test_the_run_lock_lies_under_the_report_root_and_is_released(evaluation):
    report_root = evaluation.root / "reports"

    with run_lock(report_root):
        assert evaluation.main("run", "--profile", "quick") == 2
    assert evaluation.main("run", "--profile", "quick") == 0
    assert evaluation.main("run", "--profile", "quick") == 0


def test_another_process_finds_the_run_lock(evaluation):
    report_root = evaluation.root / "reports"
    program = (
        "import sys\n"
        "from pathlib import Path\n"
        "from sec_rag.run_lock import RunLockError, run_lock\n"
        "try:\n"
        "    with run_lock(Path(sys.argv[1])):\n"
        "        raise SystemExit(0)\n"
        "except RunLockError:\n"
        "    raise SystemExit(2)\n"
    )

    def other_process():
        command = [sys.executable, "-c", program, str(report_root)]
        return subprocess.run(command, cwd=APP_DIRECTORY, check=False).returncode

    with run_lock(report_root):
        assert other_process() == 2
    assert other_process() == 0


def test_a_failure_of_the_sessions_exits_2_without_printing_its_message(evaluation, capsys):
    secret = "-".join(["value", "only", "known", "at", "run", "time"])

    def run_sessions(plan):
        raise OSError(secret)

    assert evaluation.main("run", "--profile", "quick", run_sessions=run_sessions) == 2

    error = capsys.readouterr().err
    assert "OSError" in error
    assert secret not in error


def test_the_exit_code_of_the_sessions_is_the_exit_code(evaluation):
    assert evaluation.main("run", "--profile", "quick", run_sessions=lambda plan: 1) == 1


def review_document(evaluation):
    return evaluation.root / "reports" / "case-review" / "review.md"


def test_review_cases_writes_one_document_under_the_report_root(evaluation, capsys):
    assert evaluation.main("review-cases") == 0

    document = review_document(evaluation)
    text = document.read_text(encoding="utf-8")
    for identifier in ("T1", "T2", "B1", "B2", "B3", "A1"):
        assert f"### {identifier}\n" in text
    assert str(document) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("arguments", "shown"),
    [
        (("B2", "T1"), ["T1", "B2"]),
        (("--layers", "trigger,answer"), ["T1", "T2", "A1"]),
    ],
    ids=["by-id", "by-layer"],
)
def test_review_cases_renders_the_selected_cases(evaluation, arguments, shown):
    assert evaluation.main("review-cases", *arguments) == 0

    text = review_document(evaluation).read_text(encoding="utf-8")
    assert [line[4:] for line in text.splitlines() if line.startswith("### ")] == shown


def test_review_cases_exits_2_for_an_unknown_case(evaluation, capsys):
    assert evaluation.main("review-cases", "B9") == 2

    assert not review_document(evaluation).exists()


def test_approve_cases_approves_the_named_cases(evaluation):
    assert evaluation.main("approve-cases", "B2", "A1") == 0

    approvals = json.loads((evaluation.cases / "approvals.json").read_text(encoding="utf-8"))
    assert sorted(approvals["approvals"]) == ["A1", "B2", "T1"]


def test_approve_cases_exits_2_for_an_unknown_case(evaluation, capsys):
    before = (evaluation.cases / "approvals.json").read_bytes()

    assert evaluation.main("approve-cases", "B2", "B9") == 2

    assert (evaluation.cases / "approvals.json").read_bytes() == before


def test_the_module_runs_as_a_command():
    completed = subprocess.run(
        [sys.executable, "-m", "sec_rag.agent_eval", "run", "--help"],
        cwd=APP_DIRECTORY,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0
    for option in (
        "--profile",
        "--agents",
        "--layers",
        "--cases",
        "--runs",
        "--plugin-dir",
        "--baseline",
        "--no-langfuse",
    ):
        assert option in completed.stdout


def test_run_takes_the_index_state_from_the_profile_and_the_option_replaces_it(
    evaluation, capsys
):
    assert evaluation.main("run", "--profile", "full") == 0
    assert evaluation.main("run", "--profile", "full", "--index", "cold") == 0

    assert [plan.profile.index for plan in evaluation.plans] == ["warm", "cold"]
    output = capsys.readouterr().out
    assert "Index at the start of the answer layer: warm." in output
    assert "Index at the start of the answer layer: cold." in output


def test_run_without_the_answer_layer_prints_no_index_state(evaluation, capsys):
    assert evaluation.main("run", "--profile", "quick") == 0

    assert "Index at the start" not in capsys.readouterr().out


def test_run_refuses_an_unknown_index_state(evaluation, capsys):
    with pytest.raises(SystemExit):
        evaluation.main("run", "--profile", "full", "--index", "lukewarm")

    assert "--index" in capsys.readouterr().err
    assert evaluation.plans == []


def test_the_web_arm_runs_the_answer_layer_only(evaluation, capsys):
    assert (
        evaluation.main(
            "run", "--profile", "full", "--agents", "claude-web", "--layers", "answer"
        )
        == 0
    )
    (plan,) = evaluation.plans
    assert [(agent.name, agent.skill, agent.web) for agent in plan.profile.agents] == [
        ("claude-web", False, True)
    ]

    assert evaluation.main("run", "--profile", "full", "--agents", "claude-web") == 2
    assert "claude-web has no skill" in capsys.readouterr().err
    assert len(evaluation.plans) == 1


# --------------------------------------------------------------------------- comparison


class Comparisons:
    """Records what the comparison was asked to compare, in place of writing it."""

    def __init__(self, root, failure=None):
        self.calls, self.root, self.failure = [], root, failure

    def __call__(self, settings, run_ids):
        self.calls.append(list(run_ids))
        if self.failure is not None:
            raise self.failure
        return self.root / run_ids[0]


def test_the_comparison_profile_runs_warm_with_both_arms_then_cold_and_compares_the_runs(
    evaluation, capsys
):
    compare = Comparisons(evaluation.root)

    assert evaluation.main("run", "--profile", "comparison", compare=compare) == 0

    warm, cold = evaluation.plans
    assert [agent.name for agent in warm.profile.agents] == ["claude-small", "claude-web"]
    assert [agent.name for agent in cold.profile.agents] == ["claude-small"]
    assert (warm.profile.index, cold.profile.index) == ("warm", "cold")
    assert set(warm.cases) == set(cold.cases) == {"answer"}
    assert warm.run_id != cold.run_id
    assert compare.calls == [[warm.run_id, cold.run_id]]
    output = capsys.readouterr().out
    assert output.index("Index at the start of the answer layer: warm.") < output.index(
        "Index at the start of the answer layer: cold."
    )
    assert f"Comparison: {evaluation.root / warm.run_id / 'comparison.md'}" in output


def test_a_run_of_several_states_exits_with_the_highest_code_and_runs_every_state(evaluation):
    codes = iter([2, 1])

    def run_sessions(plan):
        evaluation.plans.append(plan)
        return next(codes)

    compare = Comparisons(evaluation.root)
    code = evaluation.main(
        "run", "--profile", "comparison", run_sessions=run_sessions, compare=compare
    )

    assert code == 2
    assert len(evaluation.plans) == 2
    assert len(compare.calls) == 1


def test_a_stop_of_the_last_state_still_writes_the_comparison(evaluation):
    def run_sessions(plan):
        evaluation.plans.append(plan)
        if plan.profile.index == "cold":
            raise RunStopped(2)
        return 0

    compare = Comparisons(evaluation.root)
    code = evaluation.main(
        "run", "--profile", "comparison", run_sessions=run_sessions, compare=compare
    )

    assert code == 2
    assert compare.calls == [[plan.run_id for plan in evaluation.plans]]


def test_a_profile_that_is_no_comparison_writes_none(evaluation):
    compare = Comparisons(evaluation.root)

    assert evaluation.main("run", "--profile", "full", compare=compare) == 0

    assert compare.calls == []
    (plan,) = evaluation.plans
    assert plan.run_id is not None


def test_compare_writes_the_comparison_of_the_named_runs(evaluation, capsys):
    compare = Comparisons(evaluation.root)

    assert evaluation.main("compare", "run-a", "run-b", compare=compare) == 0

    assert compare.calls == [["run-a", "run-b"]]
    assert "comparison.md" in capsys.readouterr().out
    assert evaluation.plans == []


def test_a_comparison_that_cannot_be_made_exits_2_with_its_reason(evaluation, capsys):
    compare = Comparisons(evaluation.root, ComparisonError("the arm web is in two runs"))

    assert evaluation.main("compare", "run-a", "run-b", compare=compare) == 2

    assert "the arm web is in two runs" in capsys.readouterr().err
