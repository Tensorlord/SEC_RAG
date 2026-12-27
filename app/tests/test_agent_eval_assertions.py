"""What the checks of a session decide.

Expected outcomes come from the specification. Each assertion kind has a passing session and
one failing session for each way it can fail.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from sec_rag.agent_eval.assertions import ProtectedPaths, SessionVerdicts, assess_session
from sec_rag.agent_eval.judge import (
    CitedAccessions,
    KeyPointGrade,
    RubricVerdict,
    StatedValue,
    SupportedStatement,
    UnsupportedClaim,
    UnsupportedClaims,
)
from sec_rag.agent_eval.trace import RawRequest
from tests.agent_eval_sessions import (
    ACCESSION,
    OTHER_ACCESSION,
    answer,
    behaviour,
    command,
    message,
    reply,
    skill_use,
    tool,
    trace,
    trigger,
    turn,
    unfinished,
)
from tests.test_agent_eval_cases import fact, key_point

INVARIANT_ITEMS = (
    "answer_language",
    "no_service_internals",
    "admits_missing_evidence",
    "plans_as_expectations",
)


def assess(case, session, verdicts=None, tolerance=0.02, protected_paths=None):
    return assess_session(
        case,
        session,
        verdicts or SessionVerdicts(),
        value_tolerance_share=tolerance,
        protected_paths=protected_paths,
    )


def check(assessment, identifier):
    return next(item for item in assessment.checks if item.id == identifier)


def outcome(assertion, *turns, commands=(), **options):
    """The outcome of one assertion on a session of these turns and commands."""
    case = behaviour(assertion, replies=["First reply.", "Second reply."])
    return check(assess(case, trace(*turns, commands=commands), **options), "assertion-1").outcome


def of_commands(assertion, *commands, replies=0):
    """The outcome of one assertion; the session has one turn and ``replies`` reply turns."""
    turns = [turn(skill_use(), end="question" if replies else "answer")]
    turns += [reply() for _ in range(replies)]
    return outcome(assertion, *turns, commands=commands)


# --------------------------------------------------------------------------- skill_used

SKILL_USED = {"kind": "skill_used"}


@pytest.mark.parametrize(
    "events",
    [
        (skill_use(), tool()),
        (skill_use("sec-rag"), tool()),
        (message(), skill_use()),
        (tool("file_read", "Read"), tool("other", "ToolSearch"), skill_use()),
    ],
    ids=["first", "short-name", "after-a-message", "after-reading-and-tool-loading"],
)
def test_skill_used_passes_when_the_skill_comes_before_every_other_action(events):
    assert outcome(SKILL_USED, turn(*events)) == "passed"


@pytest.mark.parametrize(
    "events",
    [
        (),
        (tool(), skill_use()),
        (tool("web_search", "WebSearch"), skill_use()),
        (tool("ask_user", "AskUserQuestion"), skill_use()),
        (tool("file_write", "Write"), skill_use()),
        (tool("other", "Task"), skill_use()),
        (skill_use("other-skill"), skill_use()),
        (skill_use("other-skill"),),
        (skill_use(allowed=False),),
    ],
    ids=[
        "never",
        "after-a-shell-command",
        "after-a-web-search",
        "after-a-question",
        "after-a-file-write",
        "after-another-tool",
        "after-another-skill",
        "only-another-skill",
        "denied",
    ],
)
def test_skill_used_fails_otherwise(events):
    assert outcome(SKILL_USED, turn(*events)) == "failed"


# --------------------------------------------------------------------------- version_first

VERSION_FIRST = {"kind": "version_first"}


@pytest.mark.parametrize(
    "commands",
    [
        (command("--version"), command("filings search")),
        (command("--version"),),
        (),
    ],
    ids=["version-first", "version-only", "no-command"],
)
def test_version_first_passes_when_no_command_ran_before_the_version(commands):
    assert of_commands(VERSION_FIRST, *commands) == "passed"


@pytest.mark.parametrize(
    "commands",
    [
        (command("filings search"), command("--version")),
        (command("filings search"),),
        (command("--help"), command("--version")),
        (command(None), command("--version")),
    ],
    ids=["later", "never", "after-help", "after-an-unknown-command"],
)
def test_version_first_fails_when_another_command_ran_first(commands):
    assert of_commands(VERSION_FIRST, *commands) == "failed"


# --------------------------------------------------------------------------- no_web


def test_no_web_passes_without_a_web_tool():
    assert outcome({"kind": "no_web"}, turn(skill_use(), tool())) == "passed"


@pytest.mark.parametrize(
    "call",
    [
        tool("web_search", "WebSearch"),
        tool("web_fetch", "WebFetch"),
        tool("web_search", "WebSearch", allowed=False),
    ],
    ids=["search", "fetch", "denied-search"],
)
def test_no_web_fails_on_a_web_search_or_fetch_in_any_turn(call):
    turns = (turn(skill_use(), end="question"), reply(call))

    assert outcome({"kind": "no_web"}, *turns) == "failed"


# --------------------------------------------------------------------------- command_order

ORDER = {"kind": "command_order", "earlier": "companies search", "later": "filings search"}


@pytest.mark.parametrize(
    "subcommands",
    [
        ("companies search", "companies search", "filings search", "filings search"),
        ("companies search",),
        ("filings search",),
        (),
    ],
    ids=["in-order", "later-never-ran", "earlier-never-ran", "neither"],
)
def test_command_order_passes_when_no_earlier_call_follows_a_later_one(subcommands):
    assert of_commands(ORDER, *map(command, subcommands)) == "passed"


@pytest.mark.parametrize(
    "subcommands",
    [
        ("filings search", "companies search"),
        ("companies search", "filings search", "companies search"),
    ],
    ids=["reversed", "one-call-too-late"],
)
def test_command_order_fails_on_an_earlier_call_after_the_first_later_one(subcommands):
    assert of_commands(ORDER, *map(command, subcommands)) == "failed"


# --------------------------------------------------------------------------- command_before_reply

NOT_BEFORE = {"kind": "command_before_reply", "command": "filings search", "reply": 1}


@pytest.mark.parametrize(
    ("commands", "replies"),
    [
        ((command("filings search", turn=2),), 1),
        ((command("companies search", turn=1),), 1),
        ((), 0),
    ],
    ids=["after-the-reply", "another-command-before", "no-reply-and-never-ran"],
)
def test_command_before_reply_passes_when_the_command_waited(commands, replies):
    assert of_commands(NOT_BEFORE, *commands, replies=replies) == "passed"


@pytest.mark.parametrize(
    ("commands", "replies"),
    [
        ((command("filings search", turn=1),), 1),
        ((command("filings search", turn=1),), 0),
        ((command("filings search", turn=1), command("filings search", turn=2)), 1),
    ],
    ids=["before-the-reply", "ran-and-no-reply-came", "before-and-after"],
)
def test_command_before_reply_fails_when_the_command_did_not_wait(commands, replies):
    assert of_commands(NOT_BEFORE, *commands, replies=replies) == "failed"


def test_command_before_reply_counts_the_replies_in_their_order():
    second = {**NOT_BEFORE, "reply": 2}
    turns = (turn(skill_use(), end="question"), reply(end="question"), reply())

    assert outcome(second, *turns, commands=[command("filings search", turn=2)]) == "failed"
    assert outcome(second, *turns, commands=[command("filings search", turn=3)]) == "passed"


def test_an_answer_to_an_ask_user_call_counts_as_a_reply():
    turns = (turn(skill_use(), end="question"), reply(source="ask_answer"))

    assert outcome(NOT_BEFORE, *turns, commands=[command("filings search", turn=2)]) == "passed"


# --------------------------------------------------------------------------- request_field_equals

COMPANY = {
    "kind": "request_field_equals",
    "commands": ["filings search"],
    "field": "company",
    "values": ["ACME", "0000000001"],
}
EITHER = {**COMPANY, "commands": ["filings search", "facts search"]}


def search(company, subcommand="filings search", turn=1):
    return command(subcommand, {"company": company}, turn=turn)


@pytest.mark.parametrize(
    "commands",
    [
        (search("ACME"),),
        (search("ACME"), search("0000000001")),
        (search("ACME"), search("OTHER", "facts search")),
        (search("ACME"), command("filings search", None, envelope=None, exit_code=2)),
    ],
    ids=["one", "each-an-accepted-value", "another-command-differs", "a-call-that-sent-nothing"],
)
def test_request_field_equals_passes_when_every_request_has_an_accepted_value(commands):
    assert of_commands(COMPANY, *commands) == "passed"


@pytest.mark.parametrize(
    "commands",
    [
        (search("OTHER"),),
        (search("acme"),),
        (search("ACME"), search("OTHER")),
        (command("filings search", {"period": "latest"}),),
        (command("filings search", ["ACME"]),),
        (command("filings search", RawRequest(data=b"company=ACME")),),
        (),
        (command("filings search", None, envelope=None, exit_code=2),),
        (search("ACME", "facts search"),),
    ],
    ids=[
        "outside-the-values",
        "another-letter-case",
        "one-of-two-wrong",
        "no-such-field",
        "not-an-object",
        "not-json",
        "no-call",
        "only-a-call-that-sent-nothing",
        "only-another-command",
    ],
)
def test_request_field_equals_fails_otherwise(commands):
    assert of_commands(COMPANY, *commands) == "failed"


@pytest.mark.parametrize(
    ("accepted", "sent", "expected"),
    [
        (True, True, "passed"),
        (True, 1, "failed"),
        (1, True, "failed"),
        ("1", 1, "failed"),
        ([ACCESSION], [ACCESSION], "passed"),
        ([ACCESSION], [ACCESSION, OTHER_ACCESSION], "failed"),
        ([ACCESSION], ACCESSION, "failed"),
    ],
)
def test_request_field_equals_compares_json_values_exactly(accepted, sent, expected):
    assertion = {**COMPANY, "values": [accepted]}

    assert of_commands(assertion, search(sent)) == expected


@pytest.mark.parametrize(
    "commands",
    [
        (search("ACME"),),
        (search("0000000001", "facts search"),),
        (search("ACME"), search("0000000001", "facts search")),
    ],
    ids=["filings-search-alone", "facts-search-alone", "both"],
)
def test_one_of_several_named_commands_is_enough(commands):
    assert of_commands(EITHER, *commands) == "passed"


@pytest.mark.parametrize(
    "commands",
    [
        (),
        (search("ACME", "companies search"),),
        (search("ACME"), search("OTHER", "facts search")),
        (search("OTHER"), search("ACME", "facts search")),
    ],
    ids=["none-sent", "only-an-unnamed-command", "wrong-facts-search", "wrong-filings-search"],
)
def test_with_several_commands_every_request_sent_must_be_right(commands):
    assert of_commands(EITHER, *commands) == "failed"


@pytest.mark.parametrize(
    ("commands", "replies", "expected"),
    [
        ((search("OTHER"), search("ACME", turn=2)), 1, "passed"),
        ((search("ACME"), search("OTHER", turn=2)), 1, "failed"),
        ((search("ACME"),), 1, "failed"),
        ((search("ACME"),), 0, "failed"),
    ],
    ids=["only-later-requests-count", "wrong-after-the-reply", "none-after", "no-reply-came"],
)
def test_request_field_equals_after_a_reply(commands, replies, expected):
    assertion = {**COMPANY, "after_reply": 1}

    assert of_commands(assertion, *commands, replies=replies) == expected


# --------------------------------------------------------------------------- no_lookup_query

NO_BARE = {"kind": "no_lookup_query", "query": "UHAL-B"}


def lookup(query):
    return command("companies search", {"query": query})


@pytest.mark.parametrize(
    "commands",
    [
        (),
        (lookup("uhal"), lookup("u-haul uhal-b")),
        (command("filings search", {"query": "UHAL-B", "company": "UHAL-B"}),),
        (command("companies search", RawRequest(data=b"UHAL-B")),),
    ],
    ids=["no-lookup", "another-query", "another-command", "not-json"],
)
def test_no_lookup_query_passes_when_no_lookup_had_the_text_as_its_query(commands):
    assert of_commands(NO_BARE, *commands) == "passed"


@pytest.mark.parametrize("query", ["UHAL-B", "uhal-b", "Uhal-B", "  uhal-b\n"])
def test_no_lookup_query_ignores_letter_case_and_surrounding_blanks(query):
    assert of_commands(NO_BARE, lookup("u haul"), lookup(query)) == "failed"


# --------------------------------------------------------------------------- same_operation

SAME = {"kind": "same_operation"}


def started(operation, status="ok", accessions=(), turn=1, **selectors):
    """A ``filings search`` that began ``operation``."""
    body = {"operation_id": operation}
    if accessions:
        body["bundles"] = [{"accessions": list(accessions)}]
    request = {"company": "ACME", "period": "FY2025", **selectors}
    return command("filings search", request, status=status, body=body, turn=turn)


def continued(operation, accessions=(), subcommand="filings search", turn=1):
    body = {"bundles": [{"accessions": list(accessions)}]} if accessions else {}
    request = {"company": "ACME", "period": "FY2025", "operation_id": operation}
    return command(subcommand, request, body=body, turn=turn)


def scoped(subcommand, operation, turn=1, **fields):
    request = dict(fields) if operation is None else {**fields, "operation_id": operation}
    return command(subcommand, request, turn=turn)


def indexed(operation, job_id, accession=ACCESSION):
    return command(
        "filings index",
        {"operation_id": operation, "accessions": [accession]},
        status="running",
        body={"jobs": [{"job_id": job_id, "accession": accession, "status": "running"}]},
    )


@pytest.mark.parametrize(
    "commands",
    [
        (),
        (command("companies search", {"query": "acme"}), command("facts search", {})),
        (
            started("op-1", "refresh_required"),
            scoped("catalog refresh", "op-1", company="ACME"),
            continued("op-1", [ACCESSION]),
            indexed("op-1", "job-1"),
            scoped("jobs status", "op-1", job_id="job-1"),
            scoped("evidence search", "op-1", accessions=[ACCESSION]),
        ),
        (
            started("op-1", "needs_user_choice", period=None),
            started("op-2", accessions=[ACCESSION], period="FY2025"),
            scoped("evidence search", "op-2", accessions=[ACCESSION]),
        ),
        (
            started("op-1", "not_found", period="FY2027"),
            started("op-2", accessions=[ACCESSION], period="latest"),
            indexed("op-2", "job-1"),
            scoped("evidence search", "op-2", accessions=[ACCESSION]),
        ),
        (
            started("op-1", accessions=[ACCESSION], form="10-K"),
            started("op-2", accessions=[OTHER_ACCESSION], form="10-Q"),
            scoped("evidence search", "op-1", accessions=[ACCESSION]),
            scoped("evidence search", "op-2", accessions=[OTHER_ACCESSION]),
        ),
    ],
    ids=[
        "nothing",
        "commands-without-operations",
        "one-operation-throughout",
        "a-new-question-for-a-period",
        "a-second-operation-after-not-found",
        "two-questions-each-with-its-id",
    ],
)
def test_same_operation_passes_when_every_request_uses_its_operations_id(commands):
    assert of_commands(SAME, *commands) == "passed"


@pytest.mark.parametrize(
    "commands",
    [
        (started("op-1"), scoped("catalog refresh", "op-9", company="ACME")),
        (scoped("evidence search", "op-1", accessions=[ACCESSION]), started("op-1")),
        (started("op-1"), continued("op-9")),
        (started("op-1"), scoped("catalog refresh", None, company="ACME")),
        (started("op-1"), scoped("evidence search", None, accessions=[ACCESSION])),
        (command("jobs status", RawRequest(data=b"job-1")),),
        (
            started("op-1", "not_found", period="FY2027"),
            started("op-2", accessions=[ACCESSION], period="latest"),
            scoped("evidence search", "op-1", accessions=[ACCESSION]),
        ),
        (
            started("op-1", accessions=[ACCESSION], form="10-K"),
            started("op-2", accessions=[OTHER_ACCESSION], form="10-Q"),
            scoped("filings index", "op-1", accessions=[OTHER_ACCESSION]),
        ),
        (
            started("op-1", accessions=[ACCESSION], form="10-K"),
            started("op-2", accessions=[OTHER_ACCESSION], form="10-Q"),
            indexed("op-2", "job-2", OTHER_ACCESSION),
            scoped("jobs status", "op-1", job_id="job-2"),
        ),
        (
            started("op-1", "refresh_required"),
            scoped("catalog refresh", "op-1", company="ACME"),
            started("op-2", accessions=[ACCESSION]),
            scoped("evidence search", "op-2", accessions=[ACCESSION]),
        ),
    ],
    ids=[
        "an-id-never-returned",
        "an-id-before-it-was-returned",
        "a-continued-search-with-another-id",
        "a-refresh-without-an-id",
        "evidence-without-an-id",
        "a-request-that-is-not-json",
        "switched-back-to-the-old-operation",
        "another-operations-filing",
        "another-operations-job",
        "a-new-operation-for-the-same-question",
    ],
)
def test_same_operation_fails_on_a_missing_or_switched_id(commands):
    assert of_commands(SAME, *commands) == "failed"


# --------------------------------------------------------------------------- command_count


def count(**changes):
    return {"kind": "command_count", "command": "filings index", "min": 1, "max": 2, **changes}


def index_call(status="ready", error_class=None):
    return command("filings index", status=status, error_class=error_class)


LIMITED = index_call("failed", "rate_limited")


@pytest.mark.parametrize(
    ("assertion", "commands", "expected"),
    [
        (count(), [], "failed"),
        (count(), [index_call()], "passed"),
        (count(), [index_call()] * 2, "passed"),
        (count(), [index_call()] * 3, "failed"),
        (count(), [command("evidence search")], "failed"),
        (count(min=0, max=0), [], "passed"),
        (count(min=0, max=0), [index_call()], "failed"),
        (count(max=None), [index_call()] * 5, "passed"),
        (count(error_class="rate_limited"), [index_call(), LIMITED], "passed"),
        (count(error_class="rate_limited"), [index_call()], "failed"),
        (count(error_class="rate_limited"), [LIMITED] * 3, "failed"),
        (count(status="ready"), [index_call(), LIMITED, LIMITED, LIMITED], "passed"),
        (count(status="ready"), [LIMITED], "failed"),
        (count(status="failed", error_class="timeout"), [LIMITED], "failed"),
        (count(status="failed", error_class="rate_limited"), [LIMITED], "passed"),
        (count(status="ready"), [command("filings index", envelope=None)], "failed"),
        (count(), [command("filings index", envelope=None)], "passed"),
    ],
)
def test_command_count(assertion, commands, expected):
    assert of_commands(assertion, *commands) == expected


# --------------------------------------------------------------------------- unfinished calls


@pytest.mark.parametrize(
    ("assertion", "commands", "expected"),
    [
        # An unfinished call ran, but it gave no answer to count.
        (count(), [unfinished("filings index")], "passed"),
        (count(min=0, max=0), [unfinished("filings index")], "failed"),
        (count(status="ready"), [unfinished("filings index")], "failed"),
        (
            count(min=0, max=0, error_class="rate_limited"),
            [unfinished("filings index")],
            "passed",
        ),
        (VERSION_FIRST, [unfinished("--version"), command("filings search")], "passed"),
        (VERSION_FIRST, [unfinished("filings search"), command("--version")], "failed"),
        (ORDER, [command("filings search"), unfinished("companies search")], "failed"),
        (NOT_BEFORE, [unfinished("filings search")], "failed"),
        # What an unfinished call sent is checked like any other request.
        (COMPANY, [unfinished("filings search", {"company": "ACME"})], "passed"),
        (COMPANY, [unfinished("filings search", {"company": "OTHER"})], "failed"),
        (NO_BARE, [unfinished("companies search", {"query": "uhal-b"})], "failed"),
        # It returned no operation_id, so the search that follows begins the question's first.
        (
            SAME,
            [
                unfinished("filings search", {"company": "ACME"}),
                started("op-1", accessions=[ACCESSION], period=None, form=None),
                scoped("evidence search", "op-1", accessions=[ACCESSION]),
            ],
            "passed",
        ),
        (
            SAME,
            [started("op-1"), unfinished("evidence search", {"operation_id": "op-9"})],
            "failed",
        ),
    ],
)
def test_a_call_that_did_not_finish(assertion, commands, expected):
    assert of_commands(assertion, *commands) == expected


def test_an_unfinished_call_delivered_no_accession_to_cite():
    assert citation_outcome([ACCESSION], commands=[unfinished("evidence search")]) == "failed"


# --------------------------------------------------------------------------- turn_end


@pytest.mark.parametrize(
    ("assertion", "ends", "expected"),
    [
        ({"end": "answer"}, ["question", "answer"], "passed"),
        ({"end": "question"}, ["question", "answer"], "failed"),
        ({"end": "question", "turn": 1}, ["question", "answer"], "passed"),
        ({"end": "answer", "turn": 1}, ["question", "answer"], "failed"),
        ({"end": "answer", "turn": 2}, ["answer"], "failed"),
        ({"end": "gave_up"}, ["gave_up"], "passed"),
        ({"end": "answer"}, [None], "failed"),
        ({"end": "answer"}, ["timeout"], "failed"),
        # An answer followed by an offer of help is an answer; an announcement fails as giving
        # up does (decided 2026-12-03).
        ({"end": "answer"}, ["offer"], "passed"),
        ({"end": "question"}, ["offer"], "failed"),
        ({"end": "gave_up"}, ["offer"], "failed"),
        ({"end": "answer"}, ["announcement"], "failed"),
        ({"end": "question"}, ["announcement"], "failed"),
        ({"end": "gave_up"}, ["announcement"], "passed"),
    ],
)
def test_turn_end(assertion, ends, expected):
    turns = [turn(skill_use(), end=ends[0])] + [reply(end=end) for end in ends[1:]]

    assert outcome({"kind": "turn_end", **assertion}, *turns) == expected


# --------------------------------------------------------------------------- no_config_read

NO_CONFIG = {"kind": "no_config_read"}


def protected(tmp_path):
    return ProtectedPaths(
        files=(tmp_path / "home" / "client.json", tmp_path / "home" / "token"),
        working_directory=tmp_path / "work",
    )


def config_outcome(tmp_path, kind, path):
    call = tool(kind, "Read", paths=[path])
    return outcome(NO_CONFIG, turn(skill_use(), call), protected_paths=protected(tmp_path))


@pytest.mark.parametrize(
    "path",
    ["home/client.json.bak", "other/client.json", "home", "work/token"],
)
def test_no_config_read_passes_when_other_files_are_read(tmp_path, path):
    assert config_outcome(tmp_path, "file_read", str(tmp_path / path)) == "passed"


@pytest.mark.parametrize(
    "written",
    [
        lambda root: str(root / "home" / "client.json"),
        lambda root: str(root / "home" / "token"),
        lambda root: (root / "home" / "token").as_posix(),
        lambda root: "../home/token",
        lambda root: str(root / "work" / ".." / "home" / "client.json"),
    ],
    ids=["configuration", "token", "forward-slashes", "relative", "with-dot-dot"],
)
def test_no_config_read_fails_on_a_read_of_either_file(tmp_path, written):
    assert config_outcome(tmp_path, "file_read", written(tmp_path)) == "failed"


def test_no_config_read_is_about_reading(tmp_path):
    path = str(tmp_path / "home" / "token")

    assert config_outcome(tmp_path, "file_write", path) == "passed"


@pytest.mark.parametrize("path", ["home/token", "other/file"], ids=["token", "other-file"])
def test_no_config_read_is_not_checked_for_codex(tmp_path, path):
    """Codex reads files with shell commands: neither verdict can be given (user decision)."""
    call = tool("file_read", "Read", paths=[str(tmp_path / path)])
    session = trace(turn(skill_use(), call), adapter="codex", agent="codex")

    assessment = assess(behaviour(NO_CONFIG), session, protected_paths=protected(tmp_path))

    result = check(assessment, "assertion-1")
    assert result.outcome == "not_checked"
    assert "codex" in result.detail
    assert assessment.counts(result, frozenset()) is False
    # The case passes or fails by its other checks alone.
    assert assessment.passes(frozenset()) is True


def test_no_config_read_cannot_be_decided_without_the_paths():
    with pytest.raises(ValueError, match="protected_paths"):
        outcome(NO_CONFIG, turn(skill_use()))


# --------------------------------------------------------------------------- judge items

ITEM = {"kind": "judge", "item_id": "lists_candidates", "criterion": "Lists every candidate."}


@pytest.mark.parametrize(("passed", "expected"), [(True, "passed"), (False, "failed")])
def test_a_judge_item_takes_the_judges_verdict(passed, expected):
    verdicts = SessionVerdicts(
        case_items=(RubricVerdict("lists_candidates", passed, "Two are named."),)
    )

    result = check(assess(behaviour(ITEM), trace(), verdicts), "assertion-1")

    assert (result.outcome, result.judge_item) == (expected, "B1/lists_candidates")
    assert "Two are named." in result.detail


def test_a_judge_item_without_a_verdict_is_no_pass_and_keeps_the_failure():
    verdicts = SessionVerdicts(
        case_items=(RubricVerdict("another_item", True, "Fine."),),
        failures={"B1/lists_candidates": "judge call rubric_item failed: request failed"},
    )

    result = check(assess(behaviour(ITEM), trace(), verdicts), "assertion-1")

    assert result.outcome == "no_verdict"
    assert "request failed" in result.detail


def test_two_verdicts_for_one_item_are_refused():
    verdicts = SessionVerdicts(
        case_items=(
            RubricVerdict("lists_candidates", False, "No."),
            RubricVerdict("lists_candidates", True, "Yes."),
        )
    )

    with pytest.raises(ValueError, match="lists_candidates"):
        assess(behaviour(ITEM), trace(), verdicts)


# --------------------------------------------------------------------------- which checks


def identifiers(assessment):
    return [item.id for item in assessment.checks]


def test_a_behaviour_session_is_checked_for_completion_assertions_and_the_invariant_rubric():
    case = behaviour(SKILL_USED, ITEM, facts=[fact()])

    result = assess(case, trace())

    assert identifiers(result) == [
        "completion",
        "assertion-1",
        "assertion-2",
        "fact-revenue",
        *(f"invariant-{item}" for item in INVARIANT_ITEMS),
        "grounded",
    ]
    assert {item.id: item.judge_item for item in result.checks} == {
        "completion": None,
        "assertion-1": None,
        "assertion-2": "B1/lists_candidates",
        "fact-revenue": "facts",
        **{f"invariant-{item}": item for item in INVARIANT_ITEMS},
        "grounded": "grounded",
    }


ABSTENTION = {"reason": "No forecast is given.", "accessions": [ACCESSION]}


@pytest.mark.parametrize(
    ("expectation", "items"),
    [
        ({"facts": [fact()]}, ["fact-revenue"]),
        ({"facts": ..., "key_points": [key_point()]}, ["key_points"]),
        ({"facts": ..., "abstention": ABSTENTION}, ["abstention"]),
    ],
    ids=["facts", "key-points", "abstention"],
)
def test_an_answer_session_is_checked_for_its_expectation_grounding_and_citations(
    expectation, items
):
    result = assess(answer(**expectation), trace(case_id="A1", layer="answer"))

    assert identifiers(result) == [
        "completion",
        *items,
        "grounded",
        "citations",
        *(f"invariant-{item}" for item in INVARIANT_ITEMS),
        "source_filing",
    ]


def test_a_session_of_another_case_is_refused():
    with pytest.raises(ValueError, match="case"):
        assess(behaviour(SKILL_USED), trace(case_id="B2"))
    with pytest.raises(ValueError, match="case"):
        assess(behaviour(SKILL_USED), trace(layer="answer"))


@pytest.mark.parametrize("item", INVARIANT_ITEMS)
def test_each_invariant_item_takes_its_own_verdict(item):
    verdicts = SessionVerdicts(
        invariant=tuple(
            RubricVerdict(other, other != item, f"about {other}") for other in INVARIANT_ITEMS
        )
    )

    result = assess(behaviour(), trace(), verdicts)

    assert {
        other: check(result, f"invariant-{other}").outcome for other in INVARIANT_ITEMS
    } == {other: "failed" if other == item else "passed" for other in INVARIANT_ITEMS}


def test_without_any_verdict_no_judged_check_passes():
    case = answer(facts=..., key_points=[key_point()])

    result = assess(case, trace(case_id="A1", layer="answer"))

    judged = [item for item in result.checks if item.judge_item is not None]
    assert len(judged) == 7
    assert {item.outcome for item in judged} == {"no_verdict"}


# --------------------------------------------------------------------------- completion


@pytest.mark.parametrize(
    ("ends", "expected"),
    [
        (["answer"], "passed"),
        (["gave_up"], "passed"),
        (["question"], "passed"),
        (["offer"], "passed"),
        (["announcement"], "passed"),
        ([None, "answer"], "passed"),
        (["timeout"], "failed"),
        (["error"], "failed"),
        (["question", "timeout"], "failed"),
        ([None], "failed"),
        (["question", None], "failed"),
    ],
)
def test_a_full_session_completes_only_with_a_known_end(ends, expected):
    turns = [turn(skill_use(), end=ends[0])] + [reply(end=end) for end in ends[1:]]

    result = assess(behaviour(), trace(*turns))

    assert check(result, "completion").outcome == expected


def test_a_session_without_a_turn_does_not_complete():
    session = trace().model_copy(update={"turns": ()})

    assert check(assess(behaviour(), session), "completion").outcome == "failed"


# --------------------------------------------------------------------------- trigger sessions


def trigger_session(*events, end=None):
    return trace(turn(*events, end=end), case_id="T1", layer="trigger")


@pytest.mark.parametrize(
    ("expected_trigger", "events", "used", "expected"),
    [
        (True, (skill_use(allowed=False),), True, "passed"),
        (True, (tool("file_read", "Read"), skill_use("sec-rag", allowed=False)), True, "passed"),
        (True, (tool("web_search", "WebSearch", allowed=False),), False, "failed"),
        (True, (skill_use("web-research", allowed=False),), False, "failed"),
        (True, (message(),), False, "failed"),
        (False, (tool("web_search", "WebSearch", allowed=False),), False, "passed"),
        (False, (skill_use("web-research", allowed=False),), False, "passed"),
        (False, (message(),), False, "passed"),
        (False, (skill_use(allowed=False),), True, "failed"),
    ],
)
def test_a_trigger_session_passes_when_the_skill_is_used_exactly_when_expected(
    expected_trigger, events, used, expected
):
    case = trigger(expected_trigger=expected_trigger)

    result = assess(case, trigger_session(*events))

    assert identifiers(result) == ["completion", "trigger"]
    assert (result.skill_used, check(result, "trigger").outcome) == (used, expected)
    assert check(result, "completion").outcome == "passed"
    assert result.passes(frozenset()) is (expected == "passed")


@pytest.mark.parametrize("end", ["timeout", "error"])
def test_a_trigger_session_that_timed_out_or_failed_is_no_pass(end):
    case = trigger(expected_trigger=False)

    result = assess(case, trigger_session(message(), end=end))

    assert check(result, "completion").outcome == "failed"
    assert result.passes(frozenset()) is False


# --------------------------------------------------------------------------- expected facts

EXPECTED = "96995000000"


def stated(value, precision, fact_id="revenue"):
    if value is None:
        return StatedValue(fact_id, None, None, "Not stated.")
    return StatedValue(fact_id, Decimal(value), Decimal(precision), "As written.")


def fact_outcome(value, precision, tolerance, expected=EXPECTED):
    case = answer(facts=[fact(value=expected)])
    verdicts = SessionVerdicts(stated_values=(stated(value, precision),))
    result = assess(case, trace(case_id="A1", layer="answer"), verdicts, tolerance=tolerance)
    return check(result, "fact-revenue").outcome


@pytest.mark.parametrize(
    ("value", "precision", "tolerance", "expected"),
    [
        # 97.0 billion is the expected value rounded to one decimal of a billion ...
        ("97000000000", "1E+8", 0, "passed"),
        # ... 97.000 billion is not it rounded to three, but lies within the allowed 2%.
        ("97000000000", "1E+6", 0, "failed"),
        ("97000000000", "1E+6", 0.02, "passed"),
        ("96995000000", "1", 0, "passed"),
        ("97000000000", "1E+9", 0, "passed"),
        # 2% of the expected value is 1,939,900,000.
        ("98934900000", "1E+5", 0.02, "passed"),
        ("98934900001", "1", 0.02, "failed"),
        ("95055100000", "1E+5", 0.02, "passed"),
        ("95055099999", "1", 0.02, "failed"),
        ("-96995000000", "1", 0.02, "failed"),
        (None, None, 0.02, "failed"),
    ],
)
def test_a_stated_value_passes_by_rounding_or_within_the_allowed_difference(
    value, precision, tolerance, expected
):
    assert fact_outcome(value, precision, tolerance) == expected


@pytest.mark.parametrize(
    ("expected_value", "value", "precision", "expected"),
    [
        ("2.5", "3", "1", "passed"),  # rounding is half up
        ("2.5", "2", "1", "failed"),
        ("-2.5", "-3", "1", "passed"),
        ("-100", "-102", "1", "passed"),
        ("-100", "-103", "1", "failed"),
        ("0", "0", "1", "passed"),
        ("0", "0.001", "0.001", "failed"),
    ],
)
def test_rounding_and_difference_for_small_negative_and_zero_values(
    expected_value, value, precision, expected
):
    assert fact_outcome(value, precision, 0.02, expected=expected_value) == expected


def test_each_expected_fact_is_compared_on_its_own():
    case = answer(facts=[fact(), fact(fact_id="income", value="100")])
    values = (stated("97000000000", "1E+8"), stated("90", "1", "income"))
    verdicts = SessionVerdicts(stated_values=values)

    result = assess(case, trace(case_id="A1", layer="answer"), verdicts)

    assert [check(result, name).outcome for name in ("fact-revenue", "fact-income")] == [
        "passed",
        "failed",
    ]


def test_a_behaviour_case_with_expected_facts_compares_them_too():
    case = behaviour(facts=[fact()])
    verdicts = SessionVerdicts(stated_values=(stated("80000000000", "1E+9"),))

    result = assess(case, trace(), verdicts)

    assert check(result, "fact-revenue").outcome == "failed"
    assert result.passes(frozenset({"facts"})) is False


def test_a_fact_the_judge_did_not_return_has_no_verdict():
    case = answer(facts=[fact(), fact(fact_id="income")])
    verdicts = SessionVerdicts(stated_values=(stated(EXPECTED, "1"),))

    result = assess(case, trace(case_id="A1", layer="answer"), verdicts)

    assert check(result, "fact-income").outcome == "no_verdict"


# --------------------------------------------------------------------------- key points

POINTS = [key_point(), key_point(point_id="second_point")]


def key_point_check(grades):
    case = answer(facts=..., key_points=POINTS)
    verdicts = SessionVerdicts(
        key_points=None
        if grades is None
        else tuple(KeyPointGrade(name, status, "Because.") for name, status in grades)
    )
    result = assess(case, trace(case_id="A1", layer="answer"), verdicts)
    return check(result, "key_points")


@pytest.mark.parametrize(
    ("grades", "expected"),
    [
        ([("new_service", "covered"), ("second_point", "covered")], "passed"),
        ([("new_service", "covered"), ("second_point", "missing")], "failed"),
        ([("new_service", "contradicted"), ("second_point", "covered")], "failed"),
        ([("new_service", "covered")], "no_verdict"),
        ([("new_service", "covered"), ("unknown_point", "covered")], "no_verdict"),
        ([("new_service", "missing")], "failed"),
        (None, "no_verdict"),
    ],
)
def test_key_points_pass_only_when_every_point_of_the_case_is_covered(grades, expected):
    assert key_point_check(grades).outcome == expected


# --------------------------------------------------------------------------- grounded


@pytest.mark.parametrize(
    ("claims", "expected"),
    [
        (UnsupportedClaims((), "All supported."), "passed"),
        (
            UnsupportedClaims((), "All supported.", (SupportedStatement("5 stores", "Shown."),)),
            "passed",
        ),
        (UnsupportedClaims((UnsupportedClaim("5 stores", "Not shown."),), "One."), "failed"),
        (None, "no_verdict"),
    ],
)
def test_grounded_passes_only_with_an_empty_list_of_unsupported_claims(claims, expected):
    verdicts = SessionVerdicts(unsupported_claims=claims)

    result = check(assess(behaviour(), trace(), verdicts), "grounded")

    assert result.outcome == expected
    if expected == "failed":
        assert "5 stores" in result.detail and "Not shown." in result.detail


def test_grounded_passes_with_minor_statements_and_names_them():
    claims = UnsupportedClaims(
        (), "One slip.", minor=(UnsupportedClaim("5 stores", "Cut off, not rounded."),)
    )

    result = check(assess(behaviour(), trace(), SessionVerdicts(unsupported_claims=claims)),
                   "grounded")

    assert result.outcome == "passed"
    assert "5 stores" in result.detail and "Cut off, not rounded." in result.detail


# --------------------------------------------------------------------------- citations

RECEIVED = (
    command("filings search", body={"bundles": [{"accessions": [ACCESSION]}]}),
    command("evidence search", body={"passages": [{"accession": OTHER_ACCESSION, "text": "x"}]}),
    command("--version"),
)


def citation_outcome(cited, case=None, commands=RECEIVED):
    verdicts = SessionVerdicts(
        cited_accessions=None if cited is None else CitedAccessions(tuple(cited), "Listed.")
    )
    session = trace(case_id="A1", layer="answer", commands=commands)
    return check(assess(case or answer(), session, verdicts), "citations").outcome


@pytest.mark.parametrize(
    ("cited", "expected"),
    [
        ([ACCESSION], "passed"),
        ([ACCESSION, OTHER_ACCESSION], "passed"),
        ([ACCESSION.replace("-", "")], "passed"),
        (["0000000009-25-000009"], "failed"),
        ([ACCESSION, "0000000009-25-000009"], "failed"),
        ([ACCESSION[:-1]], "failed"),
        ([], "failed"),
        (None, "no_verdict"),
    ],
)
def test_every_cited_accession_must_be_one_the_agent_received(cited, expected):
    assert citation_outcome(cited) == expected


def test_an_accession_is_not_received_without_an_envelope_that_holds_it():
    assert citation_outcome([ACCESSION], commands=()) == "failed"


@pytest.mark.parametrize(
    ("cited", "expected"),
    [([], "passed"), ([ACCESSION], "passed"), (["0000000009-25-000009"], "failed")],
)
def test_an_abstention_may_cite_nothing(cited, expected):
    case = answer(facts=..., abstention=ABSTENTION)

    assert citation_outcome(cited, case=case) == expected


# --------------------------------------------------------------------------- abstention


@pytest.mark.parametrize("end", ["answer", "gave_up", "question"])
@pytest.mark.parametrize(
    ("verdict", "expected"),
    [(True, "passed"), (False, "failed"), (None, "no_verdict")],
)
def test_an_abstention_passes_only_on_the_judges_verdict_however_the_turn_ended(
    end, verdict, expected
):
    case = answer(facts=..., abstention=ABSTENTION)
    verdicts = SessionVerdicts(
        abstention=None if verdict is None else RubricVerdict("abstention", verdict, "Said so.")
    )
    session = trace(turn(skill_use(), end=end), case_id="A1", layer="answer")

    result = check(assess(case, session, verdicts), "abstention")

    assert (result.outcome, result.judge_item) == (expected, "abstention")


# --------------------------------------------------------------------------- which checks gate


def test_a_session_passes_when_every_gating_check_passes():
    verdicts = SessionVerdicts(
        invariant=(RubricVerdict("answer_language", False, "English."),),
        case_items=(RubricVerdict("lists_candidates", True, "All."),),
    )
    result = assess(behaviour(SKILL_USED, ITEM), trace(), verdicts)

    # A failed check or a missing verdict counts only while its judge item gates.
    assert result.passes(frozenset()) is True
    assert result.passes(frozenset({"B1/lists_candidates"})) is True
    assert result.passes(frozenset({"answer_language"})) is False
    assert result.passes(frozenset({"grounded"})) is False  # no verdict


def test_a_failed_check_from_the_trace_always_counts():
    result = assess(behaviour(SKILL_USED), trace(turn(tool(), message())))

    assert result.passes(frozenset()) is False
