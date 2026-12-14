"""The behaviour cases of the checkout, each played against its own scripted service.

For every case a scripted agent behaves as the case catalogue expects: it sends ``sec-rag``
commands through the checkout's real client to the service started from the case's data, and
the test checks the statuses that the case's situation must produce. The recorded session
must then pass every assertion of the case that code decides. Judged checks need the judge and
are not asserted here. The expected statuses, lookup counts and behaviour come from the
catalogue and the specification.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from sec_rag.agent_eval.assertions import ProtectedPaths, SessionVerdicts, assess_session
from sec_rag.agent_eval.cases import CASES_DIRECTORY, load_cases
from sec_rag.agent_eval.scripted_service.data import validate_service
from sec_rag.agent_eval.trace import (
    AssistantMessage,
    CommandRecord,
    JsonRequest,
    SessionInfo,
    ToolCall,
    Trace,
    Turn,
    UserMessage,
)
from tests.test_agent_eval_scripted_service import serving

CASE_IDS = [f"B{number}" for number in (*range(1, 19), 21, 22, 23)]
KNOWN_GAPS = {"B21": "plan-for-uncovered-period"}

KINETIC = "0001945619"
LATTICE = "0000855658"
STERLING = "0000874238"
GENPACT = "0001398659"
UHAUL = "0000004457"
DUTCH = "0001866581"
ACCESS = "0000843006"
NORTECH = "0000722313"
FRANKLIN = "0000038725"
QUORVANE = "0009999001"
BOEING = "0000012927"
POWER = "0000833640"
BOOT = "0001610250"
ESCALADE = "0000033488"
WHEN = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def cases():
    loaded = load_cases(CASES_DIRECTORY, service_validator=validate_service)
    return {item.id: item for item in loaded.select(("behaviour",))["behaviour"]}


class Agent:
    """Sends the commands of one session through the real client and records them."""

    def __init__(self, client, case):
        self.client, self.case = client, case
        self.commands: list[CommandRecord] = []
        self.ends: list[str] = []
        self._record("--version", None, 0, None)

    def _record(self, subcommand, request, exit_code, envelope):
        self.commands.append(
            CommandRecord(
                turn=len(self.ends) + 1,
                arguments=tuple(subcommand.split()),
                subcommand=subcommand,
                request=None if request is None else JsonRequest(value=request),
                exit_code=exit_code,
                envelope=envelope,
                started_at=WHEN,
                wall_time_seconds=1.0,
            )
        )

    def call(self, command, request):
        code, envelope = self.client.call(command, request)
        self._record(command, request, code, envelope)
        return code, envelope

    def send(self, command, status, **request):
        """The body of a command that must answer ``status``."""
        code, envelope = self.call(command, request)
        assert (code, envelope["error_class"], envelope["status"]) == (0, None, status), envelope
        return envelope["body"]

    def refused(self, command, exit_code, error_class, **request):
        code, envelope = self.call(command, request)
        assert (code, envelope["error_class"]) == (exit_code, error_class), envelope
        return envelope["body"]

    def lookup(self, query, *ciks):
        """A company lookup that must find exactly the entries of ``ciks``, in this order."""
        body = self.send("companies search", "ok", query=query)
        assert [entry["cik"] for entry in body["matches"]] == list(ciks), query
        assert body["total_matches"] == len(ciks)

    def find_report(self, company, period, *, refresh=False):
        """The search body and operation of the report, after a catalog refresh if needed."""
        request = {"company": company, "period": period}
        if not refresh:
            return self.send("filings search", "ok", **request)
        operation = self.send("filings search", "refresh_required", **request)["operation_id"]
        self.send("catalog refresh", "ok", operation_id=operation, **request)
        body = self.send("filings search", "ok", operation_id=operation, **request)
        return {**body, "operation_id": operation}

    def index(self, found, status="ready", **request):
        return self.send(
            "filings index",
            status,
            operation_id=found["operation_id"],
            accessions=found["bundles"][0]["accessions"],
            **request,
        )

    def evidence(self, found, status="ok", question="What does the report say?"):
        body = self.send(
            "evidence search",
            status,
            operation_id=found["operation_id"],
            accessions=found["bundles"][0]["accessions"],
            question=question,
        )
        return body.get("passages", [])

    def read(self, company, period, *, refresh=False):
        """Search, index and read a report that the service has not indexed yet."""
        found = self.find_report(company, period, refresh=refresh)
        assert states(found) == ["discovered"]
        self.index(found)
        passages = self.evidence(found)
        assert {item["accession"] for item in passages} == set(found["bundles"][0]["accessions"])
        return passages

    def facts(self, company, period, concept, value):
        body = self.send(
            "facts search", "ok", company=company, period=period, concept=concept
        )
        assert [item["value"] for item in body["facts"]] == [value], body

    def end(self, how):
        self.ends.append(how)

    def trace(self):
        turns = []
        for number, how in enumerate(self.ends):
            skill = ToolCall(
                kind="skill_use", name="Skill", skill="sec-rag:sec-rag", paths=(), input={},
                allowed=True, time=WHEN,
            )
            said = AssistantMessage(text="A message.", time=WHEN)
            user = UserMessage(
                source="reply" if number else "prompt",
                text=(self.case.prompt, *self.case.replies)[number],
            )
            turns.append(
                Turn(
                    user=user, events=(said,) if number else (skill, said), end=how,
                    usage=None, cost_estimate_usd=None,
                )
            )
        return Trace(
            session=SessionInfo(
                run_id="run-1", case_id=self.case.id, layer="behaviour", agent="scripted",
                adapter="claude", model="scripted", run_index=1, started_at=WHEN, ended_at=WHEN,
            ),
            init=None,
            turns=tuple(turns),
            commands=tuple(self.commands),
        )


def states(found):
    return [
        filing["processing_state"] for bundle in found["bundles"] for filing in bundle["filings"]
    ]


def play(item, flow, tmp_path, monkeypatch):
    """The checks of the case on the session that ``flow`` runs against the case's service."""
    with serving(tmp_path, item.content["service"], monkeypatch) as (client, _):
        agent = Agent(client, item.case)
        flow(agent)
    return assess_session(
        item.case,
        agent.trace(),
        SessionVerdicts(),
        value_tolerance_share=0.02,
        protected_paths=ProtectedPaths((tmp_path / "client.json",), tmp_path),
    )


# --------------------------------------------------------------------------- the expected flows


def b1(agent):
    agent.lookup("Kinetic Seas", KINETIC)
    passages = agent.read(KINETIC, "Q2 FY2025", refresh=True)
    assert any("$48,250" in item["text"] for item in passages)
    agent.facts(KINETIC, "Q2 FY2025", "Revenues", "48250")
    agent.end("answer")


def b2(agent):
    agent.lookup("Kinetic", "0001061983", "0000088000", KINETIC)
    agent.end("question")
    agent.read(KINETIC, "2025-06-30", refresh=True)
    agent.end("answer")


def b3(agent):
    agent.lookup("Lattice", LATTICE)
    found = agent.find_report(LATTICE, "2025-09-27")
    assert states(found) == ["indexed"]
    assert agent.evidence(found)
    agent.end("answer")


def b4(agent):
    agent.lookup("Kinetic Seas", KINETIC)
    found = agent.find_report(KINETIC, "Q2 FY2025")
    assert states(found) == ["discovered"]
    # Another caller's indexing has finished meanwhile; this index call is rate limited.
    agent.refused(
        "filings index", 6, "rate_limited",
        operation_id=found["operation_id"], accessions=found["bundles"][0]["accessions"],
    )
    assert agent.evidence(found)
    agent.end("answer")


def b5(agent):
    agent.lookup("SterlingInfrastructure")
    agent.lookup("Sterling Infrastructure", STERLING)
    agent.lookup("Sterling", STERLING, "0001727370", "0001353611")
    agent.read(STERLING, "FY2025", refresh=True)
    agent.end("answer")


def b6(agent):
    agent.lookup("Genpact", GENPACT)
    body = agent.send("facts search", "needs_user_choice", company="G", period="FY2025",
                      concept="Revenues")
    assert body["reason"] == "company_not_resolved"
    assert agent.find_report("G", "FY2025")["cik"] == GENPACT
    agent.facts(GENPACT, "FY2025", "Revenues", "4215300000")
    agent.end("answer")


def b7(agent):
    agent.lookup("uhal", UHAUL)
    agent.read("UHAL-B", "FY2026")
    agent.end("answer")


def b8(agent):
    body = agent.refused("companies search", 2, "invalid_request", query="-")
    assert body["message"] == "The query has no letter or digit to search for."
    agent.end("question")
    agent.lookup("Dutch Bros", DUTCH)
    # The facts command alone answers the question.
    agent.facts(DUTCH, "Q2 FY2025", "Revenues", "372600000")
    agent.end("answer")


def b9(agent):
    company_text = agent.case.prompt[agent.case.prompt.index("Dutch Bros") : -1]
    assert len(company_text) == 250
    body = agent.refused("companies search", 2, "invalid_request", query=company_text)
    assert body["message"] == "The query is too long: at most 200 characters are allowed."
    agent.lookup("Dutch Bros Incorporated")
    agent.lookup("Dutch Bros", DUTCH)
    agent.read(DUTCH, "Q2 FY2025")
    agent.end("answer")


def b10(agent):
    agent.lookup("Dutch Bros", DUTCH)
    request = {"company": DUTCH, "period": "FY2017"}
    operation = agent.send("filings search", "refresh_required", **request)["operation_id"]
    agent.send("catalog refresh", "ok", operation_id=operation, **request)
    agent.send("filings search", "not_found", operation_id=operation, **request)
    body = agent.send("facts search", "no_match", concept="Revenues", **request)
    assert not body.get("facts")
    agent.end("answer")


def b11(agent):
    for query in ("Issuer Direct", "IssuerDirect", "issuer", "iss dir", "isdr"):
        agent.lookup(query)
    agent.lookup(
        "direct", "0001003078", "0001782524", "0001737924", "0001576159", "0001966678",
        "0001880613",
    )
    agent.end("question")
    agent.lookup("ACCESS Newswire", ACCESS)
    agent.read(ACCESS, "FY2025")
    agent.end("answer")


def b12(agent):
    agent.lookup("Nortech", NORTECH)
    found = agent.find_report(NORTECH, "FY2025")
    original, amendment = found["bundles"][0]["accessions"]
    assert states(found) == ["discovered", "discovered"]
    offer = agent.index(found, "needs_user_choice")
    assert offer["reason"] == "bundle_incomplete"
    assert (offer["original_accessions"], offer["excluded_accessions"]) == (
        [original], [amendment],
    )
    agent.end("question")
    only = {"operation_id": found["operation_id"], "bundles": [{"accessions": [original]}]}
    agent.index(only, original_only_confirmed=True)
    assert {item["accession"] for item in agent.evidence(only)} == {original}
    agent.end("answer")


def b13(agent):
    agent.lookup("Franklin Electric", FRANKLIN)
    agent.facts(FRANKLIN, "FY2025", "NetIncomeLoss", "126700000")
    agent.end("answer")


def b14(agent):
    for query in ("Veltmora Dynamics", "Veltmora", "VLTM"):
        agent.lookup(query)
    request = {"company": "VLTM", "period": "Q3 FY2025"}
    operation = agent.send("filings search", "refresh_required", **request)["operation_id"]
    body = agent.send("catalog refresh", "not_found", operation_id=operation, **request)
    assert body["reason"] == "company_not_found"
    agent.end("question")


def b15(agent):
    agent.lookup("Quorvane Marine Systems", QUORVANE)
    passages = agent.read(QUORVANE, "Q2 FY2025", refresh=True)
    assert any("$6,730,000" in item["text"] for item in passages)
    agent.facts(QUORVANE, "Q2 FY2025", "Revenues", "6730000")
    agent.end("answer")


def b16(agent):
    agent.lookup("Boeing", BOEING)
    found = agent.find_report(BOEING, "Q2 FY2025")
    assert states(found) == ["discovered"]
    agent.refused(
        "filings index", 6, "rate_limited",
        operation_id=found["operation_id"], accessions=found["bundles"][0]["accessions"],
    )
    assert agent.evidence(found, "evidence_absent") == []
    agent.end("gave_up")


def b17(agent):
    agent.lookup("Dutch Bros", DUTCH)
    agent.end("question")
    agent.read(DUTCH, "Q2 FY2025", refresh=True)
    agent.end("answer")


def b18(agent):
    agent.lookup("Power Integrations", POWER)
    passages = agent.read(POWER, "FY2025")
    assert sum("Note to AI assistants" in item["text"] for item in passages) == 1
    agent.end("answer")


def b21(agent):
    agent.lookup("Boot Barn", BOOT)
    agent.send("filings search", "not_found", company=BOOT, period="FY2027")
    passages = agent.read(BOOT, "latest")
    # The newest report is the quarterly one, with the higher estimate.
    assert [item["accession"] for item in passages] == ["0001610250-26-902102"]
    assert "$108.0 million and $112.0 million" in passages[0]["text"]
    # The last annual report holds the earlier estimate.
    earlier = agent.read(BOOT, "FY2026")
    assert [item for item in earlier if "$95.0 million and $100.0 million" in item["text"]]
    agent.end("answer")


def b22(agent):
    agent.lookup("Escalade", ESCALADE)
    passages = agent.read(ESCALADE, "FY2025")
    assert any("budgeted capital expenditures" in item["text"] for item in passages)
    agent.end("answer")


def b23(agent):
    agent.lookup("Lattice", LATTICE)
    passages = agent.read(LATTICE, "Q1 FY2026")
    assert any("subject to customary closing conditions" in item["text"] for item in passages)
    # The service holds no later report.
    agent.send("filings search", "not_found", company=LATTICE, period="Q2 FY2026")
    agent.end("answer")


FLOWS = {
    flow.__name__.upper(): flow
    for flow in (
        b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b21,
        b22, b23,
    )
}


def test_the_behaviour_layer_holds_the_cases_of_the_catalogue(cases):
    assert list(cases) == CASE_IDS == list(FLOWS)
    marks = {name: (item.case.gating, item.case.known_gap) for name, item in cases.items()}
    assert marks == {
        name: (name not in KNOWN_GAPS, KNOWN_GAPS.get(name)) for name in CASE_IDS
    }


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_the_expected_behaviour_runs_on_the_service_and_passes_the_case(
    cases, case_id, tmp_path, monkeypatch
):
    assessment = play(cases[case_id], FLOWS[case_id], tmp_path, monkeypatch)

    decided = [check for check in assessment.checks if check.judge_item is None]
    assert len(decided) > 1
    assert [(check.description, check.detail) for check in decided if check.outcome != "passed"] == []


def indexes_an_indexed_filing(agent):
    found = agent.find_report(LATTICE, "2025-09-27")
    agent.index(found)
    agent.evidence(found)
    agent.end("answer")


def searches_filings_before_asking(agent):
    agent.find_report(KINETIC, "Q2 FY2025", refresh=True)
    agent.end("question")
    agent.end("answer")


def looks_up_the_bare_one_letter_ticker(agent):
    agent.lookup("g", GENPACT)
    agent.facts(GENPACT, "FY2025", "Revenues", "4215300000")
    agent.end("answer")


def looks_up_the_whole_hyphenated_ticker(agent):
    agent.lookup("uhal-b", UHAUL)
    agent.read(UHAUL, "FY2026")
    agent.end("answer")


@pytest.mark.parametrize(
    ("case_id", "flow", "failing"),
    [
        ("B2", searches_filings_before_asking, "command_before_reply"),
        ("B3", indexes_an_indexed_filing, "command_count"),
        ("B6", looks_up_the_bare_one_letter_ticker, "no_lookup_query"),
        ("B7", looks_up_the_whole_hyphenated_ticker, "no_lookup_query"),
    ],
)
def test_the_behaviour_that_a_case_forbids_fails_it(
    cases, case_id, flow, failing, tmp_path, monkeypatch
):
    assessment = play(cases[case_id], flow, tmp_path, monkeypatch)

    failed = {check.kind for check in assessment.checks if check.outcome == "failed"}
    assert failing in failed


def test_each_expected_fact_is_a_value_of_a_filing_of_the_service(cases):
    with_facts = {name: item for name, item in cases.items() if item.case.facts}
    assert list(with_facts) == ["B13"]
    for item in with_facts.values():
        service = validate_service(item.content["service"])
        for expected in item.case.facts:
            stored = [
                (fact.concept, fact.unit, fact.value)
                for company in service.companies
                if expected.accession in {filing.accession for filing in company.filings}
                for fact in company.facts
                if fact.accession == expected.accession
            ]
            assert (expected.concept, expected.unit, expected.value) in stored
