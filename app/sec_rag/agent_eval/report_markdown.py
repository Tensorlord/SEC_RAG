"""``report.md``: the report data of a run as one readable document.

The order is fixed: the gate result, the failing cases, the known gaps,
the metrics and the deltas against a baseline; the remaining details follow. The input is the
data of ``report.json``, already redacted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import Any

PARAGRAPH = "\n\n"
Data = Mapping[str, Any]
# A case of the report data together with the agent configuration it belongs to.
AgentCase = tuple[str, Data]


def render_markdown(report: Data) -> str:
    cases = [
        (configuration["agent"], case)
        for configuration in report["configurations"]
        for case in configuration["cases"]
    ]
    parts = [
        f"# Agent evaluation: run {report['run_id']}",
        _headline(report),
        _failing(report, cases),
        _known_gaps(cases),
        _metrics(report),
    ]
    if report["baseline"] is not None:
        parts.append(_deltas(report["baseline"]))
    parts += [
        _other_failing(cases),
        _not_graded(cases),
        _needs_review(cases, report["run_id"]),
        _not_finished(cases),
        _not_checked(cases),
        _judge_items(report),
        _unapproved(report),
        _tokens(report),
        _performance(report),
        _time(report),
        _subscription(report),
        _run(report),
        _section("Notes", _bullets(report["notes"])),
    ]
    return "\n\n".join(part for part in parts if part) + "\n"


def _headline(report: Data) -> str:
    # An incomplete run has no gate result, and no word of it may read as one.
    headline = {
        "passed": "**Gate: PASSED (exit 0)**",
        "failed": "**Gate: FAILED (exit 1)**",
        "incomplete": "**INCOMPLETE (exit 2): the run could not finish or could not decide, "
        "so there is no gate result.**",
    }[report["status"]]
    parts = [headline]
    for title, name in (("Incomplete because", "incomplete_reasons"), ("Warnings", "warnings")):
        if report[name]:
            parts.append(f"{title}:\n\n" + "\n".join(_bullets(report[name])))
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- cases


def _failing(report: Data, cases: Sequence[AgentCase]) -> str:
    lines = list(_case_lines(cases, lambda case: case["fails_gate"]))
    for configuration in report["configurations"]:
        for metric in configuration["metrics"]:
            if configuration["gating"] and metric["met"] is False:
                lines.append(
                    f"- `{configuration['agent']}` metric {metric['name']}: "
                    f"{_share(metric)}, required {_bound(metric)}"
                )
    return _section("Failing cases", lines)


def _known_gaps(cases: Sequence[AgentCase]) -> str:
    lines = []
    for agent, case in cases:
        if case["known_gap"] is None:
            continue
        verdict = ""
        if case["passes_every_run"]:
            unmet = ", ".join(case["reported_only_not_passed"])
            verdict = (
                f": passes the checks that count; reported-only checks without a pass: {unmet}"
                if unmet
                else ": passes; make it gating"
            )
        lines.append(
            f"- `{agent}` {case['layer']} `{case['case_id']}` (waits for "
            f"{case['known_gap']}): {case['passed_runs']} of {case['runs_planned']} sessions "
            f"passed{verdict}"
        )
        lines += _session_lines(case)
    return _section("Known gaps", lines)


def _other_failing(cases: Sequence[AgentCase]) -> str:
    lines = _case_lines(
        cases,
        lambda case: case["outcome"] == "failed"
        and not case["fails_gate"]
        and case["known_gap"] is None,
    )
    return _section("Other failing cases (they do not change the exit code)", list(lines))


def _not_finished(cases: Sequence[AgentCase]) -> str:
    lines = list(_case_lines(cases, lambda case: case["outcome"] == "not_finished"))
    return _section("Not finished", lines) if lines else ""


def _needs_review(cases: Sequence[AgentCase], run_id: str) -> str:
    lines = []
    for agent, case in cases:
        waiting = [
            session["run_index"]
            for session in case["sessions"]
            if any(check["outcome"] == "needs_review" for check in session["checks"])
        ]
        if waiting:
            runs = ", ".join(str(number) for number in waiting)
            lines.append(
                f"- `{agent}` {case['layer']} `{case['case_id']}`: the answer of run {runs} "
                "states a value from another source; it passes only when the user verifies it"
            )
    if not lines:
        return ""
    lines.append(
        f"Read the answers with `review-outcomes {run_id}` and record the user's verdict "
        "with its --verified and --rejected options."
    )
    return _section("Waiting for the user's verdict (never counted as passed)", lines)


def _not_graded(cases: Sequence[AgentCase]) -> str:
    lines = []
    for agent, case in cases:
        if case["outcome"] != "not_graded":
            continue
        lines.append(
            f"- `{agent}` {case['layer']} `{case['case_id']}`: not graded, because these "
            f"judge items are not calibrated: {', '.join(case['uncalibrated_items'])}; "
            f"{case['runs_done']} of {case['runs_planned']} sessions have a trace"
        )
        lines += _session_lines(case)
    return _section("Not graded (never counted as passed)", lines) if lines else ""


def _not_checked(cases: Sequence[AgentCase]) -> str:
    lines: dict[tuple[str, str, str], str] = {}  # once, whatever the number of sessions
    for agent, case in cases:
        for session in case["sessions"]:
            for check in session["checks"]:
                if check["outcome"] == "not_checked":
                    lines[agent, case["case_id"], check["id"]] = (
                        f"- `{agent}` {case['layer']} `{case['case_id']}`: {check['id']} "
                        f"({_line(check['description'])}): {_line(check['detail'])}"
                    )
    if not lines:
        return ""
    return _section("Not checked (neither passed nor failed)", list(lines.values()))


def _case_lines(cases: Sequence[AgentCase], chosen: Callable[[Data], bool]) -> Iterator[str]:
    for agent, case in cases:
        if chosen(case):
            unfinished = case["runs_planned"] - case["runs_done"]
            yield (
                f"- `{agent}` {case['layer']} `{case['case_id']}`: {case['passed_runs']} of "
                f"{case['runs_planned']} sessions passed, {case['required_passes']} required"
                + (f", {unfinished} without a result" if unfinished else "")
            )
            yield from _session_lines(case)


def _session_lines(case: Data) -> Iterator[str]:
    """What did not pass in the sessions of a case."""
    for session in case["sessions"]:
        for check in session["checks"]:
            # What was not checked has a section of its own.
            if check["outcome"] not in ("passed", "not_checked"):
                counted = "" if check["counts"] else " (reported only)"
                yield (
                    f"  - run {session['run_index']}: {check['id']}{counted}, "
                    f"{_line(check['description'])}: {check['outcome']}: {_line(check['detail'])}"
                )


# --------------------------------------------------------------------------- numbers


def _metrics(report: Data) -> str:
    summary, metrics = [], []
    for configuration in report["configurations"]:
        agent = configuration["agent"] + ("" if configuration["gating"] else " (not gating)")
        for layer in report["run"]["layers"]:
            cases = [case for case in configuration["cases"] if case["layer"] == layer]
            gating = [case for case in cases if case["gating"]]
            summary.append((agent, layer, _passed(cases), _passed(gating)))
        for metric in configuration["metrics"]:
            met = {True: "yes", False: "no", None: "not decided"}[metric["met"]]
            metrics.append(
                (agent, metric["layer"], metric["name"], _share(metric), _bound(metric), met)
            )
    parts = [_table(("Configuration", "Layer", "Cases passed", "Gating cases passed"), summary)]
    if metrics:
        header = ("Configuration", "Layer", "Metric", "Value", "Required", "Meets it")
        parts.append(_table(header, metrics))
    return _section("Metrics", parts, separator="\n\n")


def _passed(cases: Sequence[Data]) -> str:
    return f"{sum(case['outcome'] == 'passed' for case in cases)} of {len(cases)}"


def _share(metric: Data) -> str:
    return f"{_number(metric['value'])} ({metric['numerator']} of {metric['denominator']})"


def _bound(metric: Data) -> str:
    return f"{metric['bound'].replace('_', ' ')} {metric['threshold']}"


def _deltas(baseline: Data) -> str:
    parts = []
    if baseline["status"] == "incomplete":
        parts.append("The baseline run was incomplete.")
    changed = [
        (
            item["agent"],
            f"`{item['case_id']}`",
            "not in the baseline" if item["before"] is None else _state(item["before"]),
            _state(item["now"]),
        )
        for item in baseline["cases"]
        if item["changed"]
    ]
    if changed:
        parts.append(_table(("Configuration", "Case", "Baseline", "Now"), changed))
    else:
        parts.append("No case changed.")
    values = [
        (item["agent"], item["name"], *_numbers(item)) for item in baseline["metrics"]
    ] + [
        (item["agent"], f"{item['layer']} median {item['measure']}", *_numbers(item))
        for item in baseline["performance"]
    ]
    if values:
        parts.append(_table(("Configuration", "Measure", "Baseline", "Now", "Change"), values))
    return _section(f"Deltas against baseline {baseline['run_id']}", parts, separator="\n\n")


def _state(case: Data) -> str:
    return f"{case['outcome']} {case['passed_runs']}/{case['runs_done']}"


def _numbers(item: Data) -> tuple[str, str, str]:
    return _number(item["before"]), _number(item["now"]), _number(item["change"])


def _tokens(report: Data) -> str:
    names = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
    rows = [
        (
            configuration["agent"],
            layer,
            *(_count(measured["tokens"][name]) for name in names),
        )
        for configuration in report["configurations"]
        for layer, measured in configuration["performance"].items()
    ]
    if not rows:
        return ""
    header = (
        "Configuration",
        "Layer",
        "Input (total)",
        "of it cache read",
        "of it cache write",
        "Output",
    )
    note = "Reported only. Sums over the sessions; n/a where the agent reported no number."
    return _section("Tokens", [note, _table(header, rows)], separator="\n\n")


def _count(value: int | None) -> str:
    return "n/a" if value is None else str(value)


def _performance(report: Data) -> str:
    sessions, commands = [], []
    for configuration in report["configurations"]:
        agent = configuration["agent"]
        for layer, measured in configuration["performance"].items():
            sessions.append(
                (
                    agent,
                    layer,
                    measured["sessions"],
                    _spread(measured["wall_time_seconds"]),
                    _spread(measured["turns"]),
                )
            )
            for name, command in measured["commands"].items():
                commands.append(
                    (
                        agent,
                        layer,
                        name,
                        command["calls"],
                        command["unfinished"],
                        _spread(command["per_session"]),
                        _spread(command["wall_time_seconds"]),
                    )
                )
    parts = ["Reported only. Each pair is the median / the 90th percentile; times in seconds."]
    if sessions:
        header = ("Configuration", "Layer", "Sessions", "Session time", "Turns")
        parts.append(_table(header, sessions))
    if commands:
        header = (
            "Configuration",
            "Layer",
            "Command",
            "Calls",
            "Unfinished",
            "Calls per session",
            "Call time",
        )
        parts.append(_table(header, commands))
    return _section("Performance", parts, separator="\n\n")


def _time(report: Data) -> str:
    """How long each layer and each configuration took, from what the runner measured."""
    layers = [
        (
            layer["layer"],
            layer["sessions"],
            _seconds(layer["wall_time_seconds"]),
            _seconds(layer["setup_seconds"]) if layer["layer"] == "answer" else "none",
            _finished(layer["finished"]),
        )
        for layer in report["layers"]
    ]
    configurations = [
        (
            configuration["agent"],
            layer,
            measured["sessions"],
            _seconds(measured["time"]["session_seconds"]),
            _seconds(measured["time"]["grading_seconds"]),
            _seconds(measured["time"]["total_seconds"]),
        )
        for configuration in report["configurations"]
        for layer, measured in configuration["performance"].items()
    ]
    parts = [
        "Reported only. Seconds. A layer's wall time is the time from its start to its end "
        "(sessions of every configuration, grading, and for the answer layer the start of the "
        "local stack with its filings). Session time is the agent's own time, including the "
        "judge's classification of how its turns ended; grading is the judge's grading after the "
        "session. n/a: not recorded."
    ]
    if layers:
        header = ("Layer", "Sessions", "Wall time", "Of it stack start", "Finished")
        parts.append(_table(header, layers))
    if configurations:
        header = (
            "Configuration",
            "Layer",
            "Sessions",
            "Session time (sum)",
            "Grading (sum)",
            "Total (sum)",
        )
        parts.append(_table(header, configurations))
    parts.append(
        f"The whole run, from its start to the end of its sessions: "
        f"{_seconds(_run_seconds(report))}."
    )
    return _section("Time per layer and configuration", parts, separator=PARAGRAPH)


def _run_seconds(report: Data) -> float | None:
    run = report["run"]
    try:
        return (
            datetime.fromisoformat(run["ended_at"]) - datetime.fromisoformat(run["started_at"])
        ).total_seconds()
    except (TypeError, ValueError):
        return None


def _seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{round(value, 1):g}"


def _finished(finished: bool | None) -> str:
    return {True: "yes", False: "no, a fault ended it", None: "n/a"}[finished]


def _subscription(report: Data) -> str:
    """The utilization of the subscription's windows that the sessions' events reported."""
    rows = []
    for layer in report["layers"]:
        rows += _window_rows(f"layer {layer['layer']}", layer["subscription"])
    for configuration in report["configurations"]:
        for layer, measured in configuration["performance"].items():
            scope = f"{configuration['agent']} {layer}"
            rows += _window_rows(scope, measured["subscription"])
    parts = [
        "Reported only, never a gate. Utilization is what the agent's rate-limit events said of "
        "the account's window: the first reading of the earliest session and the last reading "
        "of the latest one. The account's other work moves it too, and the sessions of "
        "other configurations that ran in between count in a configuration's row. A value shown "
        "as n/a was not in the events; Codex reports none."
    ]
    if rows:
        header = ("Scope", "Window", "Start", "End", "Change", "Sessions with a reading", "Resets at")
        parts.append(_table(header, rows))
    else:
        parts.append("No session recorded a window.")
    return _section("Subscription window utilization", parts, separator=PARAGRAPH)


def _window_rows(scope: str, windows: Sequence[Data]) -> list[tuple[str, ...]]:
    rows = []
    for window in windows:
        start, end = window["start"], window["end"]
        resets = end["resets_at"] or "n/a"
        if window["reset_in_between"]:
            resets = f"{start['resets_at']} then {end['resets_at']}: the window reset"
        rows.append(
            (
                scope,
                window["window"],
                _percent(start["utilization"]),
                _percent(end["utilization"]),
                "n/a" if window["change"] is None else f"{_number(window['change'] * 100)} points",
                f"{window['sessions_with_reading']} of {window['sessions']}",
                resets,
            )
        )
    return rows


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{_number(value * 100)} %"


def _spread(spread: Data | None) -> str:
    if spread is None:
        return "n/a"
    return f"{_number(spread['median'])} / {_number(spread['p90'])}"


# --------------------------------------------------------------------------- the run


def _judge_items(report: Data) -> str:
    run = report["run"]
    judge = run["judge"]
    return _section(
        "Judge items",
        [
            f"- Judge model {judge['model']} ({judge['provider']}"
            + (f", effort {judge['effort']}" if judge.get("effort") else "")
            + f"): {judge['failures']} of {judge['calls']} calls failed.",
            f"- Judge tokens: {_count(judge['input_tokens'])} input, "
            f"{_count(judge.get('cache_creation_input_tokens'))} written to the cache, "
            f"{_count(judge.get('cache_read_input_tokens'))} read from the cache, "
            f"{_count(judge['output_tokens'])} output"
            + (
                f"; {judge['unmetered_responses']} responses reported none"
                if judge["unmetered_responses"]
                else ""
            ),
            f"- Judge cost: {_cost(judge)}",
            f"- Gating (calibrated): {', '.join(run['gating_judge_items']) or 'none'}",
            f"- Reported only: {', '.join(run['reported_only_judge_items']) or 'none'}",
        ],
    )


def _cost(judge: Data) -> str:
    if judge["cost_usd"] is None:
        reason = "no price configured" if judge["price"] is None else "no tokens reported"
        if judge["calls"] == 0:
            reason = "the judge made no call"
        return f"n/a ({reason})"
    price = judge["price"]
    note = ", of the responses that reported tokens" if judge["unmetered_responses"] else ""
    basis = (
        " at API prices (the subscription bills nothing)"
        if judge.get("cost_basis") == "api_equivalent"
        else ""
    )
    return (
        f"{judge['cost_usd']:.4f} USD{basis}, per million tokens "
        f"{price['input_usd_per_million_tokens']:g} (input), "
        f"{price['cache_write_5m_usd_per_million_tokens']:g} and "
        f"{price['cache_write_1h_usd_per_million_tokens']:g} (cache writes of 5 minutes and "
        f"1 hour), {price['cache_read_usd_per_million_tokens']:g} (cache reads) and "
        f"{price['output_usd_per_million_tokens']:g} (output) USD{note}"
    )


def _unapproved(report: Data) -> str:
    return _section(
        "Cases without an approval of their current content (they do not gate)",
        [
            f"- `{case['case_id']}` ({case['layer']}): {case['approval_state']}"
            for case in report["unapproved_cases"]
        ],
    )


def _run(report: Data) -> str:
    run = report["run"]
    uncommitted = {True: "yes", False: "no", None: "unknown"}[run["uncommitted_changes"]]
    shown = {
        "Started": run["started_at"],
        "Ended": run["ended_at"],
        "Git commit": run["git_commit"] or "unknown",
        "Uncommitted changes": uncommitted,
        "Client version": run["client_version"] or "unknown",
        "Plugin version": run["plugin_version"] or "unknown",
        "Plugin directory": run["plugin_directory"],
        "Profile": f"{run['profile']}, {run['runs']} runs per case, "
        f"{run['required_passes']} passing runs required",
    }
    if run.get("index") is not None:
        shown["Index at the start of the answer layer"] = run["index"]
    return _section("Run", [f"- {name}: {value}" for name, value in shown.items()])


# --------------------------------------------------------------------------- Markdown


def _section(title: str, lines: Iterable[str], separator: str = "\n") -> str:
    return f"## {title}\n\n" + (separator.join(lines) or "None.")


def _bullets(texts: Iterable[str]) -> list[str]:
    return [f"- {_line(text)}" for text in texts]


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(
        "| " + " | ".join(_line(cell).replace("|", "\\|") for cell in row) + " |" for row in lines
    )


def _line(text: Any) -> str:
    """``text`` on one line: a reason of the judge may hold line breaks."""
    return " ".join(str(text).split())


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{round(value, 3):g}"
