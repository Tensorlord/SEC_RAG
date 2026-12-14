"""``comparison.md``: the data of ``comparison.json`` as one readable document.

The arms come side by side; warm and cold are separate arms and never share a figure. The
indexing before the sessions of a warm index is the run's cost, shown apart from the figures
per session. The pass share counts the deterministic checks and the judge items that gate; the
judge's verdicts on uncalibrated items are shown apart. On a cold index the first session of
each filing is shown apart from the others.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

Data = Mapping[str, Any]


def render_comparison(data: Data) -> str:
    arms = data["arms"]
    parts = [
        "# Comparison of the arms",
        (
            "Descriptive: no threshold and no exit code. Only approved answer cases count. A "
            "session passes when every check that counts passed: the deterministic checks and "
            "the checks on judge items that gate in the run (calibrated). The judge's verdicts "
            "on uncalibrated items are not in the pass share; they are shown apart, marked "
            "uncalibrated. needs_review is no pass. Costs are what the APIs would have billed "
            "(the agents run on the subscription); n/a is unknown, never an estimate."
        ),
        _runs(data),
        _section("Arms", [_arms(arms)] if arms else []),
        _uncalibrated(arms),
        _section("Cost in US dollars", [_costs(arms)] if arms else []),
        _cold(arms),
        _section("Tokens", [_tokens(arms)] if arms else []),
        _checks(arms),
        _cases(arms),
        _setup(arms),
        _verdicts(data),
        _excluded(data),
        _prices(data),
    ]
    return "\n\n".join(part for part in parts if part) + "\n"


def _runs(data: Data) -> str:
    lines = []
    for run in data["runs"]:
        index = f", index {run['index']}" if run["index"] else ""
        lines.append(
            f"- `{run['run_id']}`: profile {run['profile']}{index}, {run['status']}, "
            f"commit {run['git_commit'] or 'unknown'}; judge {run['judge_model']} calibrated for: "
            f"{', '.join(run['calibrated_judge_items']) or 'no item'}"
        )
        lines += [f"  - incomplete: {_line(reason)}" for reason in run["incomplete_reasons"]]
    return _section("Runs", lines)


def _arms(arms: Sequence[Data]) -> str:
    return _table(
        ["Arm", "Sessions", "Passed", "Pass share", "needs_review", "Wall time p50 / p95 (s)",
         "Turns p50 / p95", "Tool calls", "Without a tool call", "Web searches / fetches",
         "Billed searches", "sec-rag commands", "Uncalibrated items (not counted)"],
        [
            [
                arm["arm"], arm["sessions"], arm["passed_sessions"], _number(arm["pass_share"]),
                arm["needs_review"], _spread(arm["wall_time_seconds"]), _spread(arm["turns"]),
                arm["tool_calls"], arm["sessions_without_tool_call"],
                f"{arm['web_searches']} / {arm['web_fetches']}",
                _number(arm["web_search_requests"]), arm["sec_rag_commands"],
                _items(arm["uncalibrated"]),
            ]
            for arm in arms
        ],
    )


def _uncalibrated(arms: Sequence[Data]) -> str:
    rows = [
        [arm["arm"], name, ", ".join(figures["uncalibrated"]["items"]),
         figures["uncalibrated"]["passed_sessions"],
         _number(figures["uncalibrated"]["pass_share"])]
        for arm in arms
        for name, figures in (("all", arm), *((case["case_id"], case) for case in arm["cases"]))
        if figures["uncalibrated"] is not None
    ]
    if not rows:
        return ""
    return _section(
        "Uncalibrated: with the judge's verdicts on uncalibrated items (not in the pass share)",
        [_table(["Arm", "Case", "Uncalibrated items", "Passed", "Pass share"], rows)],
    )


def _cold(arms: Sequence[Data]) -> str:
    cold = [arm for arm in arms if arm["cold_sessions"] is not None]
    if not cold:
        return ""
    rows, lines = [], []
    for arm in cold:
        parts = (("first session per filing", arm["cold_sessions"]["first_per_filing"]),
                 ("later sessions", arm["cold_sessions"]["later"]))
        if any(part is None for _, part in parts):
            lines.append(f"- {arm['arm']}: not known, the run's report names no filings of its "
                         "cases")
            continue
        for name, part in parts:
            rows.append([
                arm["arm"], name, part["sessions"], _spread(part["wall_time_seconds"]),
                _number(part["index_jobs"]),
                *(_number(part["cost_usd"][kind]) for kind in
                  ("agent", "web_search", "pipeline", "total", "per_session")),
            ])
            if part["unknown_costs"]:
                lines.append(f"- {arm['arm']}, {name}: unknown because "
                             f"{'; '.join(part['unknown_costs'])}")
    blocks = []
    if rows:
        blocks.append(_table(
            ["Arm", "Sessions of", "Sessions", "Wall time p50 / p95 (s)", "Index jobs", "Agent",
             "Web searches", "Pipeline", "Total", "Per session"],
            rows,
        ))
    if lines:
        blocks.append("\n".join(lines))
    return _section(
        "Cold index: the first session of each filing apart from the later sessions, which "
        "found it indexed (US dollars)",
        ["\n\n".join(blocks)],
    )


def _costs(arms: Sequence[Data]) -> str:
    table = _table(
        ["Arm", "Agent", "Web searches", "Pipeline", "Total", "Per session",
         "Answered", "Per answered question"],
        [
            [
                arm["arm"], *(_number(arm["cost_usd"][name]) for name in
                              ("agent", "web_search", "pipeline", "total", "per_session")),
                arm["answered_sessions"], _number(arm["cost_usd"]["per_answered_question"]),
            ]
            for arm in arms
        ],
    )
    unknown = [
        f"- {arm['arm']}: {'; '.join(arm['unknown_costs'])}" for arm in arms if arm["unknown_costs"]
    ]
    return table + ("\n\nUnknown because:\n\n" + "\n".join(unknown) if unknown else "")


def _tokens(arms: Sequence[Data]) -> str:
    rows = []
    for arm in arms:
        models = arm["tokens"]["by_model"] or {"(not recorded)": arm["tokens"]["total"]}
        for model, counts in models.items():
            rows.append(
                [arm["arm"], model, *(_number(counts[kind]) for kind in (
                    "uncached_input_tokens", "cache_read_tokens", "cache_write_5m_tokens",
                    "cache_write_1h_tokens", "output_tokens"))]
            )
    return _table(
        ["Arm", "Model", "Input (uncached)", "Cache read", "Cache write 5 min",
         "Cache write 1 h", "Output"],
        rows,
    )


def _checks(arms: Sequence[Data]) -> str:
    rows = [
        [
            arm["arm"], check["check"],
            "reported only" if check["reported"] else (
                "uncalibrated" if check["uncalibrated"] else "counts"),
            check["passed"], check["failed"], check["no_verdict"], check["needs_review"],
            check["not_checked"],
        ]
        for arm in arms
        for check in arm["checks"]
    ]
    return _section(
        "Checks per arm",
        [_table(["Arm", "Check", "State", "Passed", "Failed", "No verdict", "needs_review",
                 "Not checked"], rows)] if rows else [],
    )


def _cases(arms: Sequence[Data]) -> str:
    rows = [
        [
            case["case_id"], arm["arm"], case["sessions"], case["passed_sessions"],
            case["needs_review"], _spread(case["wall_time_seconds"]), case["tool_calls"],
            f"{case['web_searches']} / {case['web_fetches']}",
            _number(case["cost_usd"]["per_session"]),
            _items(case["uncalibrated"]),
        ]
        for arm in arms
        for case in arm["cases"]
    ]
    rows.sort(key=lambda row: (row[0], row[1]))
    return _section(
        "Per case",
        [_table(["Case", "Arm", "Sessions", "Passed", "needs_review",
                 "Wall time p50 / p95 (s)", "Tool calls", "Web searches / fetches",
                 "Cost per session", "Uncalibrated items (not counted)"], rows)] if rows else [],
    )


def _setup(arms: Sequence[Data]) -> str:
    lines = [
        f"- {arm['arm']}: {_number(arm['setup']['index_jobs'])} index jobs, pipeline "
        f"{_number(arm['setup']['pipeline_usd'])} USD"
        for arm in arms
        if arm["setup"] is not None
    ]
    if not lines:
        return ""
    return _section(
        "Before the sessions (the run's, not in the figures above)", lines
    )


def _verdicts(data: Data) -> str:
    return _section(
        "Verdicts of the user applied",
        [
            f"- `{item['session']}` of run `{item['run_id']}`: {item['verdict']} on {item['date']}"
            for item in data["verdicts_applied"]
        ],
    )


def _excluded(data: Data) -> str:
    if not data["excluded_cases"]:
        return ""
    return _section(
        "Not approved, so not counted",
        [
            f"- `{item['case_id']}` ({item['arm']}): {item['approval_state']}"
            for item in data["excluded_cases"]
        ],
    )


def _prices(data: Data) -> str:
    agent, pipeline = data["prices"]["agent"], data["prices"]["pipeline"]
    return _section(
        "Prices",
        [
            f"- Agent models (USD per million tokens), read {agent['read_on']} from "
            f"{agent['source']}: {', '.join(agent['models'])}",
            f"- Web search: {agent['usd_per_thousand_web_searches']:g} USD per 1,000",
            f"- Pipeline (prices of pipeline_eval.json), read {pipeline['read_on']}: "
            f"{', '.join(pipeline['models']) or 'no model'}",
            "- A model's usage is a total over the session, so a price that depends on the "
            "length of a request's prompt is taken at the configured tier.",
        ],
    )


# --------------------------------------------------------------------------- Markdown


def _section(title: str, lines: Iterable[str]) -> str:
    return f"## {title}\n\n" + ("\n".join(lines) or "None.")


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(
        "| " + " | ".join(_line(cell).replace("|", "\\|") for cell in row) + " |" for row in lines
    )


def _line(text: Any) -> str:
    return " ".join(str(text).split())


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{round(value, 6):g}"


def _items(uncalibrated: Data | None) -> str:
    return "none" if uncalibrated is None else ", ".join(uncalibrated["items"])


def _spread(spread: Data | None) -> str:
    return "n/a" if spread is None else f"{_number(spread['p50'])} / {_number(spread['p95'])}"
