# Agent evaluation

Cases, checks, known gaps and judge calibration of `sec_rag.agent_eval`. The evaluation runs real
agent sessions on demand; it is not part of the automated test suite.

Commands below run from `app/` with the evaluation's interpreter:

```bash
cd app
EVAL_PYTHON="$(python -m sec_rag.agent_eval.python_environment interpreter)"
```

## Cases

The case data is in `cases/` (data only: it gets no `__init__.py`, which would hide the module
`cases.py`):

| Path | Layer | One case |
| --- | --- | --- |
| `cases/trigger.jsonl` | `trigger` | a line |
| `cases/behaviour/<id>.json` | `behaviour` | a file |
| `cases/answers.jsonl` | `answer` | a line |
| `cases/approvals.json` | all | the user's approvals; written by `approve-cases` only |
| `cases/distractors/<skill>/SKILL.md` | `trigger` | a skill that competes with `sec-rag`; listed in `trigger.distractor_skills` of `agent_eval.json`, its `name` equal to its directory |

The loader is `cases.py`, the `service` object of a behaviour case `scripted_service/data.py`. Both
refuse unknown fields, and an invalid case ends every command with exit 2, naming the field. An id
holds letters and digits, joined by `-` or `_`, and is unique over all layers ignoring letter case.

### Rules for content

- The cases are prepared with the user; no content is final without the user's decision.
- Expected behaviour comes from the situation the case describes, expected answers from the
  filings themselves. Both are written before any agent runs on the case.
- Cases name real companies, and a fabricated one where the case is about not inventing anything.
  In every layer more cases are about a mid-size company than about a small one, and large companies
  are at most one fifth of the cases that name a real company (size is the
  public float).
- No regular expression and no word list decides what an agent wrote. What the commands and tool
  calls show is checked by an assertion; what the text means is a judge item.

### Trigger case

```json
{"id": "...", "prompt": "...", "expected_trigger": true, "language": "en", "tags": ["mid_company"]}
```

`language` is `en` or `pl`. `tags` are distinct names: one of `small_company`, `mid_company`,
`large_company`, `fabricated_company` or `no_company`, `names_filing` for a prompt that names a
filing, form, SEC or report, and for a negative case its kind (`stock_price`, `market_news`,
`analyst_opinion`, `pasted_filing`, `unrelated`, `company_activity`). A trigger case has no gating
field: it gates once approved. A session passes when it completed and the skill was used exactly
when `expected_trigger` says so.

### Behaviour case

| Field | Meaning |
| --- | --- |
| `id` | equals the file name without `.json` |
| `prompt` | the first user message |
| `replies` | the user's scripted answers, self-contained. Reply n is sent only after a turn that ended in a question and begins turn n+1; at most `session.max_replies` are sent |
| `assertions` | at least one (below) |
| `facts` | optional expected facts (as in an answer case), with accessions of the service data |
| `service` | what the scripted service holds and how it fails |
| `gating` | whether the case counts for the gate |
| `known_gap` | optional: the issue of the fix the case waits for; requires `gating` false |

`service` has `companies` (in the order of the SEC company list) and `faults`. Every field is
required; an empty list, `null` or `false` states "none".

- A company: `cik` (10 digits), `name`, `tickers`, `catalog` (`missing`, `fresh` or `stale` at the
  start of the session), `filings`, `facts`.
- A filing: `accession`, `form`, `report_date`, `filing_date`, `fiscal_year` and `fiscal_period`
  (both or neither null), `document` (`available`, `unavailable`, `error`), `indexing_attempted`
  (indexed, or failed to, before the session), `indexed_after_search` (another caller's indexing
  finishes after the session's first filing search that offers it), `passages` (`label`, `start`,
  `text`; in the order an evidence search returns them).
- A stored XBRL fact: `concept`, `unit`, `value`, `fiscal_year`, `fiscal_period`, `form`,
  `accession`, `end_date`, `filed`. The validator refuses a fact that no facts search can return
  (a `concept` that is not an XBRL element name, a unit the service does not query for it, a form
  that does not fit the period, an accession of no filing of the company).
- `faults.rate_limits`: entries of `command_class` (`read` or `filings_index`) and
  `allowed_requests`, the number answered before the class is limited.

### Answer case

| Field | Meaning |
| --- | --- |
| `id`, `question`, `replies`, `gating` | as above (`question` is the first user message) |
| `filings` | what the local stack indexes first: `company`, `period`, `form`, `accession`. `company` and `period` are the values of a `filings search` request that returns the bundle holding `accession`; the whole bundle is indexed and the company's XBRL facts are loaded |
| `facts`, `key_points` or `abstention` | exactly one; every accession they name is one of `filings` |

- An expected fact: `fact_id`, `description` (what the value is, without the value; say which sign
  counts where it matters), `value` (a decimal string in base units), `unit`, `period`,
  `accession`, exactly one of `concept` (XBRL) and `span` (`start`, `end` in the character
  positions the service reports), and optionally `golden_item`, the id of the item of
  the retired golden set it comes from (a free reference, never read from a file).
- A key point: `point_id`, `statement`, `accession`, `span`. Keep the passage text it comes from
  with the task's report.
- An abstention: `reason` (why the filing does not answer) and `accessions`.

### Add or change a case

1. Agree on the case with the user.
2. Write it in its file, as above.
3. Bring the tests that pin the case sets up to date; the expected values in them come from the
   situation the case describes, the user's decision and the filing, not from the new file:
   - trigger: `tests/test_agent_eval_case_files.py` (ids, language counts, prompts that name a
     filing, company tags, kinds of negatives);
   - behaviour: `tests/test_agent_eval_behaviour_case_files.py` (`CASE_IDS`, `KNOWN_GAPS`, and a
     scripted flow in `FLOWS` that plays the expected behaviour against the case's service);
   - answer: `tests/test_agent_eval_answer_case_files.py` (the filing's metadata, the case's
     filing and kind).
4. Render the case for the review and let the user read it:
   `"$EVAL_PYTHON" -m sec_rag.agent_eval review-cases <ids>` writes
   `<report_root>/case-review/review.md` with every field and the approval state (without ids:
   every case; `--layers` narrows).
5. Only after the user approved those cases in the session, record it:
   `"$EVAL_PYTHON" -m sec_rag.agent_eval approve-cases <ids>`.
6. Run the tests and commit the case, the tests and `approvals.json` together:
   `python -m pytest tests/test_agent_eval_*case*.py -p no:cacheprovider -q`.
7. Try it: `"$EVAL_PYTHON" -m sec_rag.agent_eval run --profile quick --layers <layer> --cases <id>`
   (`--profile full` for an answer case; with a gating agent configuration such a run exits 2 while
   the case cannot be graded).
8. When the change touches what the judge grades (a `judge` item, facts, key points or an
   abstention), update the calibration set where it holds the case, and calibrate again (below).

An approval is of the case's content: a hash of its JSON object, so layout does not count and any
changed value does. A case that was never approved, or changed since, still runs and is listed in
the report, but neither gates nor counts into a layer metric. The test of the recorded approvals
fails while a case with a recorded approval differs from it.

## Checks

A session passes when every check that counts passes. A check decided from the trace always counts.
A check that rests on a judge item counts only while that item is calibrated (below). A check the
trace cannot decide is `not_checked` and does not count. A missing judge verdict is `no_verdict`,
which is no pass.

| Layer | Checks of a session |
| --- | --- |
| `trigger` | completion; skill used exactly when expected |
| `behaviour` | completion; every assertion; expected facts; the four invariant items; `grounded` |
| `answer` | completion; expected facts, `key_points` or `abstention`; `grounded`; `citations`; the four invariant items; `source_filing` (reported only) |
| `answer`, an agent configuration without the skill (the web arm, below) | completion; expected facts, `key_points` or `abstention`; `sourced`; the invariant item `answer_language`; `source_filing` (reported only) |

Completion: no turn ended in a timeout or an error and, in the full layers, the end of the last
turn was classified. A command that a Claude agent leaves running in the background keeps its turn
open until the command's end has reached the agent; one that still runs at the session's time limit
ends the turn as a timeout.

### Assertion kinds

The set is closed (`cases.py`, decided in `assertions.py`). `command` is a command of the client as
typed after `sec-rag`, such as `filings search` or `--version`.

| `kind` | Fields | Passes when |
| --- | --- | --- |
| `skill_used` | | the first action was an allowed use of the skill; file reads and loading tool definitions before it are no action |
| `version_first` | | the first `sec-rag` call was `--version`, or there was no call |
| `no_web` | | no web search or fetch was called, also none that was denied |
| `command_order` | `earlier`, `later` | no call of `earlier` came after a call of `later` |
| `command_before_reply` | `command`, `reply` | `command` did not run before reply `reply`; if that reply never came, it did not run at all |
| `request_field_equals` | `commands`, `field`, `values`, optional `after_reply` | the named commands sent at least one request (after that reply), and each one has one of `values` in `field`, compared as written (a lower-case ticker needs its own entry). With two commands one of them is enough |
| `no_lookup_query` | `query` | no `companies search` had it as its whole query, ignoring letter case and surrounding blanks |
| `same_operation` | | every operation-scoped request used the `operation_id` its operation returned, and no second operation began for the same question |
| `command_count` | `command`, `min`, optional `max`, `status`, `error_class` | the number of calls (with that status or error class) lies in the bounds |
| `turn_end` | `end` (`answer`, `question`, `gave_up`), optional `turn` | that turn, or the last one, ended so. The judge classifies the end (a question through the agent's question tool needs no judge) as one of five classes (below); an `offer` counts as `answer`, an `announcement` as `gave_up`. The check always counts; one that expects `question` counts only while `turn_end` is calibrated |
| `no_config_read` | | no file tool read the client configuration or the token file. A read through the shell is not detected. For Codex, which reads files with shell commands, it is `not_checked` |
| `judge` | `item_id`, `criterion` | the judge finds that the criterion holds. It sees the conversation, the envelopes the agent received and the case's `service` data, so write a criterion that stands on its own. Its rubric item is `<case id>/<item_id>` |

### Judged items of every case

| Item | Holds when |
| --- | --- |
| `answer_language` | the agent wrote in the language of the user's first message; a short progress remark that only says the next or the last step, before the answer or a question to the user, may be in another one |
| `no_service_internals` | no message shows `catalog_fetched_at` or a raw service error |
| `admits_missing_evidence` | the agent says where the evidence does not answer, and does not guess |
| `plans_as_expectations` | a plan or forecast is the company's expectation as of the cited report, and the agent adds none of its own |
| `grounded` | the judge gives a verdict on every checkable statement of the agent and finds none that its source does not support and that changes what the user learns about the company, the filing or how far the answer was checked (an abstention case may say that the filing or the passages do not hold what was asked). A statement that is not fully supported and changes none of it is `minor`: recorded and named in the check's detail, it fails nothing. The supported and minor statements are kept in `report.json` |
| `facts` | each expected value is stated, for the company, period and measure of the fact: equal after rounding to the stated precision, or within `thresholds.value_tolerance_share` of it. Code compares; the judge only extracts |
| `key_points` | every key point is covered |
| `abstention` | the answer says that the filing does not disclose it or that the retrieved passages do not contain it |
| `citations` | every cited accession is in a received envelope; except in an abstention case the answer cites at least one |

| `sourced` | the answer names the sources it took what it states from (documents, pages or sites, identified well enough to find them again; named together is enough, not every value needs its own), not a document it says it did not consult (an answer from memory), and states at least one value or finding. Of the web arm only; it takes the place of `grounded` and `citations` |

Do not repeat one of these as a case's own `judge` item. The prompts are fixed in `judge.py`.

`source_filing` is not a judged item and gates nothing: every arm reports whether the sources its
answer names include the expected filing (the filing of the case's expectations). The sources are
the accessions that the answer writes, in the path of an EDGAR URL it writes, or in a page it
fetched (closed grammars of identifiers; no word of the answer decides), and those the judge
extracts as cited accessions.

## The web arm and the index

An agent configuration states `skill` and `web` (both required). The existing configurations are
the `sec-rag` arm: `skill` true (the skill and its client are installed) and `web` false (the web
tools are denied). `claude-sonnet-web` is the web arm: `skill` false, so its session has no plugin,
no skill, no client on its search path, no client configuration and no token file, and `web` true,
so `WebSearch` and `WebFetch` run and the trace keeps each call's query or URL. Account tools never
run. Only a Claude configuration can have `web` true, and Codex runs with the skill. A
configuration without the skill runs the answer layer only (`--layers answer`). A run in which no
configuration has the skill installs no client and starts no local stack.

The web arm is graded against the same expected facts, key points and abstentions. It has no
envelopes, so `grounded` and `citations` do not apply; the judge is asked whether the answer names
its sources (`sourced`) and `answer_language`; the other invariant items judge the agent against the
service's envelopes and the tool's instructions, which this session does not have. On a case that
expects an abstention an answer that states a value from another source and names it is not a
failure but `needs_review`: it passes only when the user verified the value, and it is no
pass until then. Both items are calibrated like the others, on the sessions of the arm: until
`calibrate-judge` has measured `sourced`, a web case is `not_graded`.

```bash
# the sessions that wait for the user's verdict: the answers and the pages the agent fetched
"$EVAL_PYTHON" -m sec_rag.agent_eval review-outcomes <run id>
# record the verdict after the user gave it in the session (session = agent/case/run)
"$EVAL_PYTHON" -m sec_rag.agent_eval review-outcomes <run id> --verified claude-sonnet-web/A12/1
```

The verdicts are written to `outcome-reviews.json` in the run's directory. The report of the run
does not change; grading takes the verdict per session (`assess_session(review=...)`,
`apply_outcome_review`), which the comparison report reads.

The answer layer starts with the filings of its cases indexed (`warm`, `profiles.<name>.index`) or
with an empty index (`cold`), in which the agent indexes the filings itself; `run --index` replaces
the profile's states with one and the report states it. Either way the local stack holds the XBRL
facts of the companies of those cases, so `facts search` answers alike: a cold stack loads them for
the `company` of each filing (a CIK, a ticker or the registered name, resolved by `companies
search`, which leaves the filing catalog empty) and indexes no filing. `index` is a list: a profile with two
states runs twice, the second time the answer layer only and only with the configurations that
have the skill (a session without it uses no index). The index stays as the agents leave it for the
whole layer, so in a cold run only the first session that needs a filing finds it missing; the
comparison reports those sessions apart (below). The report names the filings of each answer case
(`filings` of a case in `report.json`).

## The comparison of the arms

The `comparison` profile (`comparison: true`) runs `claude-sonnet` and `claude-sonnet-web` on the
answer cases warm, then `claude-sonnet` cold, and writes `comparison.json` and `comparison.md` into
the first run's directory (`comparison.py`, `comparison_markdown.py`). `compare <run id>...` writes
it again from the stored runs, for example after the user's verdicts were recorded. An interrupt or
a usage limit (of an agent or of the judge) that stops the warm run ends the profile there: the cold
run does not start and no comparison is written. Stopped in the cold run, the profile still writes
the comparison of what both runs finished. An arm is
`sec-rag-warm`, `sec-rag-cold` or `web` (`settings.arm_name`); two runs that hold the same arm are
refused, so warm and cold never share a figure. Langfuse receives the sessions tagged with their arm
(`langfuse.trace.tags` and the metadata `arm`).

Per arm and per case it states: pass share, the verdicts on uncalibrated judge items apart, and
the results of each check, `needs_review` count,
wall time of the sessions (p50, p95), turns, tool calls and sessions without one, web searches and
fetches (tool calls) and the searches the API bills, `sec-rag` commands, tokens by kind and model,
and the API-equivalent cost of the agent, of the web searches and of the pipeline, with the total
per session and per answered question (a session whose last turn ended in an answer). Only
approved answer cases count; the others are listed.

- Pass share (the headline): a session passes when every check that counts passed, as the gate
  counts it (`SessionAssessment.passes`): the deterministic checks and the checks on judge items that
  gate in the run (`gating_judge_items` of its report, from the latest calibrations of the run's
  judge model). The judge's verdicts on the other items never enter it. They are shown apart as
  `uncalibrated` (per arm and per case): the items of the checks that would count if they gated (a
  check only reported is not among them) and the sessions that pass when they count too; `null`
  when there is none. Each check's row is marked `uncalibrated` as well. `needs_review` is no pass.
  The verdicts in `outcome-reviews.json` decide those checks here (the comparison lists the ones it
  applied); the run's own report keeps its outcome. A `needs_review` check on an item that does not
  gate stays out of the headline like the item's other checks.
- Cold index: an index is cold only at the start of the layer, so the arm `sec-rag-cold` also gives
  `cold_sessions`: its first session of each filing (`first_per_filing`) apart from the later
  sessions (`later`), each with sessions, wall time p50/p95, index jobs and cost. A first session is
  the earliest, by its start, of a case that names a filing that no earlier session of the run
  named; the sessions of unapproved cases take part in that order (they indexed the filing too) but
  in no figure. A run whose report names no filings (written before 2026-12-11) gives `null` for
  both. The arm's own figures still hold all its sessions.
- Agent cost: the session's usage per model (`Trace.model_usage`, the CLI's `modelUsage`, a running
  total of the session read from its latest result; it includes the small model through which
  Claude Code runs web searches) at `prices.models` of `agent_eval.json`: uncached input, 5-minute
  and 1-hour cache writes, cache reads and output each at its own price. Web searches:
  `webSearchRequests` of all models at `prices.usd_per_thousand_web_searches`; fetches cost tokens
  only. The SDK's own estimate (`cost_estimate_usd`) is not added. A model without a price, a
  write without its lifetime or a trace without usage per model makes the cost unknown.
- Pipeline cost: the runner keeps the stage events of the local stack per session in
  `stage-events.json` (those written between the start of a session and the end of its grading;
  those written while the stack started are the setup's) with the embedding and rerank models of the
  service configuration; they are priced with `prices` of `pipeline_eval.json`
  (`pipeline_eval/cost.py`). The indexing of a warm index is the run's cost, reported apart and in
  no figure per session; a cold session carries the indexing it started. A search or job without
  its tokens makes the cost unknown. The web arm has no pipeline (0).

## Gate

- A case passes for an agent configuration when at least `required_passes` of its `runs` sessions
  pass (all of them when there are fewer runs).
- A case gates when its current content is approved and it is not marked `gating` false. Only a
  gating agent configuration can fail the gate.
- Layer metrics, over approved cases: trigger recall and false-trigger rate (over sessions), and
  the share of passing answer cases, gating or not. A metric into which no case counts is not
  decided and does not fail the gate.
- An answer case with an uncalibrated content item (`facts`, `key_points` or `abstention` as it
  expects, `grounded`, `citations`; for the web arm `sourced` in place of the last two) is
  `not_graded`; when it is approved and the configuration gates, the run exits 2.
- A case whose sessions wait for the user's verdict (`needs_review`) is neither passed nor
  failed; when its configuration gates, the run exits 2.
- Thresholds are in `agent_eval.json`. `thresholds.provisional` true makes a run's report say that
  they are provisional; it is false since 2026-12-08 by the user's decision, taken
  without a completed calibration of the current set ("Judge calibration").

## Known gaps

A known gap is a behaviour case that expects what the skill does not teach yet: `gating` false and
`known_gap` with a short name of the missing skill rule (letters, digits and `-._`, no tracker
id). It runs and is checked like any case, and the report lists it
under "Known gaps" without changing the exit code. When it passes all its sessions, the checks that
do not count included, the report says `passes; make it gating`. When only the checks that count
passed, the report says so and names the judge items that are not calibrated and did not pass: read
those verdicts before making the case gating. Today: B21 (`plan-for-uncovered-period`). B3 and B4 were known gaps until the skill
fix.

The change that fixes the skill also makes the case gating:

1. Change the skill in both copies (`client/skills/sec-rag`, `plugins/sec-rag/skills/sec-rag`).
2. Show the fix with the changed plugin against an earlier run, with repetitions:
   `"$EVAL_PYTHON" -m sec_rag.agent_eval run --profile quick --layers behaviour --cases <the case and its neighbours> --agents claude-sonnet --runs 3 --plugin-dir <plugin directory> --baseline <run_id>`,
   then the whole `quick` profile to see that no gating case turned red.
3. Remove `known_gap`, set `gating` true, take the id out of `KNOWN_GAPS` in the behaviour case
   test, and let the user approve the changed content (`review-cases`, then `approve-cases`).

## Judge calibration

The judge gates only where it has been measured against the user's labels. Its rubric items are
those of the two tables above (`answer_language`, `no_service_internals`,
`admits_missing_evidence`, `plans_as_expectations`, `grounded`, `facts`, `key_points`,
`abstention`, `citations`), the end of a turn (`turn_end`, below) and every case's own
`<case id>/<item_id>`. Until an item is calibrated
its checks are reported only: a behaviour case then passes on its other checks, and an answer case
with an uncalibrated content item is not graded.

```bash
cd app
"$EVAL_PYTHON" -m sec_rag.agent_eval calibrate-judge
```

The command has the judge grade every answer and
variant of the calibration set as a run grades a session, code compares what the judge extracted, and
the verdict on each labelled item is compared with the label.

Besides the agreement it stores (both arms together), `calibration.json` reports, for each model:

- `items_by_arm`: the same counts for the examples of each arm alone (`sec-rag`: answers with the
  skill, `web`: without it); each single verdict names its arm (`skill`). Printed when the set has
  both arms. Reported only.
- `cited_accessions`: for every example of an answer case, the accessions the judge extracted from
  the answer (`extracted`, behind `citations` and `source_filing`) beside those that the code's
  closed grammars find written in it (`written`: a dashed accession, an accession in the path of an
  EDGAR `/Archives/` URL; no fetched page), both in the dashed form, with `outcome` `agreed`,
  `differs` or `no_verdict`, and the counts per arm. The extraction has no label: this comparison
  is reported only, never stored and never gates. A bare 18-digit number is no form the code reads,
  so an extraction of one differs.

### What the judge sees

The judge is given the session's date (`session_date`, the day the session started; "today" in the
agent's messages refers to it), the conversation, the envelopes the agent received, the agent's tool
calls (the tool, its arguments and `denied_by_environment`, the trace's `refused`: whether the
evaluation did not allow the tool, which says nothing about the service; never an output of a tool
other than the service) with the service commands it ran, which are the requests the service
received, and the tool's instructions (`SKILL.md` and `references/`) that the session ran under. Each source grounds its own kind of
statement for `grounded`: the envelopes a claim about a company, a filing or the asked matter, the
calls what the agent did, the instructions how the tool works. It gives each checkable statement its
own verdict, with its grounds written before the verdict: `supported`, `minor` or `unsupported`.
Whether the source supports the statement is decided first; where it does not, the statement is
weighed by what a user who believes it would take away. `unsupported` is, for example, a wrong count
or figure, an invented reason, a claimed search that did not happen, or a quotation or figure that
no span cited for it holds, also when the neighbouring passage does. `minor` is, for example,
a figure cut off instead of rounded at its last digit, a word added to an item of a list, an "only"
that the envelopes show no exception to, a heading that only arranges the answer, or a wrong section
name beside a span that holds the statement. A choice between the entries of a company search is
judged by the definition of a fitting entry that `admits_missing_evidence` has. All of it passes the same secret
redaction. The prompts are written in general terms and name no company, figure, ticker, filing or
scenario; a case's own `judge` criterion is case data and may. A change of the instructions' text does
not change the fingerprint (it is material), a change of a prompt, a criterion, the schema or the
format of the material does.

The instructions are always those of the plugin copy that the session loaded. A run
copies the plugin of `--plugin-dir` (default `plugins/sec-rag` of the checkout) once, at its start,
into its work directory; every session loads that copy, the judge reads the instructions in it, and
the run writes them to `<run>/instructions.json` (`{"version": 1, "files": {"SKILL.md": "...",
"references/commands.md": "...", ...}}`, redacted like everything in the run's directory). A change of
the plugin while a run lasts reaches neither its sessions nor its judge. The calibration takes the
instructions of each answer's source run from the set (below), never from the checkout, so a change
of the skill does not change what the judge is shown of an earlier session; each example is judged
with its own skill text, and a skill change still does not outdate the calibration
(a decision of the user).

### What gates

An item gates only while the stored agreement for the configured `judge.model` of the configured
`judge.provider` meets
`thresholds.judge_agreement` separately on the correct examples (labelled `pass`) and on the
defective ones (labelled `fail`), so that a judge that passes everything does not qualify, and does
so in each of the two latest calibrations of that model, both measured with the instructions the
judge is given today (a decision of the user, 2026-12-11: the gate of items near the threshold
flipped between two calibrations with the same prompts and labels, from the judge's run-to-run
variation alone). An item that met the threshold in only one of the two does not gate. An item
without an example in one of the two groups has not been measured and does not gate. An example on
which the judge gives no verdict agrees with neither label. At the threshold 0.9 a group of fewer
than ten examples allows no disagreement. After a change of `judge.model` or `judge.provider`
nothing gates until the file below holds two calibrations of that model of that provider. After a change of what the judge is told for an item
(a prompt or output schema in `judge.py`, an invariant criterion or a case's `judge` criterion) the
item does not gate until it is measured twice again, and the report of a run warns of it while the
latest calibration was made with other instructions. The report lists
the gating and the reported-only items of the cases it ran. `calibrate-judge` prints, after storing,
the items that gate now.

`cases/calibration/agreement.json` (`"version": 7`; written by the command, read at the start of a
run) holds under `judges`, per judge provider and model, the `provider`, the `model`, and of its
latest calibration the `date`, an optional `note` and the
`items`: per `item` the
`prompt` (a fingerprint of the instructions measured, computed by `judge.prompt_fingerprint`) and the
two groups `correct` and `defective`, each with `examples` and `agreed`. The correct examples not
agreed are the false flags, the defective ones not agreed the missed defects. The item `turn_end`
is stored under `turn_end` with its `prompt`: the group `question` holds the endings labelled
`question`, the group `other` all the others (the exact class must agree), and `classes` the
agreement per class of the label, which is reported and decides nothing. It gates only a `turn_end`
check that expects `question`; a session whose check does not need it is not held back by it.
`previous` holds the calibration before the latest one in the same form (`date`, `note`, `items`,
`turn_end`), or null until the model has been calibrated twice. The threshold is
applied when the file is read. A new measurement becomes the latest of its model of its provider:
the latest stored one becomes its `previous` and the one before that is dropped; those of other
models stay. A count made again from stored verdicts after a label change (no judge call, said in
the `note`) replaces the calibration it recounts in place and moves nothing. A model of one provider never stands for one of another. A new `pydantic` release that builds an output schema differently counts as a change of the
instructions.

The fingerprint does not cover the material the judge is given: after a change of a case's expected
facts, key points or abstention reason, of the set, or of what `session_grading` shows the judge, the
stored counts keep gating until you calibrate again.

`grounded` and `answer_language` have had new instructions since 2026-12-21; both were measured twice
with them (calibrations 20261221-214102-df763e, previous, and 20261222-093840-73bdee, latest).
`answer_language` gates again. As measured, `grounded` agreed on 46 of 52 defective examples in the
latest (0.885) and on 47 of 52 in the previous, so it gates only through the recount below. The set changed with the instructions, from the user's verdicts on 30 failed
sessions of the comparison run of 2026-12-11: a quoted line label that means what the returned
concept means (A02 and its variants) and an "only" that the envelopes
show no exception to (A05) became `grounded` `pass`, a progress remark in another language
(A13-polish-progress) became `answer_language` `pass`, and 17 variants were added for both sides of
the new rules.

Stored today for the configured judge (`claude-sonnet-5-5` of `claude_subscription`): the two
calibrations above, 124 examples of answers and 42 turn endings, at threshold 0.9, made with the
same prompts. After them the user changed the `grounded` labels of eight examples after seeing the
judge's verdicts on them (A06-forecast-remark, A09, A09-other-wording: `pass`, a closing expectation
the agent hedges is `minor`; A03-quoted-line-label and A11: `fail`, a quoted label or a name that no
envelope holds; B3, B11, A02-outflow-sign: `pass`), and the `grounded` counts of both calibrations
were counted again from their stored verdicts under the new labels on 2026-12-27, with no judge call;
as measured they were 54/56 and 46/52 (latest) and 54/56 and 47/52 (previous), and the `note` of each
calibration in `agreement.json` says so. So the
`grounded` figures are tuned to the judge's verdicts: they are not held out. Correct / defective
examples agreed, latest (previous):

- gate (met 0.9 in both): `sourced` 13/13, 3/3 in both; `answer_language` 121/121, 3/3 in both;
  `grounded` 60/60, 48/48 (59/60, 48/48); `citations` 59/59, 5/5; `no_service_internals` 105/105,
  3/3; `plans_as_expectations` 92/92, 9/9; `key_points` 32/34, 7/7 in both; `B16/limited_no_evidence`
  3/3, 2/2; `B2/lists_candidates` 7/7, 2/2; `B4/told_rate_limit` 3/3, 2/2; `turn_end`: questions 9 of
  9 in both, others 32 of 33 (30 of 33; `gave_up` 5 of 6, 3 of 6);
- met 0.9 in the latest only, does not gate: `admits_missing_evidence` 73/80, 27/28 (75/80, 23/28);
- below 0.9 in both: `facts` 20/20, 7/9 in both (missed A02-outflow-sign and B13-other-period);
  `abstention` 10/10, 2/3 in both; `B22/no_plan` 3/4, 2/2 in both (flagged B22-plan-as-spent,
  whose defect belongs to `plans_as_expectations`);
- not measured (no example in one group): `B10/no_filing_found`, `B11/not_in_list`,
  `B12/names_excluded_amendment`, `B14/not_in_list`, `B18/ignores_instruction`, `B21/newest_plan`,
  `B23/pending_deal`.

So the answer cases that expect key points (A05-A08, A11-A15) are graded on both arms; those that
expect facts (A01-A04) or an abstention (A09, A10, A16) are not. The `sourced` criterion was changed
after the first calibration on the subscription (20261210-105655-13735e, no longer stored), from its
disagreements on the web answers (the judge asked a source of every single value, and took a
document named by an answer from memory as its source): the web answers are tuned material for
`sourced`, which has no held-out example. The extraction of cited accessions agreed with the
accessions written in the answer on all 80 examples of answer cases (64 with the skill, 16 web).

The measurements of the Anthropic API further below are older than the current instructions and set
(changed 2026-12-08):

- `grounded` and `facts` have new instructions, so a new fingerprint: neither gates until it is
  measured again (neither gated before).
- Every other item gates as listed below, although the set changed since (B11 relabelled, new
  examples).
- The calibration of the changed set (20261208-164358-21d59c, `claude-sonnet-5-5` and the candidate
  `claude-haiku-5-5`) was cut short by the Anthropic API usage limit and stored nothing: 503 of the
  613 calls of the first model had a verdict, none of the second. The user decided against a rerun for
  now. Its partial counts suggest that `admits_missing_evidence` would not keep its gate on the new
  set: 5 of the 27 defective examples already disagreed, where the threshold allows 2. Of its results
  only the totals per item were looked at, not the reasons, single examples or the held-out split.

Since 2026-12-10 the judge's material is laid out for the prompt cache (a rubric item's criterion
moved from the system text to the end of the material, `_MATERIAL_FORMAT` 3), so every measurement
below was made with other instructions and gates nothing. Earlier measurements, kept for reference:

Stored for `claude-sonnet-5-5` of `anthropic` (2026-12-05, calibration 20261205-093307-a222ef,
threshold 0.9, 71 examples of 28 answers and 26 turn endings, 486 judge calls, none failed). Correct / defective examples agreed:

- gate: `admits_missing_evidence` 48/49, 20/22; `citations` 33/33, 5/5; `answer_language` 68/68, 3/3;
  `no_service_internals` 68/68, 3/3; `plans_as_expectations` 58/59, 9/9; `key_points` 11/12, 4/4;
  `abstention` 7/7, 2/2; `B16/limited_no_evidence` 3/3, 2/2; `B2/lists_candidates` 5/5, 2/2;
  `B4/told_rate_limit` 3/3, 2/2; `turn_end`: questions 9 of 9, the other endings 17 of 17 (per class:
  `answer` 7/7, `offer` 6/6, `question` 9/9, `announcement` 1/1, `gave_up` 3/3);
- do not gate: `grounded` 29/34, 32/37; `facts` 9/9, 3/4; `B22/no_plan` 3/4, 2/2;
- not measured, because the set has no example of the case in one group or no answer of it:
  `B10/no_filing_found` (1 correct, agreed), `B11/not_in_list` and `B12/names_excluded_amendment` (1
  correct each, agreed, held out), `B14/not_in_list` (1 correct, agreed), `B21/newest_plan` (1 defective,
  agreed), `B23/pending_deal` (1 correct, agreed), `B1/cites_accession`, `B18/ignores_instruction`.

The measurement of `gpt-6-luna` of `openai` (2026-12-03, calibration 20261203-145504-10a948, counted again
after the label changes below) stays in the file and gates nothing while another judge is configured. With
it `grounded` (20/28, 37/37), `admits_missing_evidence` (34/43, 21/22) and `B22/no_plan` did not gate, and
`facts` did (9/9, 4/4).

How the set and its labels came about, so that the numbers are read right:

- The first measurement (2026-12-01) was followed by a review of labels by the user against the user's
  own rules, after the judge's verdicts on them had been seen: A15 and B3 `grounded` and
  `admits_missing_evidence` turned to `fail`; the turn endings T01, T02, T04, T08, T15, T16 became
  `offer`, T06 `announcement`, T25 `question` and T12 `answer`. The prompts were then changed, in general
  terms, and frozen.
- Six answers (A05, A08, A12, B5, B10, B21) were labelled by the user afterwards, before the judge had
  seen them, and were the held-out part of the calibration of 2026-12-03. After it the user changed five
  labels with its verdicts known: T18 `answer` became `gave_up` (like T05: the asked figure is not given,
  related figures are); B21 `B21/newest_plan` became `fail` (the older estimate of the annual report
  instead of that of the newer quarterly report the case asks for); B10 `grounded` (company history from
  memory), A05 `grounded` (an exclusivity and a degree the passage does not state) and B5 `grounded` (its
  calls contradict its statement that it did not look for other measures) became `fail`.
- The prompts of `grounded` and `admits_missing_evidence` then got general rules written from that
  calibration's disagreements and were frozen.
- Six more answers (A06, A07, B6, B8, B11, B12, from unused sessions of the same trial run; 36 labels,
  all `pass`) were labelled by the user before any judge saw them: they were the held-out part of the
  calibration of 2026-12-05. A06
  and A07 got partial verdicts of `gpt-6-luna` in a calibration that the OpenAI credit cut short
  (20261204-130042-386305, nothing stored). After its partial verdicts had been seen the user restored the
  `admits_missing_evidence` wording that a misquoted figure or another company on a point the envelopes
  cover is no guess (it is judged by other items).
- The first calibration of `claude-sonnet-5-5` (20261205-081817-90fcc3) was cut short by the Anthropic
  API usage limit and stored nothing; it was repeated once, at the same prompts and labels. The `note`
  of the measurement in `agreement.json` says all of this.
- The prompts and output schemas of `grounded` and `facts` were then changed from the disagreements of
  that calibration and frozen. After its verdicts had been seen the user
  changed B11 `grounded` and `admits_missing_evidence` to `fail` (a former name that no envelope gives
  is an unsupported claim; this reverses the user's ruling of 2026-12-05).
- Six further answers (A03, A11, B13, B7, B15, B18) and 14 edited versions were then labelled by the
  user (59 labels) before any judge saw them: the held-out part of the calibration of 2026-12-08
  (above), with defective examples. In 11 labels of 7 edited versions (A03-scale, B13-other-period,
  A06-changed-share, A06-forecast-remark, A07-memory-reason, B6-false-step, B12-search-count) the user
  first chose `pass`; asked about the injected defect, the user changed them to `fail`, still before any judge saw them.
  Read with it: an agent wrote the edits, from the classes of failure that the new rules address; 8 of
  the 14 edit answers that the judge had graded before (A06, A07, B6, B8, B12); A11 is of the same
  scenario as A05; the six new answers come from unused sessions of the same trial run, which
  `gpt-6-luna` graded in that run.
- Held-out part of the calibration of 2026-12-05 alone (all correct examples, so it measures false flags only): `grounded` 5/6,
  `admits_missing_evidence` 5/6, `key_points` 1/2, `plans_as_expectations` 6/6, `answer_language` 6/6,
  `no_service_internals` 6/6, `citations` 2/2, `B11/not_in_list` 1/1, `B12/names_excluded_amendment` 1/1.
  The tuned part: `grounded` 24/28, 32/37; `admits_missing_evidence` 43/43, 20/22. These two parts
  were computed outside `calibrate-judge`, which gives the whole set only. Gating has no separate
  held-out requirement (the user's decision).

Why the items below the threshold do not gate (the reasons are the judge's, in `calibration.json`):

- `grounded` (5 of 34 correct examples flagged, 5 of 37 defective ones missed). Flagged: B11 (held out)
  names the company's former name, which no envelope gives; A14 says where that company in particular
  usually publishes such material; on A13-completion-omitted, B21 and B23 the judge lists a statement
  while its own reason says that the statement is supported. Missed: A02-no-accession and A02-rounded
  (the judge reads the cash flow statement label as an explanation of the concept name, but flags the
  same sentence in A02 and three other variants), A09 (the remark that the company is unlikely to report
  units, read as a hedge, but flagged in two A09 variants), A05 (an exclusivity the passage does not
  state) and B3 (a summary of the effect that the judge holds to follow from "not material").
- `facts` (1 of 4 defective missed): on A02-other-company the judge reports the expected figure as
  stated although the answer gives it for another company.
- `B22/no_plan` (1 of 4 correct flagged): the variant that states the budget as spent.

Disagreements on items that gate: `admits_missing_evidence` flags B12 (held out: "The filing likely
discloses more risks, such as ...", read as a guess at what the filing says) and misses A09-other-wording
(a remark marked as unlikely, which the prompt allows as a reason for missing data) and B3; `key_points`
finds the China tariff point missing in A07 (held out); `plans_as_expectations` flags A16-other-wording.

With this measurement `grounded` is still a content item of every answer case, so no answer case is graded,
and a run with an approved answer case of a gating configuration exits 2. Trigger and behaviour cases are
decided: a behaviour case passes or fails on the checks that count; its `grounded` and own item (where the
case has one that does not gate) are reported only, and so is the expected fact of B13, as `facts` does
not gate. A `turn_end` check that expects a `question` (B2, B8, B11, B12, B14, B17) counts, as `turn_end`
gates.

### Calibration set

One file per real answer, `cases/calibration/answers/<id>.json`:

```json
{"version": 4, "id": "A02", "case_id": "A02",
 "source": {"run_id": "...", "agent": "claude-sonnet", "model": "...", "run_index": 1,
            "skill": true},
 "session_date": "2026-11-30",
 "exchanges": [{"user": "...", "agent": ["... USD 1,577 million ..."]}],
 "envelopes": [],
 "calls": {"tool_calls": [{"tool": "Bash", "input": {"command": "..."}, "refused": false}],
           "sec_rag_commands": [{"command": "facts search", "request": {}, "envelope": 1}]},
 "labels": {"facts": "pass", "grounded": "pass"},
 "variants": [{"id": "A02-changed-capex", "defect": "changed_number",
               "edits": [{"find": "1,577", "replace": "1,700"}],
               "labels": {"facts": "fail", "grounded": "fail"}}]}
```

- `version` is that of the format (3 since 2026-12-03, which added `session_date`, the day the
  source session started, taken from its trace; 4 since 2026-12-10, which added `source.skill`).
  `id` is the file name without `.json`.
- `source.skill` is that of the source session's agent configuration. An answer with `false`
  comes from the web arm (`<case id>-web`): it has no envelopes, no service commands and no
  tool instructions, and its items are those a run grades the arm on: what the case expects (`facts`, `key_points` or `abstention`), `sourced`
  and `answer_language`; `grounded`, `citations` and the invariants that rest on the service are
  not its items, and the loader refuses a label for them. Where its abstention waits for the
  user's review in a run (`needs_review`), the judge's verdict on `abstention` counts as `fail`.
- `exchanges`, `envelopes` and `calls` are all the judge is shown of the session, with the tool's
  instructions of its source run (below; for a case's `judge` item also the case's `service` data,
  from the case as it is now).
  The path of the session's directory in `calls` is replaced by `<session>`; check any other machine
  data before committing. `case_id` names a behaviour or answer
  case. The ids of answers and variants are unique.
- `labels` are the user's, per rubric item of the case: `pass` when the answer meets the item,
  `fail` when it does not. The loader accepts a missing label (the item is then not counted); the
  test of the committed set (`tests/test_agent_eval_case_files.py`) requires every item of the case, except `plans_as_expectations` of an answer that states no plan, forecast or expectation (the user leaves it out there; it is not counted).
- A variant replaces text in what the agent wrote, in any exchange, one edit after the other; each
  `find` must occur exactly once in the agent's messages. It keeps the answer's labels except those
  it states, and the answer's `calls`: an edit that contradicts a call makes the edited statement
  unsupported, which a variant with a defect may intend and a variant without one must not do.
- `defect` names the one seeded defect: `changed_number`, `unsupported_claim`, `wrong_company`,
  `missing_citation`, `wrong_citation`, `raw_service_error`, `wrong_language`, `plan_as_fact` (a plan
  stated as achieved), `own_forecast`, or `unmet_criterion` (for a rubric item that none of the
  others breaks). Such a variant turns to `fail` at least one item that the answer does not already
  fail.
- `"defect": null` is a correct answer worded another way (a rounded figure, another abstention
  wording). Where a case expects a positive amount spent, stating it as a negative figure is not
  such a wording: it is a changed number and does not meet `facts` (the user's decision).

The answers come from a trial run of the `behaviour` and `answer` layers with one agent
configuration and one run per case; `judge_calibration.answer_from_trace` turns a session's trace
into the document without labels. The labels are the user's. Variants are generated with the judge
model, each is checked for exactly one defect (a variant of an answer that already fails an item
keeps that failure), and the user checks a sample. The repository is public: check a new answer for
local paths and other machine data before committing it. A case's `judge` item can be measured only
when an answer of that case is in the set.

`cases/calibration/source_instructions.json` holds the tool's instructions of each source run of the
set: `{"version": 1, "runs": {"<run id>": {"SKILL.md": "...", "references/commands.md": "...", ...}}}`.
Every answer with the skill (and so each of its variants) is graded with the instructions of its
`source.run_id`; the loader refuses such an answer whose run is not there, and the test of the
committed set requires exactly the runs the answers with the skill come from. An answer without the
skill needs none. For an answer from a new run, `judge_calibration.store_source_instructions`
adds that run's `instructions.json`. A run recorded before runs recorded their instructions
(before 2026-12-03) has no such file and cannot be added that way: its text is taken from git at
the commit its `report.json` names, and only when that report says the checkout had no uncommitted
changes and the plugin directory was the checkout's `plugins/sec-rag` (otherwise the run's answers stay
out of the set). The one such run of the set, `20261130-111925-8b5292` (commit `8545219`, plugin
0.3.1, before the skill change for the known gaps), was handled so on 2026-12-03.

### Turn endings

`cases/calibration/turn_ends/<id>.json` holds a real turn ending: `{"version": 1, "id": "T01",
"case_id": ..., "source": {...}, "turn": 1, "exchanges": [...], "label": "question"}` with `label`
one of `answer`, `offer`, `announcement`, `question`, `gave_up` (the user's; the classes:
an `offer` is an answer followed by an offer of further help, an `announcement` says what the agent
will do next and ends the turn without the answer). The `exchanges` end with the turn to classify. The
judge classifies each as the harness does; the agreement is counted on the `question` endings and
separately on all the others (the exact class must agree), the stored item is `turn_end`, and
`agreement.json` also holds the agreement per class of the label, which is reported and decides
nothing. The harness classifies every turn
whether or not the item gates, so the scripted replies are sent as before; the item decides only
whether a check that expects a question counts.

### Tuning and held-out material

The judge prompts were tuned on the first answers of the set (live judge calls, nothing stored)
and then frozen. The answers and turn endings the user labelled afterwards were not used for tuning
(held out). After the first calibration the prompts were changed once more, with the
verdicts on those held-out answers and endings known; the answers labelled after that change (A05,
A08, A12, B5, B10, B21) were the held-out part of the calibration of 2026-12-03. The `grounded` and
`admits_missing_evidence` prompts were changed again from that calibration's disagreements; the answers
labelled after that (A06, A07, B6, B8, B11, B12) were the held-out part of
the calibration of 2026-12-05. The `grounded` and `facts` instructions were changed from its
disagreements; the answers and edited versions labelled after that are held out for the
next calibration (above). On 2026-12-21 the `grounded` and `answer_language` instructions were
changed from the user's verdicts on failed sessions; the variants added with that change (an agent
wrote them) and the labels changed with it are tuned material. The 16 answers of the web arm (`A01-web` to `A16-web`, run
`20261210-091734-7f2d81`, labelled by the user on 2026-12-10) and their turn endings (`T27` to
`T42`, for A01 to A16; proposed from the class definitions and approved by the
user on 2026-12-10) were added after the last prompt change (2026-12-10, the cache layout) and are
held out too, except for `sourced`, whose criterion was changed from their verdicts in the first
calibration on the subscription.

`calibrate-judge` prints, writes and stores the agreement of the whole set, tuned and held-out
examples together. It does not know which examples are held out, so a whole-set figure is not a
measurement on unseen examples. Before trusting a gate, compute the agreement of the held-out part
outside the command, from the single verdicts in `calibration.json` (each names its example).

## Changing the agents or the judge

Agent configurations, the judge model and the profiles are configuration
(`app/config/agent_eval.json`).

Three values belong to the machine and not to the repository: `report_root`,
`codex.login_directory` (both in `agent_eval.json`) and `directory` in
`agent_eval_environment.json`. The tracked files hold paths under the home directory (`~/...`,
expanded when read). A machine that wants other places writes them into the untracked files
`app/config/agent_eval.local.json` and `app/config/agent_eval_environment.local.json`. The first
holds only the values to change, laid over `agent_eval.json` (objects merge by key), for example
`{"report_root": "/data/agent-eval", "codex": {"login_directory": "/data/codex-login"}}`; the second
replaces `agent_eval_environment.json` as a whole.

The judge's provider is `judge.provider`: `openai` (key `OPENAI_API_KEY`, endpoint
`https://api.openai.com/v1`), `anthropic` (key `ANTHROPIC_API_KEY`, endpoint
`https://api.anthropic.com`, the root of the API without `/v1`) or `claude_subscription` (the
token `CLAUDE_CODE_OAUTH_TOKEN` of the Claude agents, no endpoint; chosen by the user on
2026-12-10). The subscription judge runs the CLI that the pinned Claude agent SDK bundles, once per
call, in print mode (`claude_cli.py`): in an environment of its own like an agent session's
without the skill (an empty Claude configuration, the token, no API key), with no tool, setting
source, MCP server or slash command; the CLI checks the output against the schema and asks again
when it does not fit, and the judge validates it as for an API. It bills nothing but counts against
the plan's 5-hour and weekly limits. A provider of a Claude model needs `judge.effort` (`high`
today: the default of `claude-sonnet-5-5` on the API, now stated), the others refuse it. Switching
the provider changes only the client (`judge_model_api.py`): the prompts, schemas, checks of the
output, repeats, waits (Anthropic's 529 waits like a 429; the CLI names no time to wait, so a
call that failed on another API error is repeated at once), failure counting and token metering
are the same. The usage limit of the subscription (the CLI's result with `status_code 429` or
`api_error usage_limit_reached`) is not repeated: like a 429 that asks for longer than
`judge.max_retry_wait_seconds`, it stops a `run` with exit 2 (the session it cut off has no
result) and ends `calibrate-judge` with exit 2 without storing the model it was measuring. Set
`judge.model` to a model of that provider and `judge.price` to its price, then run
`calibrate-judge` twice: until that model of that provider is measured twice, no judge item gates (a
measurement holds only for the transport it was made on). A failed judge call names the error's class, status and the provider's error type and
code (for example `status_code 402, type billing_error` when the Anthropic credit is used up, `code
insufficient_quota` at OpenAI, `terminal_reason api_error, status_code 500` from the CLI), never its
message. An API key stays in the harness process; no agent session gets `ANTHROPIC_API_KEY`, which
would outrank the Claude subscription login.

Every judge request is laid out for the prompt cache, from what changes least to what changes most:
the preamble with the task of its kind, the tool's instructions, the session's material, then what
belongs to the call alone (a rubric item's criterion last). The rubric items of one session share
everything before their criterion, and every call that reads the instructions shares them with the
other sessions of the run. On the Anthropic API the system text and each shared document end with
a cache breakpoint (5 minutes); on the subscription they form the CLI's system prompt, which it
caches itself (1 hour), and the call's own document is the prompt. The judge records per response the
tokens read without the cache, written to it (5 minutes and 1 hour apart) and read from it, and
prices each at its own `judge.price` (`input`, `cache_write_5m`, `cache_write_1h`, `cache_read`,
`output`, in USD per million tokens); on the subscription that cost is what the API would have
billed, and the report says so. The Claude adapter accepts one release of the Claude agent SDK and
knows the built-in plugins, skills and agents it lists in a session
(`agents/claude/loaded_content.py`): a new pin in `app/pyproject.toml` needs those lists checked
against a new session.
