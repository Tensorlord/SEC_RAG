# SEC RAG

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](app/pyproject.toml)

**Cited evidence and exact XBRL facts from SEC filings, for AI agents.** A Python service that
finds 10-K, 10-Q and amended filings, indexes them on demand and returns passages with character-level
citations and financial values taken from the filings' XBRL data.

Language models answer questions about annual and quarterly reports from memory, with plausible
but unverifiable numbers. SEC RAG takes the model out of the evidence path. It does not write
answers: a host agent (Claude Code, Codex or any HTTP client) calls seven fixed commands and
writes the answer from what comes back. Every passage carries its accession number and the
character span it came from, and every numeric value comes from the `facts` table, not from model
knowledge. The service is built to be operated: one request contract over CLI and HTTP, durable
jobs, a shared SEC request budget and per-caller limits.

## Example

An agent asks for the exact figure and for narrative evidence. Requests are one JSON object on
stdin ([request fields](ON_DEMAND_CLI.md#requests)):

```bash
echo '{"company": "AAPL", "concept": "Revenues", "period": "FY2024"}' \
  | sec-rag facts search --output json --request-json -
```

Every command answers with one versioned envelope. The shape of the answers below is from
[ON_DEMAND_CLI.md](ON_DEMAND_CLI.md) and the code that builds them; values are elided with `...`,
not invented:

```jsonc
// facts search: exact XBRL rows with unit, fiscal period and accession
{"version": 1, "status": "ok", "error_class": null,
 "body": {"source": "xbrl",
          "facts": [{"concept": "...", "unit": "USD", "value": "...", "end_date": "...",
                     "fiscal_year": 2024, "fiscal_period": "FY", "form": "10-K",
                     "accession": "..."}]}}

// evidence search: at most 10 reranked passages from the accessions you named
{"version": 1, "status": "ok", "error_class": null,
 "body": {"passages": [{"accession": "...", "start": 0, "end": 0,
                        "label": "Part I, Item 1A", "text": "..."}]}}
```

`start` and `end` are character offsets into the parsed filing, and the text at that span equals
the passage text, so a citation can always be checked. Companies can be found by partial name
(`companies search`), and `filings search` shows which filings and amendments exist for a period
and whether they are indexed yet.

## Features

- **Seven commands, one contract:** `companies search`, `filings search`, `catalog refresh`,
  `filings index`, `jobs status`, `evidence search`, `facts search`
  ([reference](ON_DEMAND_CLI.md)).
- **On-demand indexing.** A filing is fetched, parsed, chunked, embedded and verified when first
  asked for; later callers reuse the job. A filing is searchable only after all its chunks are
  written and verified.
- **Amendment-aware.** Filings are grouped in report bundles (the original, then its amendments);
  ambiguous cases come back as `needs_user_choice` instead of a guess.
- **Dense retrieval, then a reranker.** The query's embedding finds the 10 nearest chunks in
  Qdrant, restricted to an accession allow-list and to the published generation, and a hosted
  reranker orders them (unreranked order is returned, and logged, if it is unavailable). The
  index can also fuse an IDF-weighted lexical channel into the candidates; production leaves it
  off. The candidate pool, passage limit, lexical channel and reranker are the `retrieval`
  section of the service configuration.
- **Exact numbers.** XBRL company facts in Postgres, loaded from SEC on the first search for a
  company, then refreshed daily and only when a new 10-K or 10-Q appears; the 3-month and
  year-to-date rows of a 10-Q both persist.
- **Three ways in:** `sec-rag` CLI, authenticated HTTP service, and a
  [Claude Code plugin](plugins/sec-rag/README.md) with a skill; the standard-library-only
  [`sec-rag-client`](client/README.md) talks to a deployed service.

## Architecture at a glance

```mermaid
flowchart LR
    A["Agent / user"] --> CL["sec-rag-client<br/>(stdlib only)"]
    CL -- "HTTPS + bearer token" --> HTTP["HTTP service<br/>per-caller limits"]
    A2["Local CLI"] --> APP
    HTTP --> APP["Application.execute<br/>transport-neutral contract"]
    APP --> PG[("Postgres<br/>catalog, jobs, facts,<br/>SEC budget")]
    APP --> QD[("Qdrant<br/>chunk index")]
    W["Worker<br/>leased jobs"] --> PG
    W --> QD
    W --> SEC["SEC EDGAR<br/>(shared request budget)"]
    APP --> SEC
    APP --> EXT["OpenAI embeddings<br/>Voyage rerank"]
    W --> EXT
```

- One `Application.execute(command, request, context)` knows nothing of argv, exit codes or HTTP;
  the CLI and the HTTP service are thin transports over it.
- A separate worker claims one indexing job per filing with a lease and heartbeats; a killed
  worker's job is resumed by another.
- State lives in Postgres (schema `pipeline`, Alembic migrations); chunks live in Qdrant.
- Every SEC request, from the catalog, a filing fetch or a facts refresh, passes one budget
  stored in Postgres, with a reserved share for requests a user is waiting on.

Details, data model and decisions: [docs/architecture.md](docs/architecture.md).

## Tech stack

- **Python 3.11+**, `asyncio`, SQLAlchemy 2 (async) with `psycopg`, Alembic, `httpx`, Pydantic
  settings, `selectolax` for HTML parsing ([app/pyproject.toml](app/pyproject.toml)).
- **PostgreSQL 16** and **Qdrant 1.18** ([docker-compose.yml](docker-compose.yml)).
- **OpenAI** `text-embedding-3-small` (1536 dimensions) for embeddings and **Voyage** `rerank-3`
  as the hosted reranker ([app/config/on_demand.v1.json](app/config/on_demand.v1.json), section
  `retrieval`; Voyage embeddings are available as a configured alternative).
- **HTTP service** on plain `asyncio` streams, no web framework
  ([http_transport.py](app/sec_rag/pipeline/http_transport.py)); the client has no runtime
  dependencies ([client/pyproject.toml](client/pyproject.toml)).
- **Secrets:** the process environment or Bitwarden Secrets Manager
  ([docs/developer-secrets.md](docs/developer-secrets.md)).
- **Tooling:** pytest (with `pytest-asyncio`), ruff.

## Quality and evaluation

The evaluation harness of the earlier MVP, which scored generated answers against a 25-item
golden set, has been retired: the evidence-only pipeline generates no answers, and the harness
drove code the service no longer uses. The current pipeline has its own
[evaluation](app/sec_rag/pipeline_eval/): retrieval quality on a frozen corpus with approved,
span-labelled questions, the correctness of facts, filings and companies search, stage timings and
provider cost ([how it works](docs/architecture.md#evaluation)). A separate
[agent-level evaluation](app/sec_rag/agent_eval/README.md) runs coding agents against the skill and
client. This repository publishes no results for either yet.

**Latency study of the on-demand flow:**
22 of 22 operations succeeded against live SEC and OpenAI (2 cold, 20 warm); a cold filing reached
`ready` in 6.9 s and 10.4 s (the two cold report bundles); the slowest cold end-to-end
operation took 67.0 s, which fixed the 105 s foreground wait by a rule written before the run.
That run used a local reranker that dominated the time; the service now uses a hosted one, so
read it as method evidence, not current latency.

## Engineering highlights

- **Hermetic test suite:** about 1,700 non-integration tests run without credentials, Postgres or
  Qdrant (`pytest --collect-only -m "not integration"`); the client has its own suite and `ruff`
  lints both ([how to run them](docs/development.md#the-hermetic-suite)).
- **A typed request contract, one source of truth.** Strict validation (an unknown field, a wrong
  type or a missing field is `invalid_request`), a stable status vocabulary, and a contract file
  exported from the server's validator for the client; a test checks that the two agree
  ([test_request_contract.py](app/tests/test_request_contract.py)).
- **SEC fair access by construction.** A Postgres-backed priority budget refuses configurations
  above SEC's limit of 10 requests per second ([request_budget.py](app/sec_rag/pipeline/request_budget.py),
  [test_request_budget.py](app/tests/test_request_budget.py)).
- **Durable, idempotent work.** Jobs are keyed by an idempotency key, claimed with a lease token
  and heartbeats, and reclaimed after a crash; chunk point IDs are deterministic
  ([job_store.py](app/sec_rag/pipeline/job_store.py)). Schema changes are versioned Alembic
  migrations ([app/alembic/versions/](app/alembic/versions/)).
- **Secrets stay out of code and config.** They come from the process environment or Bitwarden
  Secrets Manager; configuration files hold none, a missing one is a configuration error without
  printing a value, and a failed job shows callers only a fixed error code while the exception
  goes to the operator log
  ([secrets.py](app/sec_rag/secrets.py), [job_failure.py](app/sec_rag/pipeline/job_failure.py),
  [docs/developer-secrets.md](docs/developer-secrets.md)).
- **Caller tokens** are stored as SHA-256 hashes with per-caller minute and day limits and
  immediate revocation ([docs/http-access.md](docs/http-access.md)). The client never accepts a
  token as an option or environment variable, and its skill treats filing text as untrusted.
- **Configuration discipline.** Only per-environment values are configuration; the loader rejects
  unknown or malformed keys and there are no runtime fallbacks.

## Quickstart

Requirements: Python 3.11+, Docker, an OpenAI API key, a Voyage API key and a SEC `User-Agent`
with your name and e-mail address (required by SEC). Full setup and tests:
[docs/development.md](docs/development.md).

```bash
export SECRAG_DB_PASSWORD='choose-a-password'   # required, no default
docker compose up -d                       # Postgres and Qdrant on 127.0.0.1
cd app
python -m pip install -e ".[dev]"
cp .env.example .env                       # set OPENAI_API_KEY, SEC_USER_AGENT and the DATABASE_URL password
alembic upgrade head                       # facts table and pipeline schema

export SEC_RAG_CONFIG="$PWD/config/on_demand.v1.json"
export VOYAGE_API_KEY=...                  # the hosted reranker key; DATABASE_URL must also be exported
sec-rag-worker &                           # indexing runs in a separate process
echo '{"company": "AAPL", "period": "FY2024"}' | sec-rag filings search --output json --request-json -
```

Run the hermetic tests with `python -m pytest -m "not integration"` from `app/`. To use an
already deployed service instead, see the next section.

## Use the deployed service from an agent

A developer machine that only needs answers does not run Postgres, Qdrant or the pipeline. It
installs the small `sec-rag-client` distribution, which gives the same seven commands over HTTPS
with a bearer token and has no dependency outside the Python standard library.

You need Python 3.11 or newer, `pipx` and `git`, and from the operator of the service its address
and the token for your machine. Two commands:

```bash
pipx install "git+https://github.com/Tensorlord/SEC_RAG.git#subdirectory=client"
sec-rag setup
```

`sec-rag setup` asks for the address and, with nothing echoed, for the token; writes the
configuration and the token file under `~/.config/sec-rag/`; installs the agent skill for every
agent it finds; checks the service with one request; and prints one JSON result object (exit code
0 means the client works). It is safe to run again.

- **Run it yourself, in your own terminal; an agent must not run it.** The token is never an option
  or an environment variable, so it does not reach your shell history, a process listing or an
  agent's context. Without a terminal use `--base-url` and `--token-stdin`.
- **It changes no agent file.** It never edits `AGENTS.md`, `CLAUDE.md`, settings, hooks, a shell
  profile or the environment, and it deletes nothing.

The options, the exit codes and the result object of `setup` are in
[client/README.md](client/README.md#setup); Claude Code users can install the skill as a
[plugin](plugins/sec-rag/README.md) instead.

## Repository layout

| Path | Contents |
| --- | --- |
| `app/sec_rag/` | the service: `pipeline/` (contract, transports, worker, stores, SEC client, retrieval), `facts/`, `parse/`, `index/`, `eval/` |
| `app/alembic/`, `app/config/` | Postgres migrations; operator configuration |
| `app/tests/` | the hermetic test suite |
| `client/` | `sec-rag-client`: the `sec-rag` command for a running service, with the agent skill |
| `plugins/sec-rag/` | Claude Code plugin that bundles the skill |
| `docs/` | architecture, development, HTTP access and secrets guides |

`app/sec_rag/bulk/` holds the HTML parser the pipeline reuses plus local-model bulk-indexing pilot
code; `answer/` and the harness in `eval/` come from the earlier answer-generating
design that the evidence-only pipeline superseded.

## Documentation

- [docs/architecture.md](docs/architecture.md): components, data model, design decisions and
  trade-offs
- [docs/development.md](docs/development.md): local setup, first query, tests
- [docs/http-access.md](docs/http-access.md): HTTP routes, caller tokens and limits;
  [docs/developer-secrets.md](docs/developer-secrets.md): secret sources
- [ON_DEMAND_CLI.md](ON_DEMAND_CLI.md): command reference and agent workflow
- [client/README.md](client/README.md), [plugins/sec-rag/README.md](plugins/sec-rag/README.md)
- [SECURITY.md](SECURITY.md): how to report a vulnerability

## Status and limitations

- A working service and client; not a hosted product, and there is no public instance. You run your own, with your own API keys.
- Scope is 10-K, 10-Q and their amendments of companies in the SEC's list of companies with a
  ticker (the list is incomplete and changes). Prices, news and other forms are out of scope.
- The service returns evidence, not answers, so answer quality depends on the host agent.
- Evaluations of retrieval quality and of agent behaviour exist and run on demand; this
  repository publishes no results of either.
- Latency figures are single-host, small-sample measurements from before the hosted reranker.
- Local-model bulk indexing of the full filing population was researched as a pilot and is not
  part of the service.

## License and notices

- **Licence.** The code is released under the [MIT License](LICENSE), copyright Tensorlord.
- **Not affiliated with the SEC.** This project is independent and is not affiliated with,
  endorsed by or connected to the U.S. Securities and Exchange Commission. It reads public filings
  and XBRL data from SEC EDGAR; whoever runs it must identify themselves in `SEC_USER_AGENT` and
  stay within the SEC's fair-access limits, which the request budget enforces.
- **Not investment advice.** The service returns passages and values taken from filings, not
  advice or recommendations. Results can be incomplete or wrong (a filing not yet indexed, an
  XBRL element the company does not report, a parsing defect); check anything that matters against the original
  filing on EDGAR.
- **Your own third-party API keys.** No API key ships with the repository. Indexing and evidence
  search use OpenAI (embeddings) and Voyage AI (reranking) with keys you supply; you pay for that
  use, you are bound by those providers' terms, and query text and filing passages are sent to
  them.
