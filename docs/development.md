# Development guide

From a fresh clone to a working local setup: install, configure, migrate, run the service and the
worker, send a first query, run the tests. The system's design is in
[architecture.md](architecture.md).

## Prerequisites

| Need | For |
| --- | --- |
| Python 3.11 or newer (`requires-python` in both `pyproject.toml` files) | everything |
| Docker with Compose v2 | local Postgres 16 and Qdrant (`docker-compose.yml`) |
| An OpenAI API key | embeddings: indexing a filing and `evidence search` |
| A Voyage AI API key | hosted reranker (`evidence search`) |
| A SEC `User-Agent`: your name and an e-mail address | every call to SEC EDGAR (SEC fair-access policy) |

See [Running without API keys](#running-without-api-keys) for what works without the keys.

## Install

The repository has two Python distributions. Both install a command called `sec-rag`, so keep
them in **separate virtual environments**:

| Directory | Distribution | What it is |
| --- | --- | --- |
| `app/` | `sec-rag` | the service: CLI, worker, HTTP service, facts refresh, caller admin |
| `client/` | `sec-rag-client` | a standard-library-only client for a running service over HTTPS |

Server environment (from the repository root):

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e "app[dev]"
```

`app[dev]` adds `pytest`, `pytest-asyncio`, `pytest-timeout`, `psutil`, `ruff` and
`sentence-transformers`. The
last one pulls in PyTorch (a large download) and is needed because a few tests import `torch`.
For development without those tests, `python -m pip install -e app pytest pytest-asyncio psutil ruff`
is enough, and you ignore `tests/test_local_embedder.py` when you run the suite. The
`local-models` extra (`app[local-models]`) installs the same package for the optional local
embedder.

Client environment (only when you work on `client/`):

```bash
python -m venv .venv-client
source .venv-client/bin/activate
python -m pip install -e "client[dev]"
```

Installed commands (from `[project.scripts]`):

| Command | Purpose |
| --- | --- |
| `sec-rag` (server) | the seven-command CLI, one JSON request on stdin |
| `sec-rag-worker` | indexing worker: claims and runs filing jobs |
| `sec-rag-http` | HTTP service on `127.0.0.1` (port from the configuration) |
| `sec-rag-facts-refresh` | one-shot refresh of stored XBRL facts |
| `sec-rag-caller` | create and revoke HTTP caller tokens |
| `sec-rag` (client) | the same seven commands over HTTPS, plus `setup`, `schema`, `doctor`, `install-skill` |

`sec-rag --version` tells the two apart: the client prints `sec-rag-client <version>`; the server
command has no `--version` and exits 2.

### Runtime dependency lock

A service install does not need to resolve dependencies: install the runtime dependencies
of `app/` from the committed lock `app/requirements.lock` (exact versions, SHA-256 hashes, `pip
install --require-hashes`), then the application wheel without dependencies. Developer installs
(`pip install -e "app[dev]"`) do not use the lock.

Regenerate the lock after changing `dependencies` in `app/pyproject.toml`, or to take newer
versions. It needs [uv](https://docs.astral.sh/uv/) (`python -m pip install uv`); run from `app/`:

```bash
uv pip compile pyproject.toml --universal --generate-hashes --output-file requirements.lock
```

`--universal` resolves for every platform and Python version that `requires-python` admits,
with environment markers, so a lock generated on Windows installs on Linux.
Commit the lock with the `pyproject.toml` change; `tests/test_dependency_lock.py` fails when a
runtime dependency is missing from it.

## Configuration

Three layers, from the least to the most specific.

### 1. Environment variables and `app/.env`

`app/sec_rag/config.py` (`Settings`) reads environment variables and, below them, the file
`app/.env` (resolved from the package location, so the working directory does not matter). The
process environment wins over the file.

```bash
cp app/.env.example app/.env
```

| Variable | Required | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | yes | embeddings (`text-embedding-3-small`) |
| `SEC_USER_AGENT` | yes | `Your Name you@example.com`; must contain an e-mail address, or startup fails |
| `DATABASE_URL` | yes | `postgresql+psycopg://sec_user:<password>@localhost:5432/sec_rag`, where `<password>` is `SECRAG_DB_PASSWORD` |
| `QDRANT_URL` | yes | `http://localhost:6333` |
| `SECRAG_DB_PASSWORD` | for Compose | password for the Compose Postgres container; no default, and `docker compose` refuses to start without it. Export it in the shell (Compose does not read `app/.env`) |
| `GENERATION_MODEL`, `EMBEDDING_MODEL`, `TOP_K` | no | optional overrides, defaults in `config.py` |

Two values are read from the **process environment only**, never from `app/.env`:

- `VOYAGE_API_KEY`: the hosted reranker key. The service refuses to start without a non-empty value.
- `SEC_RAG_CONFIG`: the **absolute** path of the operator configuration file (below). There is no
  default; a missing value is `configuration_error` (exit 3).

`facts search` also reads the database URL from the process environment (the variable named by
`facts.database_url_environment`), so export `DATABASE_URL` in the shell instead of relying on
`app/.env` alone. `SEC_RAG_CALLER` (default `local-cli`) names the caller identity of CLI calls.

### 2. Operator configuration: `app/config/on_demand.v1.json`

Values an operator tunes per environment: the hosted reranker endpoint and model, the SEC request
rate (`pipeline.sec_total_rate`, `pipeline.sec_foreground_share`), operation timeouts, the `http`
section (listen port, request limits, caller-registry path, global rate limits), the SEC endpoint
templates under `catalog`, `company_directory` and `facts`, and the `retrieval` section (chunk overlap and boundary rule; embedding
provider, model and dimensions; candidate pool, passage limit, lexical channel on or off; reranker on
or off). The chunk size is `max_characters` in `app/config/bulk/chunking.json`. Unknown keys are
rejected at startup, and an invalid or missing `retrieval` key ends it with exit code 3, naming the key. Everything else (lease times, the Qdrant collection name) is a constant in code. The file is documented in [ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md); the
checked-in values work for local development unchanged.

```bash
export SEC_RAG_CONFIG="$PWD/app/config/on_demand.v1.json"
```

### 3. Secret sources: `app/config/secrets.json`

The file must sit next to the operator configuration. It decides where secrets come from, and
every process resolves it before reading any setting (`app/sec_rag/secrets.py`):

- `"source": "environment"` (the checked-in default): nothing is fetched; the process
  environment is the source. Use this for local development.
- `"source": "bitwarden"`: the process fetches the names in `process_secrets` from Bitwarden
  Secrets Manager through the `bws` CLI, using an access token read from a file outside the
  repository, and puts them in its own environment.

Nothing secret belongs in the file; it holds names and a token file path. Details and failure
codes are in [developer-secrets.md](developer-secrets.md).

### Which API is needed for what

| Feature | OpenAI | Voyage | SEC EDGAR |
| --- | --- | --- | --- |
| `companies search`, `catalog refresh`, `filings search` | no | no | yes |
| `facts search` | no | no | for a `company` that is not a CIK (the company list) and on the first search for a company (below) |
| `filings index` (the worker parses, embeds, writes to Qdrant) | yes | no | yes |
| `evidence search` | yes (query embedding) | yes (rerank; the design falls back to unreranked order if it fails) | no |

SEC allows 10 requests per second; the checked-in configuration stays at 8 and shares one budget
between all processes through Postgres. Use a real name and a working e-mail in `SEC_USER_AGENT`.

### Running without API keys

Every command builds the full runtime, so `OPENAI_API_KEY` and `VOYAGE_API_KEY` must be present
and non-empty, but nothing calls those providers for the commands in the first two table rows. For
exploring the catalog and facts you can set placeholders:

```bash
export OPENAI_API_KEY=placeholder VOYAGE_API_KEY=placeholder
```

Indexing and evidence search do need real keys. The test suite needs no keys at all.

## Start the databases and migrate

```bash
export SECRAG_DB_PASSWORD='choose-a-password'   # required: docker-compose.yml has no default
docker compose up -d --wait         # Postgres on 127.0.0.1:5432, Qdrant on 127.0.0.1:6333/6334
cd app
python -m alembic upgrade head      # facts table and the pipeline schema
```

Compose binds both services to `127.0.0.1` only, so they are not reachable from other machines.
Postgres keeps the password it was first started with: after changing `SECRAG_DB_PASSWORD`,
remove the volume (`docker compose down -v`) or keep using the old value.

`alembic.ini` lives in `app/`, so run Alembic from there. The URL comes from `DATABASE_URL`
(`alembic/env.py` reads it through `Settings`, or from the bare environment variable). To start
over: `docker compose down -v` removes the containers and their volumes.

If ports 5432 or 6333 are taken, run a second stack under its own project name and ports:

```bash
cat > /tmp/compose.override.yml <<'YAML'
services:
  postgres:
    container_name: secrag-dev2-postgres
    ports: !override ["127.0.0.1:55434:5432"]
  qdrant:
    container_name: secrag-dev2-qdrant
    ports: !override ["127.0.0.1:56334:6333", "127.0.0.1:56335:6334"]
YAML
docker compose -p secrag-dev2 -f docker-compose.yml -f /tmp/compose.override.yml up -d --wait
export DATABASE_URL="postgresql+psycopg://sec_user:${SECRAG_DB_PASSWORD}@127.0.0.1:55434/sec_rag"
export QDRANT_URL="http://127.0.0.1:56334"
```

(`!override` needs a recent Compose v2; it replaces the port list, so keep the `127.0.0.1:` prefix.)
The URL must use the `postgresql+psycopg://` form.

### Writing a migration

Each migration must work with the code of the previous release. A deployment applies the
migrations while that code still serves, and when the new release fails its health check, the
previous one is switched back **without a schema downgrade**. So add in one release what the new
code needs (a new column is nullable or has a server default), and remove, rename or tighten only
in a later release, after no code that can still be switched back to uses the old form. The
`migrations` job in [CI](#ci) shows only that the migrations apply to an empty database, not that
the older code works with the result.

## Run the services locally

From `app/`, with `SEC_RAG_CONFIG`, `DATABASE_URL`, `QDRANT_URL`, `OPENAI_API_KEY`,
`VOYAGE_API_KEY` and `SEC_USER_AGENT` exported (or in `app/.env` where allowed above):

```bash
sec-rag-worker                      # separate shell: indexes filings; start before `filings index`
sec-rag-http                        # separate shell: HTTP service on 127.0.0.1:8080
```

Without the worker, `filings index` answers `running` until its wait ends. The HTTP service needs
at least one caller token (it rejects everything otherwise). Tokens are stored as SHA-256 hashes
in the registry at `app/data/callers.json` (the path `http.caller_registry_path` points to;
`.gitignore` excludes `app/data/callers*.json`, so git does not pick it up):

```bash
sec-rag-caller --config "$SEC_RAG_CONFIG" create --name dev \
  --read-per-minute 20 --read-per-day 300 \
  --filings-index-per-minute 2 --filings-index-per-day 10     # prints the token once

curl -s http://127.0.0.1:8080/healthz
curl -s -X POST http://127.0.0.1:8080/v2/companies/search \
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{"query": "apple"}'
```

Routes, limits and the revoke command are in [http-access.md](http-access.md).
The daily facts job is `sec-rag-facts-refresh` (schedule it daily); run it by hand
when you want to refresh stored facts.

## A first query end to end

The seven commands all take `--output json --request-json -` and one JSON object on stdin. The
full request tables, statuses and the host-agent workflow are in
[../ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md). `sec-rag <group> <action> --help` prints the syntax.
This walk uses Apple's fiscal 2024 10-K; the first call of each process takes a few seconds of imports.

```bash
# 1. Find a company by part of a name (no state, no operation)
echo '{"query": "apple"}' | sec-rag companies search --output json --request-json -

# 2. Search its filings. A new company answers "refresh_required" with an operation_id
echo '{"company": "AAPL", "period": "FY2024", "form": "10-K"}' \
  | sec-rag filings search --output json --request-json -

# 3. Refresh the catalog inside that operation, then repeat the search with the same id
echo '{"company": "AAPL", "operation_id": "<operation_id>"}' \
  | sec-rag catalog refresh --output json --request-json -
echo '{"company": "AAPL", "period": "FY2024", "form": "10-K", "operation_id": "<operation_id>"}' \
  | sec-rag filings search --output json --request-json -
# the answer lists bundles; copy the accession (for example 0000320193-24-000123)

# 4. Index it (needs the worker, OpenAI and SEC), poll while it answers "running"
echo '{"operation_id": "<operation_id>", "accessions": ["<accession>"]}' \
  | sec-rag filings index --output json --request-json -
echo '{"operation_id": "<operation_id>", "job_id": "<job_id>"}' \
  | sec-rag jobs status --output json --request-json -

# 5. Cited evidence (needs OpenAI and Voyage); each passage has accession, start and end
echo '{"operation_id": "<operation_id>", "question": "What are the main risk factors?", "accessions": ["<accession>"]}' \
  | sec-rag evidence search --output json --request-json -
```

Each call prints one JSON envelope `{"version": 1, "status": ..., "body": ..., "error_class": ...}`.
Business outcomes exit 0; `invalid_request` exits 2, `configuration_error` 3, `internal_error` 4.
A cold index of one filing takes roughly 10 to 30 seconds.

### XBRL facts

`facts search` reads the Postgres `facts` table. The first search for a company the table holds
nothing of loads its facts from SEC's company-facts endpoint and answers from them, so a fresh
database needs no seeding step; later searches read the table only, and the daily refresh job keeps
the stored companies up to date. The first search therefore takes longer and needs
`SEC_USER_AGENT` and network access to SEC.

```bash
echo '{"company": "AAPL", "period": "FY2024", "concept": "Revenues"}' \
  | sec-rag facts search --output json --request-json -
```

The answer lists exact values as decimal strings with unit, fiscal period and accession.

### Using the client against your local service

The `client/` distribution talks to any service over HTTPS, and to a loopback address over plain
HTTP. In its own environment (see [Install](#install)), with the HTTP service running:

```bash
sec-rag --version                                    # must print sec-rag-client <version>
sec-rag setup --base-url http://127.0.0.1:8080 --token-stdin --no-skill < token.txt
sec-rag doctor
echo '{"query": "apple"}' | sec-rag companies search --output json --request-json -
```

`setup` writes `~/.config/sec-rag/client.json` and a token file; `--no-skill` skips installing the
agent skill into your home directory. Options and exit codes are in
[../client/README.md](../client/README.md).

## Measuring a deployed service

`python -m sec_rag.pipeline_eval run --profile deployed` takes the timings of the `service`
profile from a service that is already running: it indexes the corpus filings the service does not
hold yet, then runs every search case `service.repetitions` times at each of
`service.concurrency_levels` of `app/config/pipeline_eval.json`. It starts no local stack and
needs no provider key. It sends real requests: a filing it indexes stays in that service's index,
and the service's operator pays the providers for it.

It needs:

- the configuration of the `sec-rag` client, written by `sec-rag setup` (or the file that
  `SEC_RAG_CLIENT_CONFIG` names): the service's `base_url` and the caller's token file are read
  from it;
- the frozen corpus of the evaluation (`python -m sec_rag.pipeline_eval corpus fetch`, once);
- `ssh` on `PATH`, and a login on the service's host that reads the units' journal without a
  password or `sudo` prompt (on many systems, membership of the group `adm` or
  `systemd-journal`);
- a deployment file, passed with `--deployment`. It describes your deployment, so it must lie
  outside every git repository.

The deployment file, with placeholder values; every key is required:

```json
{
  "version": 1,
  "caps": {"requests": 100, "index_requests": 5, "read_per_minute": 18, "index_per_minute": 1},
  "gateway_retry": {"statuses": [502, 503, 504], "attempts": 3, "delay_seconds": 5.0},
  "journal": {
    "ssh": {
      "host": "host.example.invalid",
      "port": 22,
      "user": "evaluator",
      "identity_file": "~/.ssh/example-key",
      "known_hosts_file": "~/.ssh/example-known-hosts"
    },
    "command": "journalctl",
    "units": ["example-http.service", "example-worker.service"],
    "timeout_seconds": 60.0,
    "read_attempts": 5,
    "read_delay_seconds": 2.0
  }
}
```

| Key | Meaning |
| --- | --- |
| `caps.requests`, `caps.index_requests` | The most requests, and `filings index` requests, one run sends. The run stops before it would send one more, reports what it measured and exits 2. Every attempt counts, `jobs status` polls included. |
| `caps.read_per_minute`, `caps.index_per_minute` | The pace of the run, over any 60 seconds. Set them a little below the caller's [limits](http-access.md): the service counts requests in fixed minutes of UTC, and one refusal ends the run. |
| `gateway_retry` | For a proxy or gateway that answers for the service while it cannot reach it. A request answered with one of `statuses` and no service envelope is sent again, up to `attempts` times in all, `delay_seconds` apart; then the run stops and exits 2. |
| `journal.ssh` | The login on the service's host. `known_hosts_file` pins the host's key: no other key is accepted, and your SSH configuration is not read. Check the key's fingerprint through another channel before you put it there. |
| `journal.command` | The program that reads the journal on the host. |
| `journal.units` | The systemd units whose journal holds the [stage events](architecture.md#evaluation) of the HTTP service and of the worker. Lines another process relayed into the journal (`identifier[pid]: ` before the event) are read too. |
| `journal.timeout_seconds` | How long one SSH call may take. |
| `journal.read_attempts`, `journal.read_delay_seconds` | An event can reach the journal a moment after the answer. While the event of a finished job or request is missing, the journal is read again, up to `read_attempts` times in all, `read_delay_seconds` apart; what is still missing is named in a warning. Reads are SSH calls and do not count against the caps. |

The journal is read from the position it had when a block of requests began (its own cursor,
`journalctl --after-cursor`), so the clocks of the two machines do not have to agree. `ssh` runs
in a temporary directory with a copy of `known_hosts_file`, so its path may hold spaces.

The token is read from its file for every request and is written nowhere. When the SSH target
cannot be used (a missing key or known-hosts file, `"ssh": null`), the login fails or a unit has no
journal record, the run goes on: it reports the times the client saw, marks the stage times
`unavailable` and says why in a warning, with the exit status and the last line of the error
output, in which the host, account and key file of the target, and any IP address, are replaced
by placeholders.

Try it first on one filing with three cases at concurrency 1. Copy
`app/config/pipeline_eval.json` outside the repository, set `service.repetitions` to 1 and
`service.concurrency_levels` to `[1]` in the copy, set low caps, and run from `app/`:

```bash
python -m sec_rag.pipeline_eval run --profile deployed --deployment <deployment file> \
  --config <copy of pipeline_eval.json> --cases R-KOSS-1,F-KOSS-CASH-ISO,C-KOSS-TICKER
```

`--cases` limits indexing to the filings of the chosen retrieval cases. The full run leaves out
`--cases` and `--config`: every corpus filing is indexed once and every search case runs at every
configured concurrency level, so raise the caps to what the trial's counts lead you to expect:

```bash
python -m sec_rag.pipeline_eval run --profile deployed --deployment <deployment file>
```

The report (`report.json` and `report.md` under `<report_root>/<run_id>/`) gives p50 and p95 per
command, level and stage, the indexing times, the requests sent and the costs. The indexing time
of a bundle runs from its `filings index` request to the answer that says its last job is ready,
the intervals between `jobs status` polls included, and so is the time the pace of
`caps.read_per_minute` holds a poll back, since the service works meanwhile. Left out are only
the wait `caps.index_per_minute` puts before the `filings index` request and the delays before
gateway retries (each indexed bundle lists them as `waited_seconds`); the time of an attempt
the gateway answered stays in. Costs are the usage
the stage events report times the dated prices, for the models that this checkout's service
configuration names, so they hold only when the deployed service runs the same models. A filing
the service already holds is reported `already_indexed`, with no indexing time.

## Tests

Everything runs with `python -m pytest` and `python -m ruff` from the activated environment,
so that the code of this checkout is the one imported (an editable install of another checkout in
the same environment would shadow it).

### Layout

Tests are in `app/tests/` (about 1,700 cases) and `client/tests/`. `app/pyproject.toml` sets
`asyncio_mode = "auto"` and one marker, `integration`.

| Area (file prefix) | What it covers |
| --- | --- |
| `test_pipeline_*`, `test_request_budget`, `test_facts_*` | application contract, jobs and worker leases, state stores, SEC client, retrieval, facts |
| `test_http_transport`, `test_cli_secrets`, `test_secrets`, `test_service_entry_points` | transports, caller registry, secret loading, entry points |
| `test_bulk_parsing`, `test_sections`, `test_tables`, `test_chunk_metadata` | filing HTML parser, sections, tables, chunker (fixtures in `tests/fixtures/`) |
| `test_agent_eval_*` | agent evaluation: cases, runner, judge, local stack, with fakes |
| `test_bulk_*`, `test_capacity_*`, `test_local_embedder` | research tooling: bulk indexing runner, capacity reports, local embedder |

`client/tests/` starts a local HTTP service on a loopback port; it needs no network or database.

### The hermetic suite

It uses fakes and fixtures only: no API keys, no Postgres, no Qdrant, no network. Run it from
a shell where `DATABASE_URL`, `QDRANT_URL` and `SECRAG_PIPELINE_TEST_DATABASE_URL` are **unset**
and there is no `app/.env` pointing at a database you care about: a few fixtures read
`DATABASE_URL` through `Settings` and would use it.

```bash
cd app
python -m pytest -m "not integration" -p no:cacheprovider -q
python -m ruff check sec_rag tests

cd ../client                          # client environment
python -m pytest -q -p no:cacheprovider
python -m ruff check src tests
```

The tests that need services (below) skip without them.

For a change in one area run its files plus `ruff`. Every pytest start costs about 20 seconds
of imports, so name all files in one command:

```bash
cd app
python -m pytest tests/test_pipeline_worker.py tests/test_pipeline_jobs.py -p no:cacheprovider -q
python -m pytest tests/test_<module>.py -k "<expression>" -p no:cacheprovider -q
```

### Service-backed tests

Some suites exercise the job store, request budget, Qdrant index, router and facts store against
real Postgres and Qdrant, plus the tests marked `integration`. They need Docker and no API
keys. Use a disposable stack on its own ports (as in [Start the databases](#start-the-databases-and-migrate)),
never your development data, then:

```bash
cd app
export DATABASE_URL="postgresql+psycopg://sec_user:${SECRAG_DB_PASSWORD}@127.0.0.1:55434/sec_rag"
export SECRAG_PIPELINE_TEST_DATABASE_URL="$DATABASE_URL"
export QDRANT_URL="http://127.0.0.1:56334"
python -m alembic upgrade head
python -m pytest tests/test_pipeline_*.py tests/test_request_budget.py \
  tests/test_facts_loading.py tests/test_facts_idempotency.py \
  tests/test_facts_store_period_filter.py tests/test_facts_store_units.py -p no:cacheprovider -q
python -m pytest -m integration -p no:cacheprovider -q   # on a fresh stack
```

Start from a fresh stack for each run (`docker compose ... down -v`) and run it when the machine
is idle: some tests index and search through the real services under a time budget and answer
`timeout` on a loaded machine. A few skips are expected on an empty database (some tests need AAPL
facts rows).

### CI

Three workflows in [`.github/workflows/`](../.github/workflows), all on Ubuntu with Python 3.12
where they run Python.

[`ci.yml`](../.github/workflows/ci.yml) runs on every pull request and on every push to `main`.
Its three jobs are the checks a merge into `main` requires; they need no secrets or API keys and
publish nothing:

| Job | What it runs |
| --- | --- |
| `app` | `ruff` and the hermetic suite of `app/` (with `--timeout=1800`), after installing the CPU build of PyTorch and `app[dev]` |
| `client` | `ruff` and the `client/` suite |
| `migrations` | `alembic upgrade head` on an empty Postgres of `docker-compose.yml`, with the dependencies of `requirements.lock` |

[`nightly.yml`](../.github/workflows/nightly.yml) runs the [service-backed
tests](#service-backed-tests), including those marked `integration`, on `main` every night with
Postgres and Qdrant; it can also be started by hand. It needs no API keys and no SEC access, and it
blocks nothing: GitHub notifies of a failed run by e-mail. GitHub disables scheduled workflows of a
repository without recent activity; enable it again in the Actions tab.

[`deploy-trigger.yml`](../.github/workflows/deploy-trigger.yml) runs after `ci.yml` succeeded for a
push to `main` and starts, with that commit id, the deployment workflow of the repository that
deploys the service. It checks out no code. The target repository and the token are the secrets
`DEPLOY_REPOSITORY` and `DEPLOY_TOKEN` of the environment `production`. It is skipped unless the
repository variable `DEPLOY_ENABLED` is `true`, so a fork deploys nothing.

## Project layout

```
docker-compose.yml        local Postgres 16 and Qdrant
ON_DEMAND_CLI.md          command reference and host-agent workflow
app/                      the service (distribution "sec-rag")
  sec_rag/pipeline/       application contract, CLI/HTTP transports, worker, job and state
                          stores, SEC client and request budget, retrieval, reranker
  sec_rag/facts/          XBRL facts lookup and period resolution
  sec_rag/index/          facts table (SQLAlchemy), embedders, Qdrant vector store
  sec_rag/parse/          filing sections, tables and chunk building
  sec_rag/bulk/           HTML parser and bulk-indexing research code the pipeline reuses
  sec_rag/agent_eval/     evaluation of coding agents that use the skill and client (Windows)
  sec_rag/config.py       Settings (environment and app/.env)
  sec_rag/secrets.py      secret sources and the start-up secrets loader
  config/                 operator configuration: on_demand.v1.json, secrets.json, bulk/
  alembic/, alembic.ini   Postgres migrations
  scripts/                contract export and local-embedding qualification
  tests/                  test suite and fixtures
client/                   the HTTPS client (distribution "sec-rag-client") and agent skill
plugins/sec-rag/          Claude Code plugin that bundles the skill
docs/                     architecture, development, HTTP access and secrets guides
```
