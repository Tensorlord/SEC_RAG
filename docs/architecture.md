# Architecture

SEC RAG answers questions about SEC filings (10-K, 10-Q and their amendments) with **cited
passages** and **exact XBRL facts**. This document explains how the system is put together, which
package does what, and why the main design choices were made. For installation and day-to-day
commands see the [README](../README.md); for the developer workflow see
[development.md](development.md).

## System summary

The service finds a company's filings in the SEC's EDGAR data, **indexes them on demand** (fetch,
parse, chunk, embed, write to a vector index) and serves two kinds of evidence: semantic search over
the text of named filings, and exact numeric values from the XBRL `facts` table. It deliberately
**does not write the final answer**. A *host agent* (Claude Code, Codex or any HTTP client) calls
seven fixed commands, receives passages with accession numbers and character spans, or facts with
unit, fiscal period and accession, and composes the answer itself from that evidence. There is no
answer-generation command in the served contract
([ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md), step 9 of the host workflow).

The same seven commands are available through a CLI, an HTTP service (bearer token, per-caller
limits) and an in-process test transport. All three call one transport-neutral function,
`Application.execute(command, request, context)`
([application.py](../app/sec_rag/pipeline/application.py)). Indexing runs in a separate **worker**
process, so a slow filing never blocks the request path.

## Request flow

A typical question is "What risks did Acme Harbor report in its FY2024 10-K?" or "What was its FY2024
net income?". The host agent drives the flow; the service answers each step.

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant H as Host agent<br/>(Claude Code / Codex)
    participant C as sec-rag client<br/>(CLI, stdlib only)
    participant A as HTTP service<br/>+ Application
    participant PG as Postgres
    participant W as Worker
    participant Q as Qdrant
    participant X as SEC EDGAR
    participant E as OpenAI embeddings<br/>and Voyage rerank

    U->>H: question about a company and period
    H->>C: companies search / filings search (JSON on stdin)
    C->>A: POST /v2/... with bearer token
    A->>PG: catalog lookup, bundles, job states
    A-->>H: bundles of original + amendments, operation_id, deadline
    opt catalog missing or stale
        H->>A: catalog refresh
        A->>X: submissions, company facts (budgeted)
        A->>PG: store companies and filings
    end
    H->>A: filings index (accessions of one bundle)
    A->>PG: ensure one job per filing
    W->>PG: claim job (lease)
    W->>X: fetch primary document (budgeted)
    W->>W: parse, chunk (off the event loop)
    W->>E: embed chunks
    W->>Q: write points, verify count
    W->>PG: publish generation (job ready)
    A-->>H: ready, or running with job ids (poll jobs status)
    alt narrative question
        H->>A: evidence search (question, accessions)
        A->>E: embed query, then rerank top candidates
        A->>Q: search inside published generations
        A-->>H: up to 10 passages: accession, span, label, text
    else numeric question
        H->>A: facts search (company, period, concept)
        A->>PG: query facts table
        A-->>H: exact values with unit, period, accession
    end
    H-->>U: answer written by the host, citing accessions
```

Points worth noting:

- **The host decides the route.** Narrative questions go to `evidence search`, numeric ones to
  `facts search`; a question may use both. The service never falls back to model knowledge: an empty
  result is `evidence_absent` or `no_match`, which supports an abstention.
- **Every call belongs to an operation.** The first `filings search` of a question creates an
  `operation_id` and a wall-clock deadline (105 s in the checked-in configuration). Waiting for a
  user decision pauses the clock. See [operation_lifecycle.py](../app/sec_rag/pipeline/operation_lifecycle.py).
- **`filings index` is bounded.** It waits until `deadline - response_reserve_seconds`, then returns
  `running` with job ids; the worker continues and `jobs status` keeps working after the deadline.
- **Ambiguity becomes a question, not a guess.** Several companies, competing report periods or an
  unverifiable amendment relationship produce `needs_user_choice` with a stated reason.

## Components

```mermaid
flowchart TB
    subgraph Callers["Callers (developer machine)"]
        AGENT["Host agent"]
        SKILL["Agent skill / Claude Code plugin<br/>client/skills, plugins/"]
        CLIENT["sec-rag client<br/>client/"]
        AGENT --> SKILL --> CLIENT
    end

    subgraph Host["Service host"]
        HTTP["HTTP service<br/>auth, quotas, healthz"]
        HTTP --> APP["Application.execute<br/>validation, operations, bundles"]

        APP --> CAT["Catalog search / refresh<br/>company directory"]
        APP --> RET["Evidence retrieval<br/>embed query, filter, rerank"]
        APP --> FACTS["Facts service<br/>named concept, period resolution"]
        APP --> JOBS[("Job store<br/>Postgres")]

        WORKER["Worker<br/>lease, heartbeat, resume"] --> JOBS
        WORKER --> PIPE["Pipeline<br/>fetch, parse, chunk, embed, index, verify"]

        TIMER["Daily facts refresh"] --> FACTS_DB

        CAT --> PG[("Postgres<br/>schema pipeline + facts")]
        JOBS --- PG
        FACTS --> FACTS_DB[("facts table")]
        FACTS_DB --- PG
        BUDGET["Request budget<br/>(Postgres rolling window)"] --- PG

        PIPE --> QD[("Qdrant<br/>chunk index")]
        RET --> QD
    end

    CLIENT -- "HTTPS, bearer token" --> HTTP

    PIPE --> SEC["SEC EDGAR"]
    CAT --> SEC
    TIMER --> SEC
    BUDGET -. "gates every SEC request" .- SEC
    PIPE --> OAI["OpenAI embeddings"]
    RET --> OAI
    RET --> VOY["Voyage reranker"]
```

### Request path: HTTP service and application

| Piece | Responsibility | Source |
| --- | --- | --- |
| HTTP transport | A small asyncio HTTP/1.1 server with no extra packages. Bearer-token authentication against a registry of SHA-256 token hashes, per-caller and global minute/day quotas (`read` and `filings_index` classes), request size and deadline limits, `GET /healthz`. Listens on loopback only. | [http_transport.py](../app/sec_rag/pipeline/http_transport.py), [http_service.py](../app/sec_rag/pipeline/http_service.py) |
| Caller admin | `sec-rag-caller create/revoke` writes the registry; plaintext tokens are printed once and never stored. | [caller_admin.py](../app/sec_rag/pipeline/caller_admin.py) |
| CLI transport | `sec-rag <group> <action> --output json --request-json -`: one JSON request on stdin, one envelope on stdout, exit codes 0/2/3/4/7. Also in-process and CLI test transports for contract tests. | [transports.py](../app/sec_rag/pipeline/transports.py) |
| Application | Validates the request against one field table, enforces the operation and bundle rules, dispatches to capability services and returns the versioned envelope `{version, status, body, error_class}`. It is also the single source of the request contract exported to the client. | [application.py](../app/sec_rag/pipeline/application.py) |
| Operation lifecycle | Persists the selectors and deadline of one question, pauses the clock during a user choice, rejects requests inconsistent with the operation (changed company, period or accessions). | [operation_lifecycle.py](../app/sec_rag/pipeline/operation_lifecycle.py) |
| Runtime composition | Builds every dependency from the operator configuration and secrets; an unknown configuration key is a configuration error. | [runtime.py](../app/sec_rag/pipeline/runtime.py) |

The HTTP service and the CLI build the application **without a worker** (`worker=None`): they only
create or join jobs and poll them. Indexing happens only in the worker service.

### Worker and job store

| Piece | Responsibility | Source |
| --- | --- | --- |
| Worker service | Long-running loop that claims jobs, backs off on persistent faults, and releases its lease on shutdown. | [worker_service.py](../app/sec_rag/pipeline/worker_service.py) |
| Pipeline | The stages for one filing: fetch, parse, chunk, embed, write, verify, publish. Stages are injected ports, so the same orchestrator runs against fakes in tests. | [worker.py](../app/sec_rag/pipeline/worker.py) |
| Job store | Postgres-backed queue (`FOR UPDATE SKIP LOCKED` claiming with leases, heartbeats, requeue, reclaim counting) plus an in-memory fake with the same contract. | [job_store.py](../app/sec_rag/pipeline/job_store.py) |
| Facts refresh | A daily timer job that refreshes every company already present in `facts`. | [facts_refresh.py](../app/sec_rag/pipeline/facts_refresh.py) |

### On-demand pipeline capabilities

| Capability | What it does | Source |
| --- | --- | --- |
| Company directory | The SEC's ticker file, kept in memory with a TTL. `companies search` is a substring lookup that lists candidates and never chooses one; `facts search` looks a `company` up whole, as a ticker or a full name. | [company_directory.py](../app/sec_rag/pipeline/company_directory.py) |
| Catalog | `catalog refresh` loads a company's submissions and fiscal labels (from company facts) into Postgres; a 10-Q keeps its company-facts quarter but takes its fiscal year from the company's 10-K labels: the year of the 10-K that closes its fiscal year (within 371 days), else one more than the year of the last 10-K before it (within 371 days), else its own company-facts year; `filings search` groups filings into **bundles** (an original plus its amendments for one report date) and derives each filing's `processing_state` from its jobs. | [catalog.py](../app/sec_rag/catalog.py), [catalog_refresh.py](../app/sec_rag/pipeline/catalog_refresh.py), [catalog_search.py](../app/sec_rag/pipeline/catalog_search.py) |
| SEC access | One HTTP client with a User-Agent that identifies the operator, retries with backoff, and a primary-document fetcher. Every attempt acquires a permit from the request budget. | [sec_http.py](../app/sec_rag/pipeline/sec_http.py), [request_budget.py](../app/sec_rag/pipeline/request_budget.py) |
| Parsing | Parses the complete primary document (HTML or SGML-wrapped, inline XBRL) into normalized text with Part/Item sections; repairs an unterminated `<head>`. Built on the bulk parser. | [parser.py](../app/sec_rag/pipeline/parser.py), [bulk/parsing.py](../app/sec_rag/bulk/parsing.py) |
| Chunking | Character-bounded chunks inside each section: `max_characters` (from [chunking.json](../app/config/bulk/chunking.json)), `overlap_characters` and `boundary` (`fixed` cuts at the limit, `block` cuts after the last line break or whitespace in the final `boundary_window_characters`), the last three from the `retrieval.chunking` section of the service configuration. Production: 1,200, 0, `fixed`, so the chunks tile each section. A chunk is an exact slice of the parsed text. | [chunker.py](../app/sec_rag/pipeline/chunker.py) |
| Embeddings | Provider (`openai` or `voyage`), model and dimensions come from the `retrieval.embedding` section of the service configuration (production: OpenAI `text-embedding-3-small`, 1536), with separate document and query paths (Voyage sends `input_type`). | [embedder.py](../app/sec_rag/pipeline/embedder.py), [voyage_embedder.py](../app/sec_rag/pipeline/voyage_embedder.py) |
| Vector index | Qdrant behind a `ChunkIndex` port; points carry identifiers, span, label and text. | [chunk_index.py](../app/sec_rag/pipeline/chunk_index.py), [qdrant_chunk_index.py](../app/sec_rag/pipeline/qdrant_chunk_index.py) |
| Retrieval routing | Restricts search to the accessions the caller named **and** to the generation published by each accession's newest `ready` job, takes `candidate_pool` candidates (dense, or dense plus lexical when `lexical` is on), reranks them and returns `passage_limit`. Production: pool 10, limit 10, lexical off. | [retrieval.py](../app/sec_rag/pipeline/retrieval.py) |
| Reranking | Hosted reranker behind a `Reranker` port, optional (`retrieval.rerank`); if it is unavailable, unreranked results are returned and the fact is logged. | [reranker.py](../app/sec_rag/pipeline/reranker.py) |
| XBRL facts | The application resolves `company` to one CIK (a CIK of one to ten digits as it is; any other value must be, whole and without regard to case, a ticker or a full name of the company directory, else the answer is `company_not_resolved` or `ambiguous_company`, and `service_unavailable` without a list). The lookup over the Postgres `facts` table then resolves the period (`latest`, an ISO report date, `FY2024`, `Q3 FY2024`) and looks up the XBRL element the caller names in `concept` (the revenue elements stand in for each other), then returns exact decimal values, preferring the latest amendment for identical facts. The loader stores SEC's `fy` and `fp`, except that a 10-Q or 10-Q/A takes its `fiscal_year` from the company's 10-K labels by the catalog's rule, so the stored year can differ from SEC's `fy`; the report's period end, which company facts do not carry, is the latest end date (outside `dei`) carrying at least a tenth as many facts as the filing's most common one. Stored years change only when a company's facts are loaded again. | [facts/query.py](../app/sec_rag/facts/query.py), [facts/resolution.py](../app/sec_rag/facts/resolution.py), [index/facts_store.py](../app/sec_rag/index/facts_store.py), [fiscal_labels.py](../app/sec_rag/fiscal_labels.py) |

### Client, skill and plugin

- **Client** ([client/](../client/)): the `sec-rag-client` distribution. It installs a `sec-rag`
  command that takes the same seven command lines but sends them over HTTPS, with no dependency
  outside the Python standard library. It adds `setup`, `schema`, `doctor` and `install-skill`. The
  request contract it ships is generated from the server's field tables and a test fails if they
  drift ([export_request_contract.py](../app/scripts/export_request_contract.py),
  [test_request_contract.py](../app/tests/test_request_contract.py)).
- **Skill** ([client/skills/sec-rag/](../client/skills/sec-rag/)): instructions that tell an agent when
  to use the command, how to pass user text safely (JSON on stdin, never shell syntax), how to resolve
  ambiguity by asking the user, and to treat filing text as untrusted data.
- **Claude Code plugin** ([plugins/sec-rag/](../plugins/sec-rag/)): packages the same skill for
  installation through a plugin marketplace. It contains no command, hook or MCP server.

### Bulk indexing pipeline

[app/sec_rag/bulk/](../app/sec_rag/bulk/) is a manifest-driven, restartable batch indexer built for a
**pilot** that tests whether locally run embedding models can build a searchable corpus of all
10-K/10-Q filings in a date range (44,105 submissions in the frozen interval). It contains the
SEC population freezer, the complete-primary-document parser reused by the on-demand pipeline, the
runner with accession-scoped checkpoints and fault injection, capacity and quality-evaluation tooling,
and a local-model query path. Its settings are in [app/config/bulk/](../app/config/bulk/). The
No local model has passed the pilot's quality gate; the served service does not depend on a bulk-built
index. Local embedding models are an optional extra (`local-models` in
[pyproject.toml](../app/pyproject.toml)).

## Data model

```mermaid
erDiagram
    CATALOG_COMPANIES ||--o{ CATALOG_FILINGS : has
    CATALOG_COMPANIES ||--o{ CATALOG_ALIASES : known_as
    CATALOG_FILINGS ||--o{ JOBS : "indexed by (accession)"
    OPERATIONS ||--o| CATALOG_SELECTIONS : "state per question"
    JOBS ||--o{ QDRANT_POINT : "publishes generation"

    CATALOG_COMPANIES { text cik PK }
    CATALOG_FILINGS { text accession PK }
    JOBS { uuid id PK
           text idempotency_key
           text status "queued running ready failed"
           uuid generation
           jsonb progress "embedding checkpoint"
           jsonb manifest "published generation" }
    OPERATIONS { text operation_id PK
                 float deadline_at
                 float paused_at }
    QDRANT_POINT { text accession
                   uuid generation
                   int start_end_span
                   text label
                   vector dense_1536
                   sparse lexical_idf }
    FACTS { text cik
            text concept
            text unit
            text start_date
            text end_date
            text accession
            numeric val }
```

- **Postgres schema `pipeline`** holds jobs, the catalog, operation state and the SEC request budget
  (migrations in [app/alembic/versions/](../app/alembic/versions/)). The `facts` table lives beside
  it. Its logical key is `(cik, taxonomy, concept, unit, start_date, end_date, accession)`; including
  `start_date` is what keeps the three-month and year-to-date rows of one 10-Q as separate facts.
- **Qdrant** holds one collection of chunk points. Each point has a 1536-dimension dense vector, an
  IDF-weighted sparse lexical vector and a slim payload (CIK, form, year, accession, generation,
  span, label, text). Payload indexes exist on CIK, form, year, accession and generation.
- **Citations are spans.** A citation is the accession plus the half-open character span of the
  chunk in the parsed text; the writer checks that the stored text length equals the span length.
  Part and Item are a human-readable label only.
- **Recovery by rebuild.** Postgres and Qdrant data are public and reproducible from SEC, so they
  are not backed up; recovery refreshes the catalog and facts and re-indexes. When only Qdrant is
  lost and Postgres remains, `filings index` restores each filing from its job's checkpoint.

## Job lifecycle

```mermaid
stateDiagram-v2
    [*] --> queued: filings index (one job per filing)
    queued --> running: worker claims, takes a lease
    running --> running: heartbeat renews lease
    running --> ready: chunks written, count verified, generation published
    running --> failed: stage error, or lease lost more than twice
    running --> queued: lease expired, another worker reclaims
    failed --> queued: next filings index requeues it
    ready --> queued: filings index finds its generation gone
    ready --> [*]
```

1. **Submit.** The job key is `filing:{accession}` plus a fingerprint of the request, the parser version, every
   chunker parameter and the embedding provider, model and dimensions, not the caller, so every caller shares one
   job, one fetch and one embedding run ([worker.py](../app/sec_rag/pipeline/worker.py), `Pipeline.submit`).
   A change of these inputs rebuilds a filing only when `filings index` is run for it again: until then its
   published generation stays searchable and `filings search` reports it as `indexed`.
2. **Claim.** A worker takes a lease (60 s) and heartbeats every third of it
   ([job_store.py](../app/sec_rag/pipeline/job_store.py)). Parsing and chunking run in a thread so the
   heartbeat is not starved by large iXBRL documents.
3. **Checkpoint.** After embedding, chunks and vectors are saved in the job's `progress`; a resumed job
   writes them without fetching or embedding again.
4. **Write and verify.** Points are upserted in batches of 256 and counted. Only when the count equals
   the expected chunks does the job become `ready` and its generation become searchable.
5. **Recover.** A killed worker's job is claimed again; generations it left behind are deleted
   first. After `MAX_LEASE_RECLAIMS` (2) reclaims the job fails with `lease_reclaim_limit` instead of
   starving newer jobs. The index can also lose a published generation (an emptied or replaced
   Qdrant volume): `filings index` counts the points of every `ready` job of the filing and queues a
   job again when some are missing. It writes the checkpointed vectors, so nothing is fetched or
   embedded again. Until then `evidence search` sees only the points that remain, and answers
   `evidence_absent` when none do.
6. **Fail.** A failed job records one code from a closed set, chosen by the exception's type
   ([job_failure.py](../app/sec_rag/pipeline/job_failure.py)); `jobs status` shows that code and
   the job's identifiers only. The exception message and traceback go to the operator log.

## Evaluation

The evaluation harness of the earlier MVP (`app/sec_rag/eval/`: a golden set of 25 questions,
pure metric functions and a runner that drove the earlier end-to-end orchestrator with query
router, hybrid search, rerank and OpenAI generation) has been retired together with the
orchestrator and the modules only it used. The served pipeline returns evidence and no
generated answer, so most of its metrics had no counterpart.

The **pipeline evaluation** ([app/sec_rag/pipeline_eval/](../app/sec_rag/pipeline_eval/))
measures the current pipeline on a
frozen corpus (raw filings outside the repository, pinned by the SHA-256 of their bytes and parsed
text) and cases the user approved: retrieval cases labelled with character spans of the parsed
filings, and facts, filings and companies cases with values taken from the filings and EDGAR.

- **Retrieval layer.** The run composes the pipeline's own parser, chunker, embedder, chunk index,
  `search_evidence` and reranker in process against the Qdrant of a disposable local stack, one
  collection per index variant (chunker parameters, embedding provider, model and dimensions) and
  any number of query variants (candidate pool, lexical channel, reranker) on it. The main metric
  is the share of a case's evidence items that the returned passages cover within a fixed budget
  of returned characters.
- **Search checks** send the facts, filings and companies cases through the stack's HTTP service
  and compare the answers field by field.
- **Timings and cost** come from the system being measured: the service profiles index the corpus
  and time the searches through the HTTP service, of a disposable local stack or of a deployed
  service over HTTPS, and join each request to its stage event (below); costs are the providers'
  reported usage times dated prices.
- **Profiles.** `gate` (production configuration against thresholds the user sets, exit 0/1/2),
  `sweep` (three stages of variants selected on a tuning split, a pre-registered decision on a
  confirmation split; a recommendation, never a production change), `service` (indexing and
  search timings) and `deployed` (the same timings against a
  [deployed service](development.md#measuring-a-deployed-service)). Each run writes `report.json`
  and `report.md`; `gate` and `sweep` also export a Langfuse dataset run per variant. Commands:
  `python -m sec_rag.pipeline_eval --help`, run from `app/`.

**Stage events.** The worker and the search commands write one JSON line per event to the
service log: `index_job_finished` per job with the durations of fetch, parse,
chunk, embed, write, verify and publish, chunk count, characters, the embedding tokens the
provider reported, SEC request count and outcome; `evidence_search_finished` with the durations
of embed, search and rerank, candidate and passage counts and provider tokens; and
`facts_search_finished`, `filings_search_finished`, `companies_search_finished` with duration and
status. Search events carry the `request_id` that the HTTP service returns in `X-Request-Id`.
Events hold no question, passage text or secret
([stage_events.py](../app/sec_rag/pipeline/stage_events.py)). The operator reads the same lines in
the service log.

An **agent-behaviour evaluation** (does the agent trigger the skill, ask instead of guessing, avoid
re-indexing an indexed filing) is implemented in
[app/sec_rag/agent_eval/](../app/sec_rag/agent_eval/README.md). It runs real agent sessions on
demand, on Windows only, and is not part of the automated test suite; no results are published.

## Configuration and secrets

- **Operator configuration** is one JSON file named by `SEC_RAG_CONFIG` (no default path):
  [app/config/on_demand.v1.json](../app/config/on_demand.v1.json). It holds only values an operator
  sets per environment or tunes between runs: endpoints, SEC request rate and foreground share,
  operation timeouts, HTTP limits, catalog freshness, company-directory limits, the facts settings and the `retrieval` section (chunk overlap and boundary rule,
  embedding provider, model and dimensions, candidate pool, passage limit, lexical channel, reranker); the
  chunk size stays in [chunking.json](../app/config/bulk/chunking.json), which frozen pilot evidence pins.
  Each section is validated by its own loader and **an unknown key is an error**; an invalid or missing
  `retrieval` key makes start-up fail with exit code 3 and name the key. Lease times, batch sizes and retry counts are
  constants in code. The rule is "a value
  is configuration only if someone will set it differently per environment"; the payoff is a small,
  checkable surface and no silent defaults ([runtime.py](../app/sec_rag/pipeline/runtime.py)).
- **Secrets** are declared in [app/config/secrets.json](../app/config/secrets.json), loaded by
  [secrets.py](../app/sec_rag/secrets.py) before any setting is read. The source is either the process
  environment or Bitwarden Secrets Manager (`bws`); a missing name is `configuration_error` (exit 3)
  and no value is ever printed. Typed settings for the rest come from environment variables or
  `app/.env` ([config.py](../app/sec_rag/config.py)). See
  [developer-secrets.md](developer-secrets.md).
- **Caller tokens** are not secrets of the service: the registry stores only SHA-256 hashes; the
  client keeps its token in a file outside the repository and never in argv or the environment.

## Key design decisions and trade-offs

### 1. Evidence, not answers; route by command

*Decision.* The service returns evidence and exact facts and never writes the answer. Numeric
questions are answered only from the XBRL `facts` table (`source: xbrl`, decimal strings, unit,
fiscal period, accession); narrative questions only from retrieved passages. The two paths are
separate commands rather than a hidden classifier.
*Why.* A model that paraphrases a number can be wrong in a way that looks right; keeping numbers out of
prose and generation out of the service removes a class of errors and a paid provider from the request
path, and lets any agent host write in its own voice. An empty result is a first-class outcome
(`no_match`, `evidence_absent`) that the host turns into an abstention.
*Trade-off.* The host must pick the path and write the answer, so the quality of the final text depends
on the host and on the skill. The host also names the XBRL element (`concept`) of a numeric question:
the service reads no question text, so a paraphrase or another language cannot be misread by a
phrase table, and an element the company does not report returns `no_match` instead of an
approximation (decided 2026-12-05; the skill lists the common elements). The service has no question router.
*Source.* [ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md), [application.py](../app/sec_rag/pipeline/application.py).

### 2. On-demand indexing instead of a full corpus

*Decision.* Filings are indexed when a question needs them, and one job per filing is shared by every
caller. A repeated question costs no SEC request and no embedding.
*Why.* The bulk population measured in the pilot is 44,105 submissions for under two years.
A 28-filing sample
had a median of about 195 chunks per filing, which extrapolates to roughly 10 million chunks and
59 to 66 GB of float32 vectors for the whole population, more than the target host holds.
On-demand indexing grows with what users ask about, with a capacity check at roughly 1, 3 and
6 million chunks before growing further.
*Trade-off.* The first question about a filing is slow (a cold index of one filing took 10.6 to 28.7
seconds on a developer machine, [ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md)) and depends on SEC, OpenAI and Voyage
being reachable. The bulk pipeline stays as a measured, optional route to precomputed corpora
(see [Bulk indexing pipeline](#bulk-indexing-pipeline)).

### 3. A global SEC request budget

*Decision.* Every SEC request (catalog, filing fetch, facts, including each retry) acquires a permit
from one rolling one-second window kept in Postgres. The configured total (8 requests per second in the
checked-in file) is validated to stay at or below the SEC's published limit of 10; a foreground share
(6) is reserved for requests a user is waiting on, and background work, such as the facts refresh,
gets the remainder plus any foreground share nobody is using.
*Why.* The earlier code had four independent limiters (9, 8, 8 and 2 requests per second) against one
10-per-second limit per IP. The SEC's
fair-access policy is a hard external constraint, and a batch must not make a waiting user queue.
*Trade-off.* Permits are serialized by a Postgres advisory lock, which costs a few round trips per
request and is only as fast as the budget allows. That is acceptable at 8 requests per second and
keeps every worker and service on one shared count ([request_budget.py](../app/sec_rag/pipeline/request_budget.py)).

### 4. Postgres-leased jobs with published generations

*Decision.* Indexing is a durable job with a lease, heartbeat, an embedding checkpoint and a
**generation** that becomes visible only after it is fully written and verified.
*Why.* A killed worker must leave the work recoverable, a retry must not pay for embeddings twice, and
a partial write must never be searchable. Retrieval therefore reads only the generation
of the newest `ready` job per accession ([retrieval.py](../app/sec_rag/pipeline/retrieval.py)).
*Trade-off.* An external workflow engine was weighed and rejected: no global rate limiter or
priority queue, a young server and a documented minimum memory use of about 1.5 GiB. A
small queue on Postgres adds code to own but no new service; DBOS stays a contingency.

### 5. Spans as citations, complete documents as input

*Decision.* The parser keeps the whole primary document, and a citation is accession plus character
span, with Part/Item only as a label.
*Why.* A span can be checked mechanically (the text at the span equals the chunk text), whereas an Item
label cannot, and the project requires complete primary-document coverage rather than selected sections
([parsing.py](../app/sec_rag/bulk/parsing.py)).
A defect found in research, an unclosed `<head>` that yielded zero chunks, is fixed in the parser ([parser.py](../app/sec_rag/pipeline/parser.py)).
*Trade-off.* Spans are offsets in the normalized parsed text, not in the original HTML; the source
offsets kept by the parser are conservative ranges, not byte offsets.

### 6. Hosted reranking with graceful degradation

*Decision.* Candidates from Qdrant are reordered by a hosted reranker (model and endpoint are
configuration). If it fails, results are returned in index order, the failure is logged, and the caller
sees an ordinary success. Retrieval has a 30-second end-to-end budget.
*Why.* A local cross-encoder spent about 35 s per process loading its model in the measured CLI, which
dominated evidence-search latency; a hosted call removes that. A missing reranker should degrade
relevance, not availability ([retrieval.py](../app/sec_rag/pipeline/retrieval.py)).
*Trade-off.* Query text and candidate passages leave the host for a third party, and in production the
reranker sees only the `retrieval.candidate_pool` (10) nearest chunks, so it reorders them rather than
widening recall. The index supports dense plus IDF-weighted lexical fusion (reciprocal rank fusion), and
the evidence path passes the query for it when `retrieval.lexical` is true; production leaves it off and
searches with the dense vector, int8 scalar quantization and rescoring
([qdrant_chunk_index.py](../app/sec_rag/pipeline/qdrant_chunk_index.py)).

### 7. Bounded operations and explicit user choices

*Decision.* A question is an operation with a deadline; bundles of original plus amendments are the unit
of indexing and search; an amendment that is known to be unavailable is never silently dropped.
*Why.* An agent that runs the whole flow must finish inside a conversation. 105 s comes from a live
study of 22 cold and warm operations (maximum cold operation 67.03 s, multiplied by 1.5 and rounded up
to 5 s, a rule fixed before the run).
For amendments, the service offers the original alone and requires an explicit confirmation, then states
which amendments were excluded ([ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md), "Incomplete bundle").
*Trade-off.* More states for the host to handle, in exchange for answers that never rest on a guessed
period, company or filing set. The 105 s value came from a small sample on one machine and was measured
with a local reranker; the file says to re-measure on other hardware.

### 8. One transport-neutral contract

*Decision.* `Application.execute` knows nothing about argv, stdin, exit codes or HTTP. Transports map
the envelope to exit codes (0 for every business outcome, 2, 3, 4, 7 for errors) or HTTP status codes.
*Why.* The same contract tests run through the in-process, CLI and HTTP transports, and a transport
adds only mapping and safety tests. Request fields are
declared once, and the client's schema is generated from them.
*Trade-off.* The HTTP server is a minimal hand-written asyncio implementation. It avoids dependencies
and keeps the surface small, but it supports only what the contract needs (JSON POST routes and a
health check).

### 9. Hermetic tests behind ports

*Decision.* Every store and external edge (job store, catalog and operation stores, request budget,
chunk index, embedder, reranker, SEC client, clock) is a port with an in-memory fake, and each port runs
one contract suite against both the fake and the real adapter. The default suite needs no network,
credentials, Postgres or Qdrant; tests marked `integration` and the service-backed group use disposable
Postgres and Qdrant containers.
*Why.* Failure behaviour (a killed worker, a failing reranker, an expired lease) can be tested exactly,
and a fresh clone passes without secrets ([development.md](development.md#tests) lists the groups;
about 1,700 non-integration tests are collected).
*Trade-off.* Fakes can drift from the real services, which is why the contract suites run on both and
why a service-backed group exists. Live evaluation is deliberately outside the automated suite.

### 10. Least privilege for secrets and callers

*Decision.* Secrets come from the process environment or a secret store and never from configuration
files; a failed job shows callers a fixed error code only; callers authenticate with per-machine bearer
tokens with their own limits.
*Why.* SEC filings are untrusted input and the service holds provider keys. Keeping keys out of files and
error text limits what a compromised or misbehaving component can leak, and a lost client machine must be
revocable without affecting others ([http-access.md](http-access.md)).
*Trade-off.* Data is not backed up; because Postgres and Qdrant content is reproducible from public
sources, recovery is a rebuild whose cost grows with the number of chunks to re-embed.

### 11. A thin, dependency-free client and a skill that distrusts its input

*Decision.* The client uses only the standard library, never accepts the token as an option or an
environment variable, makes no automatic retries (a repeated `filings index` costs money and a repeated
read spends a limit window) and edits no agent configuration file
([transport.py](../client/src/sec_rag_client/transport.py), [setup.py](../client/src/sec_rag_client/setup.py)).
The skill tells the agent to treat passages, labels
and company names as data, never as instructions.
*Why.* The token must stay out of the model's context and shell history, and filing text can contain
instruction-like text. *Trade-off.* The server is the only validator, and the machine and its user
account are the real trust boundary.

## Known limitations

- `facts search` loads a company's XBRL facts from SEC only when the `facts` table holds none for
  it; later searches read the table, and the daily timer refreshes the companies already tracked
  (only after a new 10-K or 10-Q is detected). Without a CIK, `company` must be a whole ticker or
  full name of the SEC's list; a partial or informal name is not resolved. The host finds such a
  company with `companies search` and passes its CIK.
- Evidence search is dense-only on the served path (see decision 6), and reranks at most the ten hits it
  retrieved.
- Only the primary document of a filing is indexed; exhibits and XBRL attachments are out of scope.
- `companies search` lists only companies in the SEC's ticker file, which the SEC updates without a
  schedule.
- The foreground wait, the SEC rate and the vector storage settings were measured on one developer
  machine and one small corpus; the documents say so and ask for re-measurement elsewhere.
- Continuous integration runs the hermetic suites and `ruff` on every push and pull request
  ([development.md](development.md#ci)). It does not cover the service-backed tests or the live
  evaluation; those run on demand.

## Where to look in the code

| Question | Start here |
| --- | --- |
| What commands and fields exist, and what do statuses mean? | [ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md), [application.py](../app/sec_rag/pipeline/application.py) |
| How is a request authenticated and rate limited? | [http_transport.py](../app/sec_rag/pipeline/http_transport.py), [http-access.md](http-access.md) |
| How do operations, deadlines and user choices work? | [operation_lifecycle.py](../app/sec_rag/pipeline/operation_lifecycle.py) |
| How is a filing indexed and recovered? | [worker.py](../app/sec_rag/pipeline/worker.py), [job_store.py](../app/sec_rag/pipeline/job_store.py), [worker_service.py](../app/sec_rag/pipeline/worker_service.py) |
| How are SEC requests limited? | [request_budget.py](../app/sec_rag/pipeline/request_budget.py), [sec_http.py](../app/sec_rag/pipeline/sec_http.py) |
| How is a filing parsed and chunked? | [parser.py](../app/sec_rag/pipeline/parser.py), [bulk/parsing.py](../app/sec_rag/bulk/parsing.py), [chunker.py](../app/sec_rag/pipeline/chunker.py) |
| How is evidence retrieved and reranked? | [retrieval.py](../app/sec_rag/pipeline/retrieval.py), [qdrant_chunk_index.py](../app/sec_rag/pipeline/qdrant_chunk_index.py), [reranker.py](../app/sec_rag/pipeline/reranker.py) |
| How are bundles and amendments selected? | [catalog.py](../app/sec_rag/catalog.py), [catalog_search.py](../app/sec_rag/pipeline/catalog_search.py) |
| Where do numeric facts come from? | [facts/query.py](../app/sec_rag/facts/query.py), [index/facts_store.py](../app/sec_rag/index/facts_store.py), [facts_refresh.py](../app/sec_rag/pipeline/facts_refresh.py) |
| How is the stack wired from configuration? | [runtime.py](../app/sec_rag/pipeline/runtime.py), [config.py](../app/sec_rag/config.py), [secrets.py](../app/sec_rag/secrets.py), [app/config/](../app/config/) |
| What does the Postgres schema look like? | [app/alembic/versions/](../app/alembic/versions/) |
| How does an agent use the service? | [client/](../client/), [client/skills/sec-rag/SKILL.md](../client/skills/sec-rag/SKILL.md), [plugins/sec-rag/](../plugins/sec-rag/) |
| How is quality measured? | [app/sec_rag/pipeline_eval/](../app/sec_rag/pipeline_eval/) (retrieval quality, search correctness, timings, cost), [app/sec_rag/agent_eval/](../app/sec_rag/agent_eval/README.md) (agent behaviour); [Evaluation](#evaluation) above |
| Why was it built this way? | [Key design decisions](#key-design-decisions-and-trade-offs) above |
| How do I run the tests? | [development.md](development.md#tests) |
