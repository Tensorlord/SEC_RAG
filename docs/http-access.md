# HTTP caller access

The HTTP service listens on `127.0.0.1` and the port of the `http` section of the configuration
file named by `SEC_RAG_CONFIG` (`app/config/on_demand.v1.json`: `8080`). The same section holds the
body-size limit, the request deadline, the caller-registry path and the global limits; they are
validated when the service starts. The listen host is the constant `127.0.0.1` in code, not a
setting, so the service is reachable from another machine only through something you put in front of
it (a reverse proxy that terminates TLS, for example). The service uses no extra Python packages.

## Caller tokens

Each caller sends `Authorization: Bearer <token>`. The registry contains only the caller name, a
SHA-256 hash of the generated high-entropy token, and that caller's `read` and `filings_index`
minute/day limits. SHA-256 is sufficient because the command generates 256 bits of token entropy.
Registry changes are noticed by a file metadata check on each authenticated request and loaded
without restarting the service. Revoke a caller immediately with the admin command; the plaintext
token is printed only by `create` and is never logged.

### The admin command

`sec-rag-caller` writes the registry. Run it as the user that runs the HTTP service, with the same
configuration file:

```sh
sec-rag-caller --config <config file> create \
  --name demo --read-per-minute 20 --read-per-day 300 \
  --filings-index-per-minute 2 --filings-index-per-day 10
```

Run it as the service's own user. A run as another user, root for example, replaces the registry
with a file that only that user can read; the service then can no longer read it and rejects every
caller until the file's owner is restored.

The caller name must match `[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}`. `create` exits with code 3 when the
name is already registered; `revoke` exits with code 3 when the name is not registered. Nothing is
written in either case.

`create` prints the plaintext token once on standard output, so send it straight into a file with
restricted permissions or clear the terminal scrollback after copying it. The person who receives
the token enters it on their machine with `sec-rag setup` (the hidden prompt, or `--token-stdin`),
never through an agent or in an agent's conversation; after a revocation they enter the new token
with `sec-rag setup --replace-token`.

The registry path is relative to the configuration file unless configured as absolute (the checked-in
configuration says `../data/callers.json`). The admin command creates the registry with mode `0600`
on POSIX systems. Revoke a caller with:

```sh
sec-rag-caller --config <config file> revoke --name demo
```

A caller created for a one-off check is revoked with this command afterwards.

Limits use fixed UTC epoch minute and day windows. `read` covers all commands except
`filings index`; `filings_index` covers that command. Each request must pass both its caller limits
and the corresponding global ceiling.

## Routes and responses

Send the same command-specific JSON request body used by the CLI to one of these routes. The `/v2`
of a route is the request contract version the request is written for (see
[ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md), "Requests"). A command route of another version, such as
`POST /v1/facts/search` from client 0.2.0, is answered 400 `invalid_request` with the fixed message
`This service accepts request contract version 2 only. Update the sec-rag client to 0.3.0 or later.`
before the token is checked:

| Route | Command |
| --- | --- |
| `POST /v2/filings/search` | `filings search` |
| `POST /v2/catalog/refresh` | `catalog refresh` |
| `POST /v2/filings/index` | `filings index` |
| `POST /v2/jobs/status` | `jobs status` |
| `POST /v2/evidence/search` | `evidence search` |
| `POST /v2/facts/search` | `facts search` |
| `POST /v2/companies/search` | `companies search` |

Responses keep the versioned application envelope. Business outcomes use HTTP 200; invalid requests
use 400, authentication failures 401, exhausted limits 429, configuration or internal errors 500,
and an unavailable company directory 503 (`service_unavailable`, only `companies search` and
`facts search`; a `facts search` by CIK does not read the directory). Error
bodies contain generic messages, not paths, secrets or stack traces. Requests exceeding the
configured size limit receive 400. The request deadline is 95 seconds in the checked-in
configuration.

A time field in a response, such as `deadline`, is wall-clock time in Unix epoch seconds. `deadline`
is returned in the body of `filings search` results (with `operation_id`) and of
`needs_user_choice` results of other operation commands: `catalog refresh` with
`ambiguous_company`, and the `bundle_incomplete` offer of `filings index` or `evidence search`. Their
other bodies, and those of `jobs status`, carry none. `companies search` is the exception to the
epoch rule: its `catalog_fetched_at` is an ISO 8601 UTC time such as `2026-11-20T09:15:03Z`.

## Client requirements

Every client should send its own `User-Agent` header that names the client. A proxy or CDN in front
of the service may block default client identities (for example the default `Python-urllib/3.x`
`User-Agent`) with its own 403, which is a client identity problem and not an authentication
failure (those are HTTP 401). The `sec-rag` client sets its own `User-Agent`.

`GET /healthz` needs no token and returns only the liveness status. It does not check Postgres,
Qdrant or external providers.
