# sec-rag-client

The `sec-rag` command for agents and people on a developer machine. It takes the same seven command
lines as the server CLI described in [ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md), sends each request over
HTTPS to the deployed SEC RAG service with a bearer token, and prints the service's response
envelope as one line. It needs no database, no vector store and no API keys, and it has no
dependency outside the Python standard library (Python 3.11 or newer).

Besides the seven commands it has four client-only commands: `setup`, `schema`, `doctor` and
`install-skill`.

This document is the user guide. How the client fits into the system, and why it is built this way,
is in [docs/architecture.md](../docs/architecture.md#client-skill-and-plugin).

## Quick start

You need Python 3.11 or newer, [pipx](https://pipx.pypa.io/) and `git` on the machine, and two
values from the operator who runs the service: its address and the token for your machine.

```sh
pipx install "git+https://github.com/Tensorlord/SEC_RAG.git#subdirectory=client"
sec-rag setup
```

To install from a fork, replace `Tensorlord/SEC_RAG` with its repository. Run `pipx ensurepath` once
and open a new shell if `sec-rag` is not found after the install.

`sec-rag setup` asks for the service address, then for the token with nothing echoed. It writes the
configuration and the token file under `~/.config/sec-rag/`, installs the agent skill for every
agent it finds in your home directory, checks the service with one request and prints one JSON
result object. Exit code 0 and `"ok": true` mean that the client works; any other exit code is
explained in [the `setup` section](#setup) below. Run it again at any time: it updates instead of
failing, it offers the address and the token it already has as defaults (Enter keeps them), and a
rerun that keeps both changes no byte of the configuration or the token file.

Three rules hold for `setup`:

- **Run it yourself, in your own terminal.** An agent must not run it, and the agent skill never
  does. The token is typed into the hidden prompt (or piped in with `--token-stdin` for an
  unattended machine), so it never passes through an agent's conversation or tool output.
- **The token is never an option.** There is no option and no environment variable that carries it,
  so it cannot reach your shell history or a process listing.
- **It changes no agent file.** It never edits `AGENTS.md`, `CLAUDE.md`, settings, hooks, a shell
  profile or the environment, and it deletes nothing. In an agent's directory it writes only the
  skill directory described under [`install-skill`](#install-skill).

The sections Install, Configuration and Token file below are the manual path: the same result,
step by step, for a machine where you do not want `setup` to write the files, or a non-default
location.

## Two distributions install a `sec-rag` command

The server distribution (`sec-rag`, in `app/`) and this client distribution (`sec-rag-client`) both
install an entry point named `sec-rag`. Never install both into one Python environment.

- Install the client into its own `pipx` environment (below). Install the server distribution only
  into a development environment, where its `sec-rag` wins on `PATH` only while that environment is
  activated.
- The first `sec-rag` on `PATH` is the one that runs. Prove which one it is with `--version`:

  ```sh
  sec-rag --version
  ```

  The client prints `sec-rag-client <version>` and exits 0. The server command has no `--version`
  option and rejects it with exit 2. The agent skill runs this check first and stops when the answer
  does not start with `sec-rag-client`.

## Install

The client is installed with [pipx](https://pipx.pypa.io/), which gives it its own environment and
puts `sec-rag` on `PATH` (run `pipx ensurepath` once and open a new shell if it is not found).

From a checkout of this repository:

```sh
pipx install ./client
```

From a built wheel (`python -m build --wheel` in `client/` writes it to `client/dist/`):

```sh
pipx install client/dist/sec_rag_client-<version>-py3-none-any.whl
```

To upgrade, run the same command again with `pipx install --force`. To remove the client, run
`pipx uninstall sec-rag-client`.

Check the installation:

```sh
sec-rag --version
sec-rag schema
```

Neither command reads the configuration or contacts the service.

## Configuration

The client reads one JSON configuration file. `sec-rag setup` writes it; you can also write it by
hand. Keep it outside any repository.

- **Default location.** `~/.config/sec-rag/client.json`, the same relative path on Linux, macOS and
  Windows. The home directory is `USERPROFILE` on Windows and `HOME` elsewhere (else the
  platform's home directory) and must be absolute. `XDG_CONFIG_HOME` and the Windows `%APPDATA%`
  directory are not consulted: a roaming profile could copy the token to other machines.
- **Override.** When the environment variable `SEC_RAG_CLIENT_CONFIG` is set and not empty, it
  must hold the **absolute** path of the file, and that file is used and no other: a missing file
  there is an error and never falls back to the default. A relative path is a
  `configuration_error` (exit 3), and no request is sent.
- **Nothing found.** With the variable unset (or empty) and no file at the default location the
  message is ``no client configuration found; run `sec-rag setup` to create it`` (exit 3).

```json
{
  "version": 1,
  "base_url": "https://sec-rag.example.invalid",
  "token_file": "/home/<user>/.config/sec-rag/token",
  "request_timeout_seconds": 120
}
```

| Key | Meaning |
| --- | --- |
| `version` | The configuration format version; must be the number `1`. |
| `base_url` | The service's address, without a query or credentials. Give the service root without `/v2`: the client adds `/v2/<group>/<action>` itself, and the service serves those routes at its root. A path is right only when a reverse proxy in front of the service maps it to that root; a wrong path makes every command fail with exit 2 and `doctor` report it (exit 3). It must use `https`; plain `http` is accepted only for a loopback host (`localhost` or a loopback IP address such as `127.0.0.1`), for example a local test service. Certificate and host name verification are always on and cannot be disabled. The operator gives you this value. |
| `token_file` | The **absolute** path of the token file (below). A relative path is a `configuration_error`, so that the file found does not depend on the working directory of the agent that runs the command. |
| `request_timeout_seconds` | A positive number: the total time one request may take, connect to last byte. `filings index` waits inside the service, whose request deadline is 95 seconds in the checked-in service configuration ([docs/http-access.md](../docs/http-access.md)); choose a larger value, or that wait ends as exit 7. |

All four keys are required. An unknown key, a wrong `version` or a file that is not one JSON object
is a `configuration_error`. The messages name only the key, never its value.

The file is JSON, so on Windows write paths with forward slashes (`C:/Users/<user>/...`) or double
every backslash.

Set the variable only for a location other than the default, in the shell that starts the agent:

```sh
export SEC_RAG_CLIENT_CONFIG=/home/<user>/.config/sec-rag/client.json
```

```powershell
$env:SEC_RAG_CLIENT_CONFIG = "C:\Users\<user>\.config\sec-rag\client.json"
```

## Token file

The token file holds the caller token on one line (a trailing line end and a UTF-8 byte order mark
are accepted) and nothing else, at most 64 KiB. The file is read again on every call, so replacing
the token needs no restart. `sec-rag setup` creates it as `~/.config/sec-rag/token` (on POSIX with
mode 0600 from the start). By hand, create it with an editor, store it outside any repository, and
restrict it to your user account (for example `chmod 600` on POSIX).

The token never appears in a command line, in the environment, in stdout, stderr or logs. It is sent
only in the `Authorization` header of the request.

**One token per client machine.** The operator creates it on the service host with
`sec-rag-caller create`, named after the machine
([docs/http-access.md](../docs/http-access.md)), and every agent on that machine uses
it. The machine and its user account are the unit of trust and of revocation: a lost machine loses
its token and the others keep working. An agent that runs as the same user can read the token file,
so the token is not hidden from it. The caller's limits are shared by everything on the machine, and
a runaway agent can exhaust them; that shows as exit 6.

## Commands

The seven commands take exactly one JSON request object on stdin, and exactly the two options shown;
`--request-json` accepts only `-`.

```sh
sec-rag <group> <action> --output json --request-json -
```

`filings search`, `filings index`, `catalog refresh`, `jobs status`, `evidence search`,
`facts search` and `companies search`. The request fields, the statuses and the workflow are in
[ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md); the same request goes to the service as
`POST <base_url>/v2/<group>/<action>`, where `v2` is the request contract version of the shipped
`contract.json`. A service that speaks another version answers exit 2, `invalid_request`, with a
fixed message naming the version it accepts (from a service of version 2:
`This service accepts request contract version 2 only. Update the sec-rag client to 0.3.0 or later.`). The client checks only that stdin is one JSON object; the
service validates the fields. It never retries: a repeated `filings index` costs money and a
repeated read spends a limit window, so the caller decides, guided by the exit code and by
`jobs status`.

The examples in `--help` pipe the request with `echo '<json>' | sec-rag ...`, which is POSIX shell
syntax. Do not build a request inside shell quoting on Windows: write it to a file and feed the
file to the command on stdin.

```sh
sec-rag filings search --output json --request-json - < request.json
```

```powershell
cmd /c "sec-rag filings search --output json --request-json - < request.json"
```

In Git Bash on Windows use the first form, without `cmd /c`: `cmd /c "..."` there starts an interactive `cmd` that waits for input.

In Windows PowerShell 5.1 do not pipe `Get-Content` into the command. It re-encodes the text, so a
request such as `{"company": "Nestlé"}` reaches the client as `Nestl?` or as garbage, and the
command still exits 0 with an answer for a different company. `cmd /c` with `<` hands the file's
bytes over unchanged. Keep the request file in the working directory, with a name without spaces.

The answer is one line on stdout, the service's envelope
`{"version": 1, "status": ..., "body": {...}, "error_class": ...}`. When the client cannot get an
envelope from the service it makes one itself, with `error_class` and a fixed message.

### `companies search`

`companies search` finds a company's CIK from a part of its name or from a ticker. It exists
because the other commands take a ticker, a full name or a CIK, and a person or an agent often has
only a few words of a name. It is a lookup in the SEC's list of companies with a ticker, which the
service downloads from the SEC and keeps in memory for a set time (a day in the checked-in
configuration); it takes one request of the caller's
read limit and starts no operation.

```sh
sec-rag companies search --output json --request-json - < request.json
```

The request is one JSON object with the one field `query`, a string of at most 200 characters, for
example `{"query": "acme harbor"}`. The answer is the service's envelope with status `ok` and exit
0, also when nothing matches:

```json
{"version": 1, "status": "ok", "body": {"matches": [{"cik": "0001234567", "name": "Acme Harbor Inc.", "tickers": ["ACMH"]}], "total_matches": 1, "truncated": false, "catalog_fetched_at": "2026-11-23T10:00:00Z"}, "error_class": null}
```

- `matches` lists entries with a 10-digit `cik`, the SEC's `name` unchanged and the `tickers`, in the
  SEC file's order. The order is not a ranking and the service never decides which company is
  meant: the caller chooses and passes the `cik`, not the ticker, to the other commands.
- A query matches an entry when every word of it, lower-cased and with punctuation read as a blank,
  is a substring of the entry's name or of one of its tickers. Words are not joined or split
  (`oreilly` does not find "O'Reilly", `o reilly` does), and a ticker that has a hyphen such as
  `BRK-B` is found by the part before the hyphen, not as a whole.
- The service returns at most a fixed number of entries (25 in the checked-in configuration).
  `total_matches` counts every matching entry and `truncated` is `true` exactly when some are not in
  `matches`: read those two fields, not the number of rows.
- `catalog_fetched_at` is the UTC time of the service's last download of the SEC file; the file
  changes without a schedule and is not guaranteed complete, so a company may be missing.

A request that the service refuses is `invalid_request` (exit 2) with one of four fixed messages,
one for each cause: the request is not one object with only `query`, a string; the query is longer
than 200 characters; it holds a character that cannot be printed inside the text; it has no letter
or digit to search for. The messages are listed in [ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md#company-lookup).
A tab or a line break at the beginning or end of the query is trimmed and does not make it invalid.

**A service that is not yet updated** has no `companies search` route and answers the unknown route
with its fixed rejection text. For this command only, the client turns that answer into its own
envelope, `service_unavailable`, with the message `The service does not answer companies search. Its
operator may need to update it; sec-rag doctor checks the base_url path.`, and exits 7. Every other
`invalid_request` answer is printed unchanged with exit 2. The same text also answers a wrong
`base_url` path, so the message names both causes; `sec-rag doctor` tells them apart.

`sec-rag doctor` does not probe `companies search`: it still sends one request, to `jobs status`.
A service that is not yet updated therefore passes `doctor` and shows itself at the first
`companies search`.

### Exit codes

| Code | `error_class` | Meaning |
| --- | --- | --- |
| 0 | none | Any envelope without `error_class`: every business status, including `timeout`. |
| 2 | `invalid_request` | The request was rejected: stdin is empty or not one JSON object (no network call), or the service rejected a field. Also a command-line usage error. |
| 3 | `configuration_error` | The client configuration or the token file cannot be used (no network call); also the service answered `configuration_error` (its own configuration is broken: tell the operator). |
| 4 | `internal_error` | The client or the service failed unexpectedly, or answered an error class this client does not know. |
| 5 | `authentication_error` | The service rejected the token (revoked or wrong). |
| 6 | `rate_limited` | The caller's request limit is reached; wait for the next minute window and do not loop. |
| 7 | `service_unavailable` | The service could not be reached, the connection or TLS failed, the request timed out, or the answer was not exactly one envelope (including a redirect or an answer over 4 MiB). Also the service's own answer when its company directory is unavailable, for `companies search` and for a `facts search` whose `company` is not a CIK, and the client's message that the service does not answer `companies search`. |

Exit codes 2, 3 and 4 and the business statuses are those of the server CLI, so
[ON_DEMAND_CLI.md](../ON_DEMAND_CLI.md) applies to both.

## `setup`

`sec-rag setup` is the quick start of this document as one command: it takes the two values only a
person can supply, the service address and the caller token, and does the rest.

```sh
sec-rag setup
sec-rag setup --base-url https://sec-rag.example.invalid --token-stdin < token.txt
sec-rag setup --replace-token
sec-rag setup --target claude --request-timeout-seconds 180
```

The first line asks for both values. The second needs no terminal: the token is the first line of
stdin, here read from a file that only you can read. The third replaces the token of an existing
setup. The last one installs the skill for Claude Code only and sets the request timeout.

| Option | Meaning |
| --- | --- |
| `--base-url URL` | The service address, with the rules of `base_url` in [Configuration](#configuration): `https` (plain `http` only for a loopback host), no credentials, query or fragment, the service root without `/v1`. Without the option: on a terminal a prompt that offers the address of an existing valid configuration as the default (Enter keeps it); without a terminal the address of an existing valid configuration is kept; otherwise exit 2. |
| `--token-stdin` | Read the token from the first line of stdin (a trailing line end or a byte order mark is accepted, at most 4096 characters). On a terminal the hidden prompt is used instead, because reading a line from a terminal would echo it. |
| `--replace-token` | Replace an existing token. It needs a new token from the hidden prompt or from `--token-stdin`; on a terminal, an empty answer is exit 2. |
| `--request-timeout-seconds N` | A positive number, written as `request_timeout_seconds`. Without it an existing configuration keeps its value and a new one gets 120. |
| `--target agents\|claude` | Install the skill for this agent only. Repeatable. Without it, setup installs for every agent it finds (see [`install-skill`](#install-skill)). |
| `--no-skill` | Do not install the skill. Use it with the Claude Code plugin, so that only one copy of the skill is loaded. |

There is no option and no environment variable that carries the token.

**Prompts.** With a terminal on stdin, setup prompts on stderr: `Service base URL [<existing>]: `
(visible; Enter keeps the existing address) and `Caller token (input is hidden; Enter keeps the
existing token): ` (nothing echoed). An empty answer with nothing to keep is exit 2. Prompts and
messages go to stderr; stdout holds only the result object.

**The token.** It must be one token of the RFC 6750 grammar (letters, digits and `. _ ~ + / = -`),
which is what `sec-rag-caller create` prints. A token that violates it is exit 2 and is not
echoed. An existing token file that is missing, unreadable or not one token counts as absent. A
valid existing token is kept unless replacement is asked for:

| Situation | Result |
| --- | --- |
| Terminal, Enter at the token prompt | The existing token is kept (`keep`). |
| Terminal, a typed token | The token is written (`create`, or `replace` when one existed). |
| No terminal, `--token-stdin`, no existing token | The token is written (`create`). |
| No terminal, `--token-stdin`, existing token, no `--replace-token` | Exit 2, nothing changed. |
| No terminal, `--token-stdin` with `--replace-token` | The token is replaced. |
| No terminal and no `--token-stdin` | The existing token is kept; with none, exit 2. Setup never reads a secret from a pipe it was not told about. |
| `--replace-token` with no token source (no terminal and no `--token-stdin`) | Exit 2. |

Replacing a token with the one already stored reports `keep` and leaves the file as it is.

**What it writes**, and nothing else:

- the configuration file: `~/.config/sec-rag/client.json`, or the file named by
  `SEC_RAG_CLIENT_CONFIG` (the result's `source` says which), with exactly the four keys and an
  absolute `token_file`;
- the token file: the `token_file` of an existing valid configuration, else `token` next to the
  configuration file, one line, on POSIX created with mode 0600;
- the directories above them that it has to create (POSIX mode 0700); a missing parent of a
  custom `token_file` is exit 1;
- the skill directories of [`install-skill`](#install-skill), never with `--force`: a directory the
  client did not create is reported as `refused` and left alone.

Each file is written to a temporary file and renamed over the target, token first and
configuration second, so an interrupted run leaves a complete old or new file and never a
configuration that names a missing token file. An existing valid configuration is updated in
place and keeps its `token_file` and `request_timeout_seconds` unless an option changes them; one
that does not load is refused (exit 1, nothing changed): fix or delete it.

**What it never does.** It never edits `AGENTS.md`, `CLAUDE.md`, settings, hooks, a shell profile
or the environment. It deletes nothing and never passes `--force`. It never prints the token, the
service address or text taken from the service.

**The result.** After the files it installs the skills and makes the one request of `sec-rag
doctor` against the written configuration. Stdout is one JSON line, also when setup fails:

```json
{"version": 1, "client_version": "0.3.1", "ok": true, "configuration": {"action": "create", "path": "/home/<user>/.config/sec-rag/client.json", "source": "default"}, "token": {"action": "create", "path": "/home/<user>/.config/sec-rag/token", "protection": "owner_only"}, "skills": [{"target": "claude", "action": "create", "directory": "/home/<user>/.claude/skills/sec-rag"}], "doctor": {"version": 1, "transport": "remote", "client_version": "0.3.1", "configuration_loads": true, "token_file_readable": true, "service_reachable": true, "token_accepted": true, "problem": null}, "problem": null}
```

`ok` is true exactly when the exit code is 0. `configuration.action` is `create`, `update` or
`keep`; `token.action` is `create`, `keep` or `replace`; `protection` is `owner_only` on POSIX and
`inherited` on Windows, where the file keeps the permissions of your profile directory, which Python
cannot tighten without an external tool. Each entry of `skills` has `action` `create`, `update`,
`refused` or `failed`. No agent found is not a failure: `skills` is then empty and a hint on stderr
names `--target` and the plugin. `configuration`, `token` and `doctor` are `null` when a step
before them failed. `problem` is a fixed text or `null`. A script reads the object, a person reads
`problem`.

A step that fails does not undo the earlier ones: the files setup wrote stay, because a rollback
could destroy the token that was there before, and a rerun is safe.

### `setup` exit codes

| Code | Meaning |
| --- | --- |
| 0 | Every step succeeded: files written or kept, skills installed (or none found), the check passed. |
| 1 | A local step was refused or failed: the existing configuration is not valid, the home directory is unusable, a file or directory cannot be written, or, when the check passed, a skill target was refused or failed. |
| 2 | A usage or input error, with nothing written: an unknown option, a missing or invalid address or token, `--token-stdin` with an existing token and no `--replace-token`, `--replace-token` without a token source, a relative path in `SEC_RAG_CLIENT_CONFIG`. An unknown option or a bad option value prints the usage on stderr and no result object. |
| 3, 4, 5, 6, 7 | The code of the failed check, exactly as for [`doctor`](#doctor). When a skill target was also refused, the check code is returned. |

`sec-rag setup --help` prints the same syntax, prompts, files and exit codes. `sec-rag --help`
lists the command.

## `schema` and `--help`

`sec-rag schema` prints the request contract of all seven commands as one JSON line: for each command
the required fields, and every field with its type, enumeration or pattern. `sec-rag schema <group>
<action>` prints the same shape for one command. A command that does not exist is a usage error
(exit 2). The contract is generated from the tables the service validates with; neither form reads
the configuration or contacts the service.

`sec-rag <group> <action> --help` prints the syntax, one example request, the statuses that command
can return and the exit-code table.

## `doctor`

`sec-rag doctor` checks the setup with one real request to the service and prints one JSON object:

```json
{"version": 1, "transport": "remote", "client_version": "0.3.1", "configuration_loads": true, "token_file_readable": true, "service_reachable": true, "token_accepted": true, "problem": null}
```

`configuration_loads`, `token_file_readable`, `service_reachable` and `token_accepted` are `true`
or `false`, or `null` when an earlier check failed and this one was not made. `problem` is a fixed
text or `null`; it never holds a host, a path, a token or text taken from the service.

The token is checked by one request to `jobs status` with an empty object: a valid token is
answered with `invalid_request` and the service's validation message for the missing fields, a bad
one with `authentication_error`. It costs one read of the caller's limit. A `rate_limited` answer
counts as an accepted token, because the service checks the token first.

The service checks the route before the token. When `base_url` has a wrong path (for example it
ends in `/v1`), the service answers `invalid_request` with its fixed unknown-route message whatever
the token is, so `doctor` reports a `problem` about `base_url`, leaves `token_accepted` `null`
(not checked) and exits 3. Any other `invalid_request` answer is not taken as an accepted token
either: it is reported as exit 4.

| Exit code | Meaning |
| --- | --- |
| 0 | Every check passed. |
| 3 | The configuration or the token file cannot be used (`configuration_loads` or `token_file_readable` is `false`), or the service does not serve its routes at the `base_url` path (`service_reachable` is `true`, `token_accepted` is `null`). |
| 5 | The service rejected the token (`token_accepted` is `false`). |
| 6 | The caller's request limit is reached (`token_accepted` is `true`). |
| 7 | The service is unreachable: connection or TLS failure, timeout or an answer that is not an envelope (`service_reachable` is `false`). |
| 4 | Anything else. |

These are the codes of the exit-code table above: a failed `doctor` tells you which `error_class` the
seven commands would return, except for a wrong `base_url` path, where `doctor` exits 3 and the
commands exit 2 (`invalid_request`).

## `install-skill`

The wheel carries an agent skill named `sec-rag` that tells an agent when and how to use the
command. `sec-rag setup` installs it for you; `install-skill` does only that step. It copies the
skill into the user's skills directory of an agent:

```sh
sec-rag install-skill                     # every agent found in the home directory
sec-rag install-skill --target claude     # ~/.claude/skills/sec-rag  (Claude Code)
sec-rag install-skill --target agents     # ~/.agents/skills/sec-rag  (Codex)
```

Without `--target` it installs for every agent it finds: `claude` when `~/.claude` is a directory,
`agents` when `~/.agents` or `~/.codex` is a directory (a plain file of that name does not count,
a symbolic link or junction to a directory does). Detection only looks: it creates none of these
directories. With `--target` it installs for that agent whether or not the directory exists.

`--dry-run` lists what would be written and writes nothing. The command needs no configuration and
no network. On success it prints one JSON object per target, one per line (`action` is `create`,
`update` or `replace`; `directory`; `files`; `dry_run`; `target`), and exits 0. A reason for a
failure goes to stderr.

It writes the skill directory only: the skill files and the marker file `.sec-rag-client-skill`. It
never edits `AGENTS.md`, `CLAUDE.md`, settings or hooks. Running it again updates the files of an
earlier install.

| Exit code | Meaning |
| --- | --- |
| 0 | Installed, or listed with `--dry-run`. |
| 1 | Refused or failed: no agent was found and no `--target` was given (nothing is written), a target directory is not one this command created, the home directory is unusable, or a write failed. Nothing is changed when it refuses; with several targets, the others are still installed and the code is 1. |
| 2 | Usage error, such as an unknown `--target` value. |

A target directory that has no marker file is not one this command created, and it is refused. Add
`--force` to replace it: **`--force` deletes the foreign directory with everything in it** and
installs the skill in its place (with no `--target`, in every detected target's place). A file, a symbolic link or a Windows junction at the target path
stays refused even with `--force`; remove it yourself.

A Claude Code plugin that bundles the same skill is in [plugins/sec-rag/](../plugins/sec-rag/).

## Troubleshooting

Run `sec-rag doctor` first and read its exit code and `problem`.

| Symptom | Likely cause |
| --- | --- |
| `sec-rag --version` fails with exit 2, or prints nothing starting with `sec-rag-client` | Another `sec-rag` comes first on `PATH` (the server command), or the client is not installed. |
| exit 3 with ``no client configuration found; run `sec-rag setup` to create it`` | The client is not set up on this machine: `SEC_RAG_CLIENT_CONFIG` is unset (or empty) and there is no file at `~/.config/sec-rag/client.json`. Run `sec-rag setup` in your own terminal. |
| exit 3, any other | `SEC_RAG_CLIENT_CONFIG` is not absolute or names a file that is missing (it never falls back to the default), the file is not valid, a key is missing or unknown, `token_file` is not absolute, or the token file does not hold exactly one token line. |
| `sec-rag setup` ends with exit 2 and `A base URL is required` or `A token is required` | The shell has no terminal (an agent's tool shell, a pipe, CI), so setup cannot prompt. Run it in a real terminal window, or pass `--base-url` and `--token-stdin` and send the token on stdin. |
| `sec-rag setup` ends with exit 2 and `A token already exists` | `--token-stdin` was given while a valid token exists. Add `--replace-token` to replace it, or leave out `--token-stdin` to keep it. |
| `sec-rag setup` ends with exit 1 and `The existing configuration is not valid` | The file at the configuration path does not load. Fix it or delete it; setup changed nothing. |
| exit 5 | The token is wrong or was revoked; ask the operator for a new one for this machine and enter it with `sec-rag setup --replace-token` in your terminal. |
| exit 6 | The caller's limit is reached; wait for the next minute window. |
| exit 3 from `doctor` with `service_reachable` true and `token_accepted` null | `base_url` has a wrong path: use the service root without `/v1`. |
| exit 7 | No network, a wrong `base_url` host or port, a TLS problem, or a timeout shorter than the service's wait. After a service restart, one retry after a few seconds is reasonable. |
| exit 7 from `companies search` with the message that the service does not answer it | The service has not been updated to the version that has the command, or `base_url` has a wrong path. Run `sec-rag doctor`: with a wrong path it exits 3, otherwise ask the operator to update the service. The other six commands still work. |

## Development

From `client/`:

```sh
python -m pip install -e ".[dev]"
python -m pytest
ruff check src tests
python -m build --wheel
```

The tests start a local HTTP service on a loopback port and need no network, database or API key.
`src/sec_rag_client/contract.json` is the request contract the service validates with. After a
change to the request tables in `app/sec_rag/pipeline/application.py`, regenerate it from the
repository root with `python app/scripts/export_request_contract.py`; a test in `app/` fails when
the file differs.
