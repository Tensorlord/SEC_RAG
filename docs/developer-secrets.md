# Developer CLI secrets

Every process built by `create_application` (the `sec-rag` CLI, the worker and HTTP
services, the evaluation runner) or by `create_sec_access` (the facts refresh) resolves its
secrets first, before any setting is read. The configuration is the `secrets.json` in the same directory as the
operator configuration (`SEC_RAG_CONFIG`, required); a missing or invalid
file is `configuration_error` (exit code 3). Choose one source in that file for the machine:

- `environment` reads nothing: the process environment, as set by whatever starts the process
  (a shell, a protected environment file), is the source. On a development machine
  `app/.env` still supplies settings in this mode.
- `bitwarden` calls the Bitwarden Secrets Manager CLI (`bws`) directly. Install
  `bws` for the current operating system, set `bitwarden_project_id`, and set
  `bitwarden_access_token_file` to a file outside the repository containing
  that machine's access token. The process reads the token for its `bws` child
  process, fetches the project secrets in memory, selects only the names in
  `process_secrets` and puts them in its own environment, replacing inherited
  values. Pydantic settings give environment values precedence over `app/.env`, so
  these names cannot fall back to the file.

Two name lists exist. `required_secrets` is every name the stack needs and what the
`python -m sec_rag.secrets` command fetches; it includes `POSTGRES_PASSWORD`. The command
writes environment files: `--output PATH=NAME,...` writes the listed names to one file, and a
bare `--output PATH` writes every name, so each consumer can receive only the secrets it
reads. `process_secrets` is the narrower list an application process fetches
(`OPENAI_API_KEY`, `VOYAGE_API_KEY`, `DATABASE_URL`); it must be a subset of
`required_secrets` and defaults to all of it when absent. The facts refresh reads fewer: it
fetches only `DATABASE_URL` (it calls no model provider). The command ignores
`process_secrets`. Where the application accounts must not read the Bitwarden token, run them
with `source` `environment` and give them the environment files that the command wrote.

Create the required secret names in the selected Bitwarden project, for example
`OPENAI_API_KEY`, `VOYAGE_API_KEY` and `DATABASE_URL`. Do not put secret values in this configuration
file. The token file must be protected by the operating system's file
permissions and must not be stored in the repository.

The application does not write the fetched values to a file or print them.
The Bitwarden access token is passed to `bws` in its child environment and is
not added to the CLI process environment. A missing token, unavailable `bws`,
provider error, or missing required name is reported on stdout as
`configuration_error` (exit code 3). The `python -m sec_rag.secrets` command also writes one
stable reason code to stderr:
`config_invalid`, `token_unreadable`, `bitwarden_unavailable`,
`secret_missing_or_invalid`, or `output_unwritable`. These codes identify the
failure class only; stdout and stderr never include secret values, token
contents, or paths.

The environment-file writer (`python -m sec_rag.secrets`) keeps its POSIX `0600` mode
setting. On Windows it does not apply a POSIX mode; the file is created using
the platform's inherited access controls, so protect the destination directory
with the developer account's Windows ACL.
