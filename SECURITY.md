# Security policy

## Reporting a vulnerability

Please report a vulnerability privately, not in a public issue, pull request or discussion.

Use GitHub's private vulnerability reporting: open the repository's **Security** tab and choose
**Report a vulnerability**, or go directly to
<https://github.com/Tensorlord/SEC_RAG/security/advisories/new>. The report is visible only to you and
the maintainer until an advisory is published.

A useful report says:

- which part is affected (the service in `app/`, the client in `client/`, the agent skill or the
  Claude Code plugin) and at which commit;
- what an attacker can do and under which conditions;
- the steps or a minimal request that reproduce it.

Do not include real API keys, caller tokens or other credentials in the report. If you found a
credential in this repository, say where it is; do not use it.

## What to expect

This is a project maintained by one person on a best-effort basis. You will get an answer in the
advisory thread; once a fix is ready it is released and the advisory is published, crediting you
unless you prefer otherwise.

## Supported versions

Only the latest commit on the default branch is supported. There are no maintained release
branches, and fixes are not backported.

## Scope

In scope: the code and configuration in this repository, including the HTTP service and its
authentication, the request contract, the client and its token handling, and the agent skill.

Out of scope: instances that other people deploy and operate (there is no public instance of this
service), and the third-party services it calls (SEC EDGAR, OpenAI, Voyage AI,
Bitwarden). Report problems in those services to their owners.
