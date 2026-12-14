# Recorded Codex sessions

Captured on 2026-11-26 and 2026-11-29 with `codex-cli` 0.162.0-alpha.10 on Windows 11, by the
investigation of Codex sessions. One directory per session, one JSON object
per line:

- `turn<n>.events.jsonl`: what `codex exec --json` wrote for user message n;
- `hooks.jsonl`: the input of each hook event, with `_t` and `_denied` of the recording hook;
- `telemetry.jsonl`: the log events Codex exported, reduced to allowed attributes (absent for
  the scripted sessions);
- `rollout.jsonl`: an excerpt of the session file.

`hosted_web_search` and `usage_limit_failure` are the real program against a local stand-in for
the model service: its behaviour is real, the service's answers are invented. The others are
sessions with the real model, against a stand-in for the filing service.

Sanitized at record time (account values, directories, the output of a read of a private file)
and, when copied here, without the account's rate limits, with an invented company name in place
of the real ones, an English text in place of one localized Windows message and without the name
of one temporary directory.
