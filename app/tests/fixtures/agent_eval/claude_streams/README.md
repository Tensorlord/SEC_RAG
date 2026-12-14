# Recorded Claude Agent SDK streams

Captured on 2026-11-26 and 2026-11-29 with `claude-agent-sdk` 0.2.189 (bundled CLI 2.1.332) on
Windows 11, by the investigation of Claude sessions. One JSON object per line,
`{"t": seconds, "kind": ..., "data": ...}`: `recv` is a line read from the CLI, `send` a line the
SDK wrote to it, `hook_pre_tool_use` and `can_use_tool` a callback the recording harness received.

- The files in this directory are sessions with the real model API (`token-session.jsonl` with a
  `claude setup-token` credential, the others with a login).
- `stub_api/` is the real CLI against a local stand-in for the model API: the CLI's behaviour is
  real, the API's answers are invented.

Sanitized at record time (account values, run directories, thinking signatures) and, when copied
here, the subscription name and the time zone in one error text.

`background-command.jsonl` was captured on 2026-11-30 with the same SDK and CLI, a
`claude setup-token` credential and the real model API: the agent starts a
command in the background and ends its turn, and the CLI makes a further turn when the command
ends. It was taken from what the harness's SDK process reported, so a line holds the fields that
process passes on. Removed when copied here: run, session and message ids of the CLI, run
directories, `rate_limit_event` lines and the usage counts the adapter does not read.
