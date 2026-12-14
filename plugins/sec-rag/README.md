# sec-rag plugin for Claude Code

The plugin gives Claude Code the `sec-rag` skill: when you ask for evidence from SEC filings
(10-K, 10-Q and their amendments) or for XBRL facts of a company and period, the agent answers
with cited passages and exact values from the deployed SEC RAG service. When you name a company by
a partial name, the skill finds it first with `sec-rag companies search`, a lookup of the SEC's list
of companies with a ticker, and asks you which company is meant when several fit.

The plugin contains only the skill. It does not contain the `sec-rag` command, a launcher, a hook
or an MCP server, and it does not edit `CLAUDE.md`, `AGENTS.md` or any settings file except the
plugin and marketplace entries that Claude Code itself writes when you install it.

## Prerequisite: the sec-rag command

Install and configure the client first: follow the Quick start in `client/README.md`. It is two
commands, the `pipx` install and then `sec-rag setup` in your own terminal, which writes the
configuration and the token file and checks the service. Because this plugin already carries the
skill, run `sec-rag setup --no-skill` (or `sec-rag setup --target agents` when you also use Codex),
so that setup does not install a second copy under `~/.claude/skills`.

The skill finds the command by name on the `PATH` of the agent's shell, in both the Bash and the
PowerShell tool, and starts every session with `sec-rag --version`. When that does not print
`sec-rag-client ...`, the skill stops and tells you the client is missing and where its quick start
is; it never installs, repairs or sets up anything, and it never asks for a token. Without the
client the plugin is installed but useless.

## Try it without installing: `--plugin-dir`

From a clone of this repository, for one session only:

```sh
claude --plugin-dir ./plugins/sec-rag
```

The plugin is loaded as `sec-rag@inline`; its skill is listed as `sec-rag:sec-rag` under `/`.
Nothing is written to your Claude Code settings. Check a manifest without starting a session with
`claude plugin validate ./plugins/sec-rag`.

## Install from the marketplace, at user scope

The repository root holds `.claude-plugin/marketplace.json`, a marketplace named
`sec-rag-marketplace` with one plugin, `sec-rag`. Run in your shell (not inside a session):

```sh
claude plugin marketplace add Tensorlord/SEC_RAG --scope user
claude plugin install sec-rag@sec-rag-marketplace --scope user
claude plugin list
```

For a fork, replace `Tensorlord/SEC_RAG` with the GitHub repository that holds its marketplace, or use
a full git URL. `owner/repo` always means github.com; other hosts need the full URL. `--scope user` is the
default for both commands; it writes `extraKnownMarketplaces` and `enabledPlugins` into
`~/.claude/settings.json` and makes the plugin available in every project. Use `--scope project`
to share it through a repository's `.claude/settings.json`, or `--scope local` for one checkout.

From a local clone, add the marketplace by path instead. The path needs a leading `./` or an
absolute path; a bare `.` is rejected:

```sh
claude plugin marketplace add ./ --scope user
```

A marketplace added from a local directory loads the plugin from that directory on every session
start, so edits there take effect without a version change.

Start a new session afterwards, or run `/reload-plugins` in a running one. The skill is then
listed as `sec-rag:sec-rag`.

## Version pin and auto-update

- **The plugin version** is the `version` field of `plugins/sec-rag/.claude-plugin/plugin.json`,
  and the plugin entry in `.claude-plugin/marketplace.json` declares the same `version`. A test in
  `client/tests/test_plugin_package.py` fails when the two differ, so change them together. Claude
  Code copies the plugin into its cache and keeps that copy until the version string changes, so a
  new commit with the same version does not reach anyone. Every change to the plugin, including
  this README and the skill text, needs a new `version` in both files.
- **Pin to a release**: append `#<ref>`, a branch or tag, to the marketplace source, for example
  `claude plugin marketplace add Tensorlord/SEC_RAG#<tag> --scope user`. The catalog and the plugin
  then come from that ref and stay there until you remove the marketplace and add it again with
  another ref. A bare `owner/repo` follows the default branch.
- **Auto-update is off** for a marketplace you add yourself. Nothing changes until you ask:
  `claude plugin marketplace update sec-rag-marketplace`, then
  `claude plugin update sec-rag@sec-rag-marketplace`, then restart. To turn background auto-update
  on, open `/plugin`, choose **Marketplaces**, select `sec-rag-marketplace` and select **Enable
  auto-update**. With auto-update on, a marketplace pinned to a branch follows that branch.
  A marketplace pinned to a tag stays on it.
- **Keep the plugin and the client in step.** The skill describes the client's commands. After
  updating the client with `pipx upgrade sec-rag-client`, update the plugin too, or the skill may
  name request fields the client does not accept; `sec-rag schema` prints the client's contract.
  The skill names seven commands, so it needs a client that has `sec-rag companies search` (it is
  in `sec-rag schema`) and a service that has been updated to answer it. Against a service that has
  not, the command exits 7 with a message that its operator may need to update it, and the skill then
  asks you for a ticker or a CIK instead.

## Remove

```sh
claude plugin uninstall sec-rag@sec-rag-marketplace --scope user
claude plugin marketplace remove sec-rag-marketplace
```

## Maintainers: one skill, two copies

`plugins/sec-rag/skills/sec-rag/` is a copy of `client/skills/sec-rag/`, which is the source (the
client wheel ships it for `sec-rag install-skill`). A marketplace installs a plugin by copying
its own directory, so the plugin cannot point outside it, and a symbolic link is not portable to
Windows checkouts. A test in `client/tests/test_plugin_package.py` fails when the two differ. To
change the skill, edit the client copy, copy the directory over the plugin copy, and raise the
plugin `version` in both files.

## Notes on how the plugin gets the skill

- The plugin ships no `bin/` launcher. On native Windows only a `.cmd` file runs in both the Bash
  and the PowerShell tool, and the pipx shim `sec-rag.exe` is already found by name in both.
- Claude Code reads user skills from `~/.claude/skills`, not `~/.agents/skills`. The plugin is
  the way to get the skill into Claude Code without `sec-rag install-skill --target claude`;
  install one or the other, not both, so that only one copy of the skill is loaded.
- A Codex plugin is not provided; use `sec-rag install-skill --target agents` for Codex.
