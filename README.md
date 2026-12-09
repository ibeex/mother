# mother

[![CI](https://github.com/ibeex/mother/actions/workflows/ci.yml/badge.svg)](https://github.com/ibeex/mother/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

Mother is a slow agent for the terminal: a local chat interface for LLMs that works with you one step at a time.

It supports three modes:

- **Chat mode**: conversational answers only
- **Agent mode**: still conversational, but the model may use tools and then report findings before waiting for your next input. Use `/agent` to toggle it on quickly, or `/agent standard` / `/agent conversational` to select it explicitly.
- **Deep research mode**: activated with `/agent deep research` (or via the `/agent` inline profile picker); Mother proposes a plan, waits for approval or scope changes, then runs bounded web-research rounds and a final synthesis using only web search/fetch tools. After the report, it switches to normal no-tool chat for discussing the findings; run `/agent deep research` again to begin another research task.

## Why Mother?

Mother's core idea is simple: **slow agent**.

Most coding agents optimize for autonomy. You hand them a task, they plan, chain tools, and come back with an answer or a patch.

Mother deliberately does less.

By default, it is just chat with a few explicit capabilities like `[[fetch ...]]` and guarded shell access. In agent mode, it stays conversational and takes only **one tool step at a time** before handing control back to you.

That slower loop is a feature, not a limitation.

- **Learn while you work**: inspect each step instead of watching a hidden chain unfold
- **Brainstorm interactively**: steer the next move before the agent disappears into execution
- **Stay in control**: change direction, tighten scope, or stop after any tool result
- **See what happened**: actions stay legible instead of collapsing into opaque autonomy
- **Reduce risk**: less unsupervised action on your machine

If tools like Claude Code or Codex are optimized for delegation, Mother is optimized for collaboration.

Mother is not trying to out-autonomize fully agentic coding tools. It is for a different kind of workflow: learning, exploring, debugging, and brainstorming with the model while staying in the loop.

## Features

- terminal-first chat UI
- bundled-docs-backed `/help` quick cheatsheet and follow-up help context
- model switching via `/models` or `Ctrl+N`
- anonymous multi-model `/council` synthesis across configurable members and a configurable judge, with guided setup when it is not configured yet
- optional thinking display from structured model reasoning when the provider exposes it
- session capture with `/save`, `Ctrl+S`, and `mother --save`
- completed prompts and replies remain in terminal scrollback on exit, with a `mother --session …` resume command
- `/new` to start a fresh session and clear chat/output context
- clipboard image paste in the prompt via `Ctrl+V` (with `Cmd+V` still working for normal paste on macOS)
- explicit `[[fetch https://...]]` prompt expansion in any chat or agent turn
- non-interactive one-shot prompts via `mother -p "..."` or piped stdin
- agent mode with tool traces
- deep research mode with plan-first web research loops
- guarded local `bash` execution with in-app approval prompts for risky commands
- web search via Jina Search
- web fetching for public pages, APIs, and localhost services

Mother keeps one shared `reasoning_effort` abstraction across providers.

- OpenAI Responses models can also request visible reasoning summaries with
  `openai_reasoning_summary = "detailed"` in `~/.config/mother/config.toml`, and the
  status line shows values like `R medium/detailed`.
- Anthropic reasoning models use the same `reasoning_effort` setting to enable visible
  thinking blocks via provider thinking budgets, and the status line shows values like
  `R medium/thinking`.

## Quick start

### Install

For how to install Python and `uv`, see [installation.md](installation.md).

Install Mother from a local checkout:

```bash
uv tool install --editable .
```

Or install it directly from GitHub:

```bash
uv tool install --from git+https://github.com/ibeex/mother.git mother
```

Alternatively, install Mother with `pipx`:

```bash
pipx install git+https://github.com/ibeex/mother.git
```

If `shfmt` is available on `PATH`, Mother automatically formats Bash commands in
agent tool traces for readability. It is optional: if unavailable or formatting
fails, commands are displayed unchanged. Execution and full-trace copying retain
the original command; copying a selection copies the selected display text.

### Create your config

Mother can scaffold the config file for you:

```bash
mother --init-config
mother --print-config-path
```

This creates `~/.config/mother/config.toml` if it does not already exist.

If you prefer, you can also copy the example files from this repo:

```bash
mkdir -p ~/.config/mother
cp examples/config.toml.example ~/.config/mother/config.toml
cp examples/keys.example.json ~/.config/mother/keys.json
```

### Add at least one model

You can keep secrets out of Git by using either environment variables or
`~/.config/mother/keys.json`.

Example using an environment variable:

```toml
model = "gpt-5"
tools_enabled = true

[[models]]
id = "gpt-5"
name = "gpt-5"
api_type = "openai-responses"
api_key_env = "OPENAI_API_KEY"
supports_tools = true
supports_reasoning = true
supports_images = true
```

`api_type` is important: it tells Mother which provider protocol to use for that model.
If `api_type` is wrong, the model may fail even when `name` and `base_url` are correct.

Valid values are:

- `openai-responses`: for OpenAI Responses-compatible models/endpoints
- `openai-chat`: for OpenAI Chat Completions-compatible models/endpoints, common with local OpenAI-style servers
- `anthropic`: for Anthropic-compatible models/endpoints

This also affects feature wiring such as reasoning/tool behavior, so make sure every
configured model, including `bash_checker`, uses the correct `api_type`.

#### Per-model request settings

Use an optional inline `model_settings` table to pass fixed PydanticAI model
settings on every request for that model. This is useful for local
OpenAI-compatible servers with model-specific sampling requirements:

```toml
[[models]]
id = "ds4"
name = "deepseek-v4-flash"
api_type = "openai-chat"
base_url = "http://127.0.0.1:8000/v1"
supports_tools = true
supports_reasoning = true
model_settings = { temperature = 0, top_p = 1 }
```

For `ds4-server` with DSpark enabled, `temperature = 0` selects greedy decoding,
which allows DSpark speculative decoding to run. `top_p = 1` is explicit but has
no effect when temperature is zero. Settings are combined with Mother's reasoning
settings; reasoning-specific options take precedence if a key overlaps.

#### Per-model reasoning-effort mapping

Some providers do not accept every reasoning level Mother exposes. Use an optional
inline `reasoning_effort_map` table to translate Mother's canonical levels
(`off`/`none`, `low`, `medium`, `high`, `xhigh`) into the values the provider
expects. This is Mother's equivalent of Pi's `thinkingLevelMap`:

```toml
[[models]]
id = "ds4"
name = "deepseek-v4-flash-nf"
api_type = "openai-chat"
base_url = "https://your.url.com/"
api_key = "CODY_KEY"
supports_tools = true
supports_reasoning = true
supports_images = true
# DeepSeek has no "medium" effort: map it to "high".
reasoning_effort_map = { low = "low", medium = "high", high = "high", xhigh = "xhigh" }
```

Levels present in the map are the ones Mother reports as supported for that
model. An empty value (for example `off = ""`) marks a level as having no
provider equivalent, so Mother omits the reasoning-effort option for that
request. Levels absent from the map are passed through unchanged.

Example `~/.config/mother/keys.json`:

```json
{
  "OPENAI_KEY": "paste-your-api-key-here",
  "JINA": "paste-your-jina-api-key-here"
}
```

Then reference it from `config.toml` with `api_key = "OPENAI_KEY"`.

#### OpenRouter free router

If you want to use OpenRouter's free routed endpoint, configure it as an OpenAI-compatible
chat model, for example:

```toml
ca_bundle_path = "/etc/ssl/certs/ib_cert.pem" # optional, useful on SSL-inspecting networks

[[models]]
id = "openrouter"
name = "openrouter/free"
api_type = "openai-chat"
base_url = "https://openrouter.ai/api/v1"
api_key = "OPEN_ROUTER_KEY"
supports_tools = true
supports_reasoning = true
supports_images = true
response_model_name = true
```

Notes:

- `response_model_name = true` is a per-model option that tells Mother to show the
  provider-returned concrete model name in the subtitle/status line when available.
  This is useful with routed endpoints like `openrouter/free`.
- if your network uses SSL inspection or a custom root CA, set `ca_bundle_path` so
  Mother can use that CA bundle for model API connections as well as web tools.
- the actual free model selected by OpenRouter can vary from response to response.

Example files are included in this repository under:

- `examples/config.toml.example`
- `examples/keys.example.json`

### Bash guard model

If you enable `tools_enabled = true` and want to use the local `bash` tool in agent mode,
add a separate model entry with id `bash_checker`.

Mother uses that model id for the bash safety classifier before any shell command is executed.
The underlying provider/model can be anything you configure, but the id must be `bash_checker`.
If no `bash_checker` model is configured, bash tool calls will be blocked fail-closed.

Behavior summary:

- `OK` commands run immediately
- `Warning` and `Fatal` commands are shown to you in a confirmation modal before they run
- if you deny the command, Mother does not execute it and copies the exact command to your clipboard so you can review or run it manually outside Mother
- if the guard model fails, Mother blocks the command fail-closed instead of asking for approval

Example:

```toml
[[models]]
id = "bash_checker"
name = "your-bash-checker-model"
api_type = "openai-chat"
base_url = "http://localhost:1234/v1"
supports_tools = false
supports_reasoning = false
supports_images = false
```

### Run

```bash
mother
```

If you skip `--init-config`, Mother will still create a starter config automatically on first launch.

## Key bindings

Mother ships with Vim-friendly defaults for reading output (`j`/`k`, `c` to copy)
and shortcuts such as `Ctrl+N` (models), `Ctrl+O` (expand), `Ctrl+G`
(autoscroll), and `Ctrl+S` (save). The prompt submits with `Enter` and inserts a
newline with `Shift+Enter`.

Every Mother binding can be remapped under `[keybindings]` in
`~/.config/mother/config.toml`:

```toml
[keybindings]
submit = "ctrl+enter"
newline = "enter"
toggle_auto_scroll = "ctrl+t"
```

See [KEYBINDINGS.md](KEYBINDINGS.md) for the full list of binding ids, defaults,
and terminal caveats.

## Theme

Mother follows your light or dark appearance by default:

```toml
# ~/.config/mother/config.toml
theme = "auto"
theme_dark = "catppuccin-mocha"
theme_light = "catppuccin-latte"
```

With `theme = "auto"`, Mother checks the terminal background first (OSC 11,
when supported), then the operating system appearance, and falls back to the
dark theme when detection is unavailable. Set `theme` to a specific built-in
Textual theme name, such as `textual-dark`, `textual-light`, or `nord`, to
disable detection. You can customize the auto-selected pair with `theme_dark`
and `theme_light`.

## Clipboard images

When the prompt input is focused, `Ctrl+V` still behaves like paste, but Mother now
checks the system clipboard for an image first.

On macOS, `Cmd+V` continues to work for regular terminal paste, and `Ctrl+V` now also
works for plain text when no image is present in the clipboard.

- if an image is present, Mother saves it to a temporary file and inserts that path into the prompt
- the pasted image is also attached to the next model request when that path remains in the message
- pasted images are EXIF-orientation corrected, and only resized/optimized when they exceed 2000×2000 or a 4.5MB upload budget
- if no image is present, `Ctrl+V` falls back to normal text paste, including system clipboard text on macOS

Your selected model must support image attachments for multimodal prompts to work.

## Built-in help

Use `/help` for a short cheatsheet of Mother's main commands, key bindings, and workflows.
Mother sends the bundled README and keybinding reference to the model for that help turn and keeps them in the conversation context, so after plain `/help` you can ask normal follow-up questions without repeating the command.

Use `/help [question]` for a one-off docs-grounded answer to a specific question, including how to remap keys.

Examples:

```text
/help
how do I configure web search?
/help how does council mode work?
/help how do I remap the autoscroll key?
```

## Inline web fetch expansion

You can explicitly fetch a URL into the next prompt by writing:

```text
[[fetch https://example.com/page]]
```

Mother fetches the page before sending the turn to the model, injects the fetched
content into the prompt context, and rewrites the user-visible prompt portion to
contain the plain URL.

This works in normal chat turns and in agent-mode turns because it happens before
runtime execution rather than through an LLM tool call.

Notes:

- only explicit `[[fetch ...]]` directives are expanded
- repeated URLs in the same turn are fetched once
- prompt expansion currently limits itself to the first 3 fetched URLs per turn
- fetched content is truncated before injection to avoid exploding prompt size
- fetch failures are included as inline error notes instead of aborting the turn

## Non-interactive mode

Use `--print` / `-p` to process one prompt and exit instead of opening the TUI:

```bash
mother -p "who are you"
mother -p "who are you" --verbose   # extra diagnostics on stderr
mother --print "summarize these notes" < notes.txt
```

You can also pipe the prompt directly to Mother without a flag:

```bash
cat notes.txt | mother
```

When both a prompt argument and piped input are present, Mother appends the piped
text to the prompt, so the natural command-line form works:

```bash
cat README.md | mother "can you summarize this"
mother -p "summarize this" < notes.txt   # prompt argument + stdin content
```

Only the answer is written to stdout. By default Mother also suppresses the
pydantic-ai startup banner; pass `--verbose` / `-v` to show the banner, tool
events, and other notices on stderr. Errors always go to stderr. Mother uses the
same config, model, tools, and session handling as the TUI. Piped input is
treated as non-interactive only when it is not empty, so launching `mother` with
an interactive terminal still opens the TUI.

## Sessions

Each app launch starts a new JSONL session under a Pi-style per-working-directory folder in `~/.mother/sessions`, for example `~/.mother/sessions/--Users-you-project--/`.

- `/save` or `Ctrl+S` exports the current session to markdown
- `/new` clears the current chat/output context and rotates to a fresh transient session
- `mother --save` recovers the last unsaved session for the current working directory and exits
- `mother --cleanup-sessions 30d` deletes inactive JSONL session logs older than 30 days; hours are supported too, for example `12h`
- after each markdown export, Mother tries `uv run rumdl fmt --disable MD013 <file>` for cleaner formatting
- if `uv` is not installed, the session is still saved and Mother shows a tip about installing `uv` for better formatting
- session JSONL files are retained until explicitly cleaned up
- legacy root-level session logs are migrated into per-directory folders when their `cwd` is known; logs without a known `cwd` are removed
- markdown exports include a session summary, prompt context, system prompts, tool calls, tool outputs, and key session events

Markdown exports default to `~/Debian/Documents/mother` when that directory exists,
otherwise `~/Documents/mother`. You can override this with `session_markdown_dir`
in `~/.config/mother/config.toml`.

## Council

Use `/council [question]` to run an anonymous multi-model deliberation pass.

What it does:

- sends the council question plus a bounded snapshot of recent conversation context
- includes any pending shell context that would normally be flushed into the next turn
- collects independent answers from the configured council members
- runs anonymous peer review over `Response A`, `Response B`, `Response C`, ...
- asks the configured judge to synthesize the final answer without seeing model ids
- shows live council progress in the reply placeholder while stages 1–3 are running

You can keep the question on the same line, or type just `/council`, press `Shift+Enter` to continue on the next line, then press `Enter` to submit the full multiline question.

Important behavior:

- only the stripped council question and the final synthesized answer are added back into the main chat context
- intermediate council drafts, rankings, and reviews stay internal and do not pollute future prompts
- below the synthesis, compare the computed rankings with the judge’s assessment of each draft and any disagreement. Numbered references point to the original peer reviews; when a judge note is unavailable, Mother shows an attributed reviewer excerpt if possible
- expand **Peer reviews & ballots** for the ballots, citations, and numbered reviews. Focus an answer or review title and press `Enter` (or click) to read its full Markdown. The footer shows the judge and run time
- full council traces are included in markdown session exports
- `/council` currently ignores image attachments

### Setup

Council ships without default members or a judge. If `/council` is not configured yet, Mother reads your configured model registry and replies in chat with:

- the models it found, including which ones support reasoning
- a diverse suggested member set plus a judge, picked from the strongest models you already configured
- a ready-to-paste `[council]` table for `~/.config/mother/config.toml`

If the registry is empty, the same message explains how to add the first two or three `[[models]]` entries. Mother never invents model ids: every suggestion references models from your own config. If some configured ids are unknown, the guidance reports them and shows a corrected table.

Example configuration in `~/.config/mother/config.toml`:

```toml
[council]
members = ["model-a", "model-b", "model-c"]  # ids from your [[models]] entries
judge = "model-a"
# Optional limits
# max_context_turns = 8
# max_context_chars = 12000
```

Notes:

- `members` and `judge` must reference ids from your configured `[[models]]`
- the judge may also be one of the members
- the judge sees anonymous response labels, not model names
- peer review needs at least two members; with one member the council answers directly and skips cross-checking
- if you add more models, run `/council` again while it is still unconfigured to get an updated suggestion

## Tools in agent mode

Standard agent tools:

- `bash`: run local shell commands, guarded by the bash safety classifier that uses the configured `bash_checker` model id; `Warning` and `Fatal` commands require your explicit approval in the TUI before execution
- `web_search`: search the public web using Jina Search
- `web_fetch`: fetch a known URL using either raw HTTP or Jina reader mode

Deep research mode keeps only the two web tools:

- `web_search`
- `web_fetch`

Unlike standard agent mode, deep research is not just a prompt instruction. When enabled, Mother uses a small dedicated workflow:

1. create a concise research plan without tools
2. wait for your approval or plan edits
3. revise the plan if you change scope
4. run bounded search/fetch research rounds with only `web_search` and `web_fetch`
5. write a final synthesized report without tools
6. switch to normal no-tool chat so you can discuss, question, or refine the report without triggering another research plan

After a report, the header shows `[CHAT]` and the status line shows `A:chat`. To start a separate deep-research workflow, explicitly run `/agent deep research` again.

This keeps standard agent mode unchanged: one conversational tool step per turn, with `bash` still available there.

### `web_search`

`web_search` is for when you **do not know the exact URL yet** and want to discover sources.

Implementation notes:

- uses Jina Search API: `https://s.jina.ai/?q=...`
- sends the API key from `~/.config/mother/keys.json` key `"JINA"` when present
- otherwise falls back to `pass api/jina`
- returns plain-text search results

If neither `~/.config/mother/keys.json` contains `"JINA"` nor `pass api/jina` is available, search requests will fail with a readable error.

### `web_fetch`

`web_fetch` is for when you **already know the URL** and want to open it.

It supports three modes:

- `auto`: default; chooses the best strategy
- `raw`: direct `urllib` request
- `jina`: fetch through Jina reader for plain-text page extraction

`auto` also detects supported YouTube video URLs and returns a formatted transcript using `youtube-transcript-api` when available.

How `auto` behaves:

- uses `raw` for localhost URLs
- uses `raw` for API-style requests with custom method, headers, or body
- uses YouTube transcript fetches for supported YouTube video URLs
- uses `jina` for normal public web pages

Jina fetch behavior:

- first tries without auth
- if Jina responds with auth/rate-limit style failure, retries once with the API key from `~/.config/mother/keys.json` key `"JINA"` when present, otherwise `pass api/jina`

Use `raw` mode when you need:

- localhost access
- exact HTTP behavior
- custom headers
- POST/PUT/etc.
- API calls that should return raw response bodies

## Jina API key setup

Mother supports either of these Jina API key sources:

1. `~/.config/mother/keys.json` with key `"JINA"`
2. `pass api/jina`

Example `~/.config/mother/keys.json`:

```json
{
  "JINA": "paste-your-jina-api-key-here"
}
```

Password store example:

```text
api/jina
```

```bash
pass insert api/jina
```

Then paste your Jina API key as the first line of the secret.

## SSL inspection / custom CA bundle

If your network uses SSL inspection and Python fails TLS verification while `curl` works,
you can configure a custom CA bundle for `web_search` and `web_fetch`.

Config file:

```text
~/.config/mother/config.toml
```

Example:

```toml
tools_enabled = true
ca_bundle_path = "/etc/ssl/certs/ib_cert.pem"
```

Behavior:

- if `ca_bundle_path` is missing or empty, Mother uses only Python/system certificates
- if `ca_bundle_path` is set, that CA bundle is added for `web_search` and `web_fetch`
- if the configured file does not exist, the tool returns a readable error

Mother also relaxes OpenSSL strict X.509 verification for these web tool requests, which helps with some enterprise interception certificates that Python rejects more strictly than `curl`.

## Development

For how to install uv and Python, see [installation.md](installation.md).

For development workflows, see [development.md](development.md).

For release and publishing notes, see [publishing.md](publishing.md).

## Thanks

Inspirations for Mother include:

- [Textual's `examples/mother.py`](https://github.com/Textualize/textual/blob/main/examples/mother.py)
- [`pi-mono`](https://github.com/badlogic/pi-mono)
- [`llm`](https://github.com/simonw/llm)
