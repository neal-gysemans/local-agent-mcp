# local-agent-mcp

An MCP server that lets frontier coding agents (Antigravity and Claude Code) offload high-output mechanical execution and noisy test/log scouting to local Apple Silicon Ollama models without bloating the frontier context window.

## Tools

- `local_execute(task, working_dir, command_allowlist, model?, max_turns?)` — bounded autonomous execution (`<= 6` turns, default `5`, with final-turn synthesis) using surgical CRLF-safe `edit_file`, `write_file`, fast text/regex `search_files`, streaming line-ranged `read_file`, noise-pruned `list_files`, and `shell=False` single-command `run_command`. Returns a compact report (`status`, `model`, `turns_used`, `summary`, `files_changed`, `commands_run`, `steps`) with zero raw file-content bloat.
- `local_scout(question, working_dir, command_allowlist?, model?, max_turns?)` — **read-only** context shield (`<= 6` turns, `search_files`/`read_file`/`list_files` enabled, `edit_file`/`write_file` disabled, destructive/eval/shell commands blocked). Runs noisy test suites/typecheckers or searches candidate files locally and returns only a concise summary + `file:line` pointers (omitting `stdout`/`stderr` previews when `exit_code == 0`).
- `local_consult(prompt, context?, model?)` — one-shot local reasoning with no filesystem or shell tools (`response` capped at `8,000` chars).
- `local_models(action?, name?)` — `list` installed & running models plus macOS unified-memory auto-routing status, or `pull` a model.

## Delegation Economics (Built into Tool Schemas)

- **Delegate (`>= 1:4` spec-to-work ratio):** >120 lines of pattern-following code/tests/fixtures/types/i18n, or running noisy `pytest`/`vitest`/`tsc` suites via `local_scout`. Always inspect `git diff` after `local_execute`.
- **Keep on frontier:** Surgical `< 60-line` edits to already-located files, ambiguous architecture, auth/RLS/security, or subtle concurrency bugs.

## Safety & Least-Agency Guarantees

- **Shell-free `argv` execution (`shell=False`):** `command_allowlist` patterns must name an explicit binary prefix (e.g. `["pytest tests/test_x.py*"]`). Wildcard-binary patterns (`*`, `?*`, `*pytest*`) and any shell chaining, piping, redirection, or command substitution (`&&`, `;`, `||`, `|`, `>`, `<`, `` ` ``, `$()`) are rejected before execution. Timed-out commands kill their entire process group.
- **Path confinement & secret protection:** `working_dir` (`~`-expanded, symlink-resolved) confines all file operations. `.env`, `.env.*` (except `.env.example`/`.sample`/`.template`), `.npmrc`, `.pypirc`, `.netrc`, `*.pem`, `*.p8`, `*.key`, `*.pfx`, `id_rsa*`, and `id_ed25519*` are blocked unless `ALLOW_DOTENV_ACCESS=1`.
- **Zero-subprocess read-only mode (`LOCAL_AGENT_READONLY=1`):** `local_execute` is omitted from the MCP server tool list entirely, `local_models(action="pull")` is disabled, and `local_scout` refuses any non-empty `command_allowlist` so zero subprocesses can be spawned.

## Smart Model & Unified Memory Routing (`DEFAULT_MODEL=auto`)

Tuned for 36 GB Apple Silicon unified memory (`OLLAMA_HOST=127.0.0.1:11434`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_CTX=32768`, `think=False` by default):

1. **Warm heavy slot:** Reuses `qwen3-coder:30b` or `qwen3.8:27b-mlx` immediately if already resident in Ollama (`/api/ps`).
2. **Healthy RAM (`>= 14.5 GiB` XNU `Pages free + File-backed pages` + single warm Ollama slot, with GGUF MoE `-3.0 GiB` / MLX `+3.5 GiB` workspace margin):** Selects `PRIMARY_MODEL` (`qwen3-coder:30b` MoE) or falls back to `FALLBACK_MODEL` (`qwen3.8:27b-mlx`).
3. **Tight RAM (`< 14.5 GiB` evictable under heavy IDE/VM load):** Automatically downshifts to `LIGHT_MODEL` (`gemma4:12b-mlx`) — or the smallest non-heavy installed model — to prevent SSD swap.

## Install & Test (macOS)

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

## Environment Overrides

- `OLLAMA_HOST` (default `http://localhost:11434`)
- `DEFAULT_MODEL` (default `auto`)
- `PRIMARY_MODEL` (default `qwen3-coder:30b`)
- `FALLBACK_MODEL` (default `qwen3.8:27b-mlx`)
- `LIGHT_MODEL` (default `gemma4:12b-mlx`)
- `OLLAMA_NUM_CTX` (default `32768`)
- `OLLAMA_TIMEOUT` (default `180`, seconds per Ollama HTTP request)
- `COMMAND_TIMEOUT` (default `120`, seconds per `run_command`)
- `MIN_HEAVY_RAM_GIB` (default `14.5`)
- `LOCAL_AGENT_READONLY` (`1`/`true` omits `local_execute`, disables `pull`, and enforces pure zero-subprocess file scouting in `local_scout`)
- `ALLOW_DOTENV_ACCESS` (`1`/`true` opts in to reading/editing protected `.env`/secret files)
