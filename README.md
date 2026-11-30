# local-agent-mcp

An MCP server that lets frontier coding agents (Antigravity and Claude Code) offload high-output mechanical execution and noisy test/log scouting to local Apple Silicon Ollama models without bloating the frontier context window.

## Tools

- `local_execute(task, working_dir, command_allowlist, model?, max_turns?)` — bounded autonomous execution (`<= 5` turns) with surgical `edit_file`, `write_file`, line-ranged `read_file`, noise-pruned `list_files`, and allowlisted `run_command`. Returns a compact report (`status`, `model`, `turns_used`, `summary`, `files_changed`, `commands_run`, `steps`) with zero raw file-content bloat.
- `local_scout(question, working_dir, command_allowlist?, model?, max_turns?)` — **read-only** context shield (`<= 5` turns, `edit_file`/`write_file` disabled). Runs noisy test suites/typecheckers or inspects candidate files locally and returns only a concise summary + `file:line` pointers.
- `local_consult(prompt, context?, model?)` — one-shot local reasoning with no filesystem or shell tools.
- `local_models(action?, name?)` — `list` installed & running models plus macOS unified-memory auto-routing status, or `pull` a model.

## Delegation Economics (Built into Tool Schemas)

- **Delegate (`>= 1:4` spec-to-work ratio):** >120 lines of pattern-following code/tests/fixtures/types/i18n, or running noisy `pytest`/`vitest`/`tsc` suites via `local_scout`. Always inspect `git diff` after `local_execute`.
- **Keep on frontier:** Surgical `< 60-line` edits to already-located files, ambiguous architecture, auth/RLS/security, or subtle concurrency bugs.

## Smart Model & Unified Memory Routing (`DEFAULT_MODEL=auto`)

Tuned for 36 GB Apple Silicon unified memory (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_CTX=32768`):

1. **Warm heavy slot:** Reuses `qwen3-coder:30b` or `qwen3.8:27b-mlx` immediately if already resident in Ollama (`/api/ps`).
2. **Healthy RAM (`>= 16.5 GiB` reclaimable + Ollama slot):** Selects `PRIMARY_MODEL` (`qwen3-coder:30b` MoE) or falls back to `FALLBACK_MODEL` (`qwen3.8:27b-mlx`).
3. **Tight RAM (`< 16.5 GiB` free under heavy IDE/VM load):** Automatically downshifts to `LIGHT_MODEL` (`gemma4:12b-mlx`) to prevent SSD swap.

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
- `COMMAND_TIMEOUT` (default `120`)
- `MIN_HEAVY_RAM_GIB` (default `16.5`)
- `LOCAL_AGENT_READONLY` (`1`/`true` disables `local_execute` and `local_models(action="pull")` for `ASI02` least-agency presets)
