import asyncio
from typing import Callable, Optional

try:
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.types import ToolAnnotations
except ImportError:  # pragma: no cover - mcp 1.x fallback
    from mcp.server.fastmcp import Context, FastMCP as MCPServer
    ToolAnnotations = None

from .config import Config, estimate_reclaimable_ram_gib, resolve_model
from .executor import run_execution
from .ollama_client import OllamaClient

CONFIG = Config.from_env()
mcp = MCPServer("local-agent-mcp")


def _annotations(*, read_only: bool, destructive: bool = False):
    if ToolAnnotations is None:
        return None
    return ToolAnnotations(
        readOnlyHint=read_only,
        destructiveHint=destructive,
        openWorldHint=False,
    )


def _client() -> OllamaClient:
    return OllamaClient(CONFIG.ollama_host, num_ctx=CONFIG.num_ctx)


def select_model(client, requested: Optional[str] = None, config: Config = CONFIG) -> str:
    """Resolve `requested` (or 'auto') against installed/running Ollama models & RAM."""
    req = (requested or config.default_model or "auto").strip()
    if req.lower() != "auto":
        return req
    installed = [m["name"] for m in client.list_models() if m.get("name")]
    running = client.list_running() if hasattr(client, "list_running") else []
    reclaimable = estimate_reclaimable_ram_gib()
    return resolve_model(
        req,
        config,
        installed=installed,
        running=running,
        reclaimable_gib=reclaimable,
    )


def shape_models_list(client, config: Config = CONFIG) -> dict:
    """Pure shaping helper (unit-tested): wrap installed/running models & auto-routing info."""
    models = client.list_models()
    running = client.list_running() if hasattr(client, "list_running") else []
    reclaimable = estimate_reclaimable_ram_gib()
    installed_names = [m["name"] for m in models if m.get("name")]
    auto_selected = resolve_model(
        "auto",
        config,
        installed=installed_names,
        running=running,
        reclaimable_gib=reclaimable,
    )
    return {
        "models": models,
        "running": running,
        "reclaimable_ram_gib": reclaimable,
        "auto_selected_model": auto_selected,
        "read_only": config.read_only,
    }


def _make_progress_hook(ctx: Optional[Context]) -> Optional[Callable[[str], None]]:
    if ctx is None:
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    step = 0

    async def _safe_report(current: int, text: str) -> None:
        try:
            await ctx.report_progress(progress=float(current), message=text)
        except Exception:
            pass

    def _emit(msg: str) -> None:
        nonlocal step
        step += 1
        current = step
        loop.call_soon_threadsafe(
            lambda c=current, m=msg: asyncio.create_task(_safe_report(c, m))
        )

    return _emit


@mcp.tool(annotations=_annotations(read_only=False, destructive=False))
async def local_execute(
    task: str,
    working_dir: str,
    command_allowlist: list[str],
    model: Optional[str] = None,
    max_turns: int = 5,
    ctx: Optional[Context] = None,
) -> dict:
    """Offload a well-specified, high-output mechanical coding task to a local Ollama model.

    WHEN TO DELEGATE (saves frontier quota — aim for >= 1:4 spec-to-output token ratio):
    - Generating >120 lines of pattern-following code, unit/integration test suites modeled
      on an exemplar file, repetitive schemas/CRUD/types, fixtures/seed data, or i18n files.
    - Mechanical multi-file edits where you already know the exact pattern and verify after.

    DO IT YOURSELF INSTEAD (delegating costs MORE tokens than direct edits):
    - Surgical edits <60 lines to files you already located.
    - Ambiguous architecture, security/auth/RLS, subtle concurrency, or cross-service bugs.

    HOW TO CALL SAFELY:
    - Name exact target paths + exemplar file(s) in `task`; after completion inspect `git diff`.
    - Scope `command_allowlist` tightly (e.g. ['pytest tests/test_x.py*']); NEVER pass '*'.
      Pass [] for files-only tasks. Leave `model` unset/'auto' for RAM-aware routing.
    - Returns a compact report (status, model, summary, files_changed, commands_run, steps).
    """
    if CONFIG.read_only:
        return {
            "status": "refused",
            "error": "local_execute is disabled because LOCAL_AGENT_READONLY=1 (use local_scout or local_consult).",
        }

    client = _client()
    on_progress = _make_progress_hook(ctx)

    def _work() -> dict:
        chosen = select_model(client, model, CONFIG)
        return run_execution(
            client=client,
            model=chosen,
            task=task,
            working_dir=working_dir,
            command_allowlist=command_allowlist,
            max_turns=max_turns,
            command_timeout=CONFIG.command_timeout,
            read_only=False,
            on_progress=on_progress,
        )

    return await asyncio.to_thread(_work)


@mcp.tool(annotations=_annotations(read_only=True, destructive=False))
async def local_scout(
    question: str,
    working_dir: str,
    command_allowlist: Optional[list[str]] = None,
    model: Optional[str] = None,
    max_turns: int = 5,
    ctx: Optional[Context] = None,
) -> dict:
    """Read-only context-shielding scout: runs noisy checks or reads candidate files locally.

    WHEN TO DELEGATE (keeps raw logs and exploratory file reads out of frontier context):
    - Running noisy test suites, typecheckers, or linters (e.g. pytest, vitest, tsc) and
      returning ONLY failing test names, root-cause snippets, and exact file:line pointers.
    - Scanning 4+ candidate files in `working_dir` to answer a factual structural question.

    DO IT YOURSELF INSTEAD:
    - Reading 1-2 known files directly or running a single quiet grep.

    Guarantees zero file writes (edit_file/write_file disabled). Scope `command_allowlist`
    tightly (e.g. ['pytest -q*', 'pnpm typecheck']) or omit/pass [] for read-only file scouting.
    """
    client = _client()
    on_progress = _make_progress_hook(ctx)
    allow = list(command_allowlist or [])

    def _work() -> dict:
        chosen = select_model(client, model, CONFIG)
        return run_execution(
            client=client,
            model=chosen,
            task=question,
            working_dir=working_dir,
            command_allowlist=allow,
            max_turns=max_turns,
            command_timeout=CONFIG.command_timeout,
            read_only=True,
            on_progress=on_progress,
        )

    return await asyncio.to_thread(_work)


@mcp.tool(annotations=_annotations(read_only=True, destructive=False))
async def local_consult(
    prompt: str,
    context: Optional[str] = None,
    model: Optional[str] = None,
) -> dict:
    """One-shot local reasoning with no tools or filesystem/shell access.

    WHEN TO USE:
    - Quick adversarial second opinion, edge-case checklist on a short snippet/spec, or
      drafting repetitive text/regex/SQL transformations from inline `context` (<8K tokens).
    DO NOT paste huge files just to avoid editing them yourself.
    """
    client = _client()

    def _work() -> dict:
        chosen = select_model(client, model, CONFIG)
        messages = []
        if context:
            messages.append({"role": "system", "content": context})
        messages.append({"role": "user", "content": prompt})
        msg = client.chat(chosen, messages, tools=None)
        return {"model": chosen, "response": msg.get("content", "")}

    return await asyncio.to_thread(_work)


@mcp.tool(annotations=_annotations(read_only=False, destructive=False))
async def local_models(
    action: str = "list",
    name: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """Inspect local Ollama models & RAM auto-routing (`action='list'`) or download `name` (`action='pull'`)."""
    client = _client()
    if action == "list":
        return await asyncio.to_thread(shape_models_list, client, CONFIG)
    if action == "pull":
        if CONFIG.read_only:
            return {"error": "pull is disabled because LOCAL_AGENT_READONLY=1"}
        if not name:
            return {"error": "pull requires a model name"}
        on_progress = _make_progress_hook(ctx)
        return await asyncio.to_thread(client.pull_model, name, on_progress)
    return {"error": f"Unknown action: {action!r} (use 'list' or 'pull')"}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
