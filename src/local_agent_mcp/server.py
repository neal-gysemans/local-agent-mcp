import asyncio
import importlib
import threading
from typing import Any, Awaitable, Callable, Optional

try:
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.types import ToolAnnotations
except ImportError:  # pragma: no cover - mcp 1.x fallback
    _fastmcp: Any = importlib.import_module("mcp.server.fastmcp")
    Context = _fastmcp.Context
    MCPServer = _fastmcp.FastMCP
    ToolAnnotations = None

from . import fs_tools
from .config import Config, estimate_reclaimable_ram_gib, resolve_model
from .executor import SUMMARY_MAX_CHARS, run_execution
from .ollama_client import OllamaClient

CONSULT_RESPONSE_MAX_CHARS = 8_000
_MAX_CLIENT_CACHE = 16

CONFIG = Config.from_env()
_CLIENT_CACHE: dict[tuple[str, int, float], OllamaClient] = {}
_CLIENT_CACHE_LOCK = threading.Lock()


def _annotations(*, read_only: bool, destructive: bool = False):
    if ToolAnnotations is None:
        return None
    return ToolAnnotations(
        read_only_hint=read_only,
        destructive_hint=destructive,
        open_world_hint=False,
    )


def _normalize_model_arg(requested: Optional[str], cfg: Config) -> str:
    return (requested or "").strip() or (cfg.default_model or "").strip() or "auto"


def _client(config: Optional[Config] = None) -> OllamaClient:
    cfg = config if config is not None else CONFIG
    key = (cfg.ollama_host, cfg.num_ctx, cfg.ollama_timeout)
    with _CLIENT_CACHE_LOCK:
        cached = _CLIENT_CACHE.get(key)
        if cached is None:
            if len(_CLIENT_CACHE) >= _MAX_CLIENT_CACHE:
                _CLIENT_CACHE.pop(next(iter(_CLIENT_CACHE)), None)
            cached = OllamaClient(
                cfg.ollama_host,
                num_ctx=cfg.num_ctx,
                timeout=cfg.ollama_timeout,
            )
            _CLIENT_CACHE[key] = cached
        return cached


def _installed_sizes(models: list[dict]) -> dict[str, int]:
    return {
        m["name"]: int(m["size"])
        for m in models
        if m.get("name") and m.get("size") is not None
    }


def select_model(
    client,
    requested: Optional[str] = None,
    config: Optional[Config] = None,
) -> str:
    """Resolve `requested` (or 'auto') against installed/running Ollama models, sizes & RAM."""
    cfg = config if config is not None else CONFIG
    req = _normalize_model_arg(requested, cfg)
    if req.lower() != "auto":
        return req
    models = client.list_models()
    installed = [m["name"] for m in models if m.get("name")]
    running = client.list_running() if hasattr(client, "list_running") else []
    reclaimable = estimate_reclaimable_ram_gib()
    return resolve_model(
        req,
        cfg,
        installed=installed,
        running=running,
        reclaimable_gib=reclaimable,
        installed_sizes=_installed_sizes(models),
    )


def shape_models_list(client, config: Optional[Config] = None) -> dict:
    """Pure shaping helper (unit-tested): wrap installed/running models & auto-routing info."""
    cfg = config if config is not None else CONFIG
    models = client.list_models()
    running = client.list_running() if hasattr(client, "list_running") else []
    reclaimable = estimate_reclaimable_ram_gib()
    installed_names = [m["name"] for m in models if m.get("name")]
    auto_selected = resolve_model(
        "auto",
        cfg,
        installed=installed_names,
        running=running,
        reclaimable_gib=reclaimable,
        installed_sizes=_installed_sizes(models),
    )
    return {
        "models": models,
        "running": running,
        "reclaimable_ram_gib": reclaimable,
        "auto_selected_model": auto_selected,
        "read_only": cfg.read_only,
    }


async def _noop_flush() -> None:
    return None


def _make_progress_hook(
    ctx: Optional[Context],
) -> tuple[Optional[Callable[[str], None]], Callable[[], Awaitable[None]]]:
    if ctx is None:
        return None, _noop_flush
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None, _noop_flush

    step = 0
    pending: set[asyncio.Task] = set()

    async def _safe_report(current: int, text: str) -> None:
        try:
            await ctx.report_progress(progress=float(current), message=text)
        except Exception:
            pass

    def _schedule(current: int, text: str) -> None:
        if loop.is_closed():
            return
        task = loop.create_task(_safe_report(current, text))
        pending.add(task)
        task.add_done_callback(pending.discard)

    def _emit(msg: str) -> None:
        nonlocal step
        step += 1
        current = step
        try:
            loop.call_soon_threadsafe(_schedule, current, msg)
        except RuntimeError:
            pass

    async def _flush() -> None:
        # Yield once so scheduled _schedule callbacks create their tasks, then await
        # a bounded snapshot once (never loop on `while pending:`, since already-done
        # tasks return from gather synchronously before done_callbacks fire).
        await asyncio.sleep(0)
        tasks = [t for t in list(pending) if not t.done()]
        pending.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    return _emit, _flush


def _cap_response(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return fs_tools.truncate_middle(text, max_chars)


def _error_report(model_label: str, exc: Exception) -> dict:
    return {
        "status": "error",
        "model": model_label,
        "turns_used": 0,
        "summary": _cap_response(f"Ollama connection error: {exc}", SUMMARY_MAX_CHARS),
        "files_changed": [],
        "commands_run": [],
        "steps": [],
    }


async def _handle_execute(
    *,
    task: str,
    working_dir: str,
    command_allowlist: list[str],
    model: Optional[str],
    max_turns: int,
    ctx: Optional[Context],
    bound_config: Optional[Config],
) -> dict:
    cfg = bound_config if bound_config is not None else CONFIG
    if cfg.read_only:
        return {
            "status": "refused",
            "error": "local_execute is disabled because LOCAL_AGENT_READONLY=1 (use local_scout or local_consult).",
        }

    allow = list(command_allowlist or [])
    on_progress, flush = _make_progress_hook(ctx)

    def _work() -> dict:
        chosen = _normalize_model_arg(model, cfg)
        try:
            client = _client(cfg)
            chosen = select_model(client, model, cfg)
            return run_execution(
                client=client,
                model=chosen,
                task=task,
                working_dir=working_dir,
                command_allowlist=allow,
                max_turns=max_turns,
                command_timeout=cfg.command_timeout,
                read_only=False,
                on_progress=on_progress,
            )
        except Exception as exc:
            return _error_report(chosen, exc)

    res = await asyncio.to_thread(_work)
    await flush()
    return res


async def _handle_scout(
    *,
    question: str,
    working_dir: str,
    command_allowlist: Optional[list[str]],
    model: Optional[str],
    max_turns: int,
    ctx: Optional[Context],
    bound_config: Optional[Config],
) -> dict:
    cfg = bound_config if bound_config is not None else CONFIG
    allow = list(command_allowlist or [])
    if cfg.read_only and allow:
        return {
            "status": "refused",
            "error": (
                "command_allowlist is disabled in local_scout when LOCAL_AGENT_READONLY=1 "
                "(omit command_allowlist or pass [] for pure read-only file scouting)."
            ),
        }

    on_progress, flush = _make_progress_hook(ctx)

    def _work() -> dict:
        chosen = _normalize_model_arg(model, cfg)
        try:
            client = _client(cfg)
            chosen = select_model(client, model, cfg)
            return run_execution(
                client=client,
                model=chosen,
                task=question,
                working_dir=working_dir,
                command_allowlist=allow,
                max_turns=max_turns,
                command_timeout=cfg.command_timeout,
                read_only=True,
                on_progress=on_progress,
            )
        except Exception as exc:
            return _error_report(chosen, exc)

    res = await asyncio.to_thread(_work)
    await flush()
    return res


async def _handle_consult(
    *,
    prompt: str,
    context: Optional[str],
    model: Optional[str],
    bound_config: Optional[Config],
) -> dict:
    cfg = bound_config if bound_config is not None else CONFIG

    def _work() -> dict:
        chosen = _normalize_model_arg(model, cfg)
        try:
            client = _client(cfg)
            chosen = select_model(client, model, cfg)
            messages = []
            if context:
                messages.append({"role": "system", "content": context})
            messages.append({"role": "user", "content": prompt})
            msg = client.chat(chosen, messages, tools=None)
            content = msg.get("content", "") or ""
            return {
                "model": chosen,
                "response": _cap_response(content, CONSULT_RESPONSE_MAX_CHARS),
            }
        except Exception as exc:
            return {
                "status": "error",
                "model": chosen,
                "error": f"Ollama connection error: {exc}",
                "response": "",
            }

    return await asyncio.to_thread(_work)


async def _handle_models(
    *,
    action: str,
    name: Optional[str],
    ctx: Optional[Context],
    bound_config: Optional[Config],
) -> dict:
    cfg = bound_config if bound_config is not None else CONFIG
    act = (action or "list").strip().lower()
    if act == "list":
        def _list_work() -> dict:
            try:
                client = _client(cfg)
                return shape_models_list(client, cfg)
            except Exception as exc:
                return {"status": "error", "error": f"Ollama connection error: {exc}"}

        return await asyncio.to_thread(_list_work)

    if act == "pull":
        if cfg.read_only:
            return {
                "status": "refused",
                "error": "pull is disabled because LOCAL_AGENT_READONLY=1",
            }
        clean_name = (name or "").strip()
        if not clean_name:
            return {"status": "error", "error": "pull requires a model name"}
        on_progress, flush = _make_progress_hook(ctx)

        def _pull_work() -> dict:
            try:
                client = _client(cfg)
                return client.pull_model(clean_name, on_progress)
            except Exception as exc:
                return {"status": "error", "error": f"Ollama connection error: {exc}"}

        res = await asyncio.to_thread(_pull_work)
        await flush()
        return res

    return {
        "status": "error",
        "error": f"Unknown action: {action!r} (use 'list' or 'pull')",
    }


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
    - Scope `command_allowlist` tightly to single commands (e.g. ['pytest tests/test_x.py*']);
      shell chaining/pipes (`&&`, `;`, `|`) and bare `*` are rejected. Pass [] for files-only.
    - Returns a compact report (status, model, summary, files_changed, commands_run, steps).
    """
    return await _handle_execute(
        task=task,
        working_dir=working_dir,
        command_allowlist=command_allowlist,
        model=model,
        max_turns=max_turns,
        ctx=ctx,
        bound_config=None,
    )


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
    to single read-only commands (e.g. ['pytest -q*', 'pnpm typecheck']) or omit/pass [] for
    pure file scouting (required when LOCAL_AGENT_READONLY=1).
    """
    return await _handle_scout(
        question=question,
        working_dir=working_dir,
        command_allowlist=command_allowlist,
        model=model,
        max_turns=max_turns,
        ctx=ctx,
        bound_config=None,
    )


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
    return await _handle_consult(
        prompt=prompt,
        context=context,
        model=model,
        bound_config=None,
    )


async def local_models(
    action: str = "list",
    name: Optional[str] = None,
    ctx: Optional[Context] = None,
) -> dict:
    """Inspect local Ollama models & RAM auto-routing (`action='list'`) or download `name` (`action='pull'`)."""
    return await _handle_models(
        action=action,
        name=name,
        ctx=ctx,
        bound_config=None,
    )


def build_mcp_server(config: Optional[Config] = None) -> MCPServer:
    """Construct an MCPServer instance, omitting `local_execute` when `config.read_only` is True."""
    srv = MCPServer("local-agent-mcp")
    effective_cfg = config if config is not None else CONFIG
    bound = config

    if not effective_cfg.read_only:
        @srv.tool(name="local_execute", description=local_execute.__doc__, annotations=_annotations(read_only=False, destructive=False))
        async def _srv_local_execute(
            task: str,
            working_dir: str,
            command_allowlist: list[str],
            model: Optional[str] = None,
            max_turns: int = 5,
            ctx: Optional[Context] = None,
        ) -> dict:
            return await _handle_execute(
                task=task,
                working_dir=working_dir,
                command_allowlist=command_allowlist,
                model=model,
                max_turns=max_turns,
                ctx=ctx,
                bound_config=bound,
            )

    @srv.tool(name="local_scout", description=local_scout.__doc__, annotations=_annotations(read_only=True, destructive=False))
    async def _srv_local_scout(
        question: str,
        working_dir: str,
        command_allowlist: Optional[list[str]] = None,
        model: Optional[str] = None,
        max_turns: int = 5,
        ctx: Optional[Context] = None,
    ) -> dict:
        return await _handle_scout(
            question=question,
            working_dir=working_dir,
            command_allowlist=command_allowlist,
            model=model,
            max_turns=max_turns,
            ctx=ctx,
            bound_config=bound,
        )

    @srv.tool(name="local_consult", description=local_consult.__doc__, annotations=_annotations(read_only=True, destructive=False))
    async def _srv_local_consult(
        prompt: str,
        context: Optional[str] = None,
        model: Optional[str] = None,
    ) -> dict:
        return await _handle_consult(
            prompt=prompt,
            context=context,
            model=model,
            bound_config=bound,
        )

    @srv.tool(
        name="local_models",
        description=local_models.__doc__,
        annotations=_annotations(read_only=effective_cfg.read_only, destructive=False),
    )
    async def _srv_local_models(
        action: str = "list",
        name: Optional[str] = None,
        ctx: Optional[Context] = None,
    ) -> dict:
        return await _handle_models(
            action=action,
            name=name,
            ctx=ctx,
            bound_config=bound,
        )

    return srv


mcp = build_mcp_server()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
