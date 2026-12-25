import json
from typing import Any, Callable, Optional

from . import fs_tools, safety

HARD_TURN_CAP = 6
SCOUT_TURN_CAP = 6
REPORT_CMD_PREVIEW_CHARS = 800
SCOUT_CMD_PREVIEW_CHARS = 400
TOTAL_CMD_PREVIEW_BUDGET = 3_200
SUMMARY_MAX_CHARS = 4_000
CMD_MAX_CHARS = 200
TARGET_MAX_CHARS = 200

READ_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a UTF-8 text file (optionally bounded by 1-based line numbers).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to working dir"},
                "start_line": {"type": "integer", "description": "Optional 1-based start line"},
                "end_line": {"type": "integer", "description": "Optional 1-based inclusive end line"},
            },
            "required": ["path"],
        },
    },
}

LIST_FILES_TOOL = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List project files under a subdirectory (automatically skips .git, node_modules, .venv, dist, build).",
        "parameters": {
            "type": "object",
            "properties": {
                "subdir": {"type": "string", "description": "Subdir relative to working dir; use '.' for root"},
            },
            "required": ["subdir"],
        },
    },
}

SEARCH_FILES_TOOL = {
    "type": "function",
    "function": {
        "name": "search_files",
        "description": "Fast case-insensitive text or regex search returning exact `file:line: snippet` hits. ALWAYS prefer this before reading large files.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Substring or regex pattern to find"},
                "subdir": {"type": "string", "description": "Optional subdir or file relative to working dir (default '.')"},
                "regex": {"type": "boolean", "description": "Interpret query as a regex if true (default false)"},
            },
            "required": ["query"],
        },
    },
}

EDIT_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Surgically replace exact text inside an existing UTF-8 file. Prefer this over write_file whenever modifying existing files.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to working dir"},
                "old_text": {"type": "string", "description": "Exact existing snippet to replace"},
                "new_text": {"type": "string", "description": "Replacement snippet"},
                "replace_all": {"type": "boolean", "description": "Replace every occurrence if true (default false)"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
}

WRITE_FILE_TOOL = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Create a new UTF-8 file or completely overwrite a small file within the working directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
}

RUN_COMMAND_TOOL = {
    "type": "function",
    "function": {
        "name": "run_command",
        "description": (
            "Run a single allowlisted command inside the working directory "
            "(shell=False: no chaining with &&/;/||, pipes, or redirection)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
            },
            "required": ["command"],
        },
    },
}

TOOL_DEFS = [
    READ_FILE_TOOL,
    LIST_FILES_TOOL,
    SEARCH_FILES_TOOL,
    EDIT_FILE_TOOL,
    WRITE_FILE_TOOL,
    RUN_COMMAND_TOOL,
]


def _cap_text(text: str, max_chars: int) -> str:
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    return fs_tools.truncate_middle(text, max_chars)


def _build_tools(read_only: bool, has_commands: bool) -> list[dict]:
    tools = [SEARCH_FILES_TOOL, READ_FILE_TOOL, LIST_FILES_TOOL]
    if not read_only:
        tools.extend([EDIT_FILE_TOOL, WRITE_FILE_TOOL])
    if has_commands:
        tools.append(RUN_COMMAND_TOOL)
    return tools


def _system_prompt(allowlist: list[str], max_turns: int, read_only: bool) -> str:
    allow = ", ".join(allowlist) if allowlist else "(none — no commands permitted)"
    if read_only:
        return (
            "You are a fast, read-only codebase and test/log scout. Answer the user's "
            "question accurately and concisely using only the provided search/read/list/command tools.\n"
            f"Allowed single-command patterns (no shell operators/pipes): {allow}\n"
            f"You have at most {max_turns} turns. Use `search_files` first to pinpoint exact "
            "file:line locations, then `read_file` with `start_line`/`end_line` on large files "
            "(never re-read whole large files). Batch independent tool calls in the same turn. "
            "Once ready, reply with a compact plain-text report citing exact relative file:line "
            "locations and key findings (no raw log dumps, no tool calls)."
        )
    return (
        "You are a local execution agent. Implement EXACTLY the user's task using the "
        "provided tools. Stay strictly within the working directory. Use `search_files` "
        "and line-ranged `read_file` to inspect large files efficiently; prefer `edit_file` "
        "for surgical changes to existing files and `write_file` for creating new files.\n"
        f"Allowed single-command patterns (no shell operators/pipes): {allow}\n"
        f"You have at most {max_turns} turns. Call tools directly without preamble prose, and "
        "batch independent reads/edits in a single turn where safe. When the task is done, "
        "reply with a brief plain-text summary (no tool calls) describing what you changed "
        "and any verification result."
    )


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"true", "1", "yes", "on"}:
            return True
        if s in {"false", "0", "no", "off", ""}:
            return False
        raise ValueError(f"Invalid boolean value: {val!r}")
    raise TypeError(f"Expected boolean, got {type(val).__name__}")


def _dispatch(
    name: str,
    args: dict,
    working_dir: str,
    allowlist: list[str],
    timeout: int,
    read_only: bool,
) -> dict:
    try:
        if read_only and name in {"write_file", "edit_file"}:
            return {"ok": False, "error": f"Tool {name!r} is disabled in read-only mode"}
        if name == "read_file":
            if args.get("path") is None:
                return {"ok": False, "error": "path is required"}
            return fs_tools.read_file(
                working_dir,
                args["path"],
                start_line=args.get("start_line"),
                end_line=args.get("end_line"),
            )
        if name == "list_files":
            subdir = args.get("subdir")
            return fs_tools.list_files(working_dir, "." if subdir is None else subdir)
        if name == "search_files":
            subdir = args.get("subdir")
            query = args.get("query")
            return fs_tools.search_files(
                working_dir,
                "" if query is None else query,
                subdir="." if subdir is None else subdir,
                regex=_coerce_bool(args.get("regex"), False),
            )
        if name == "edit_file":
            if args.get("path") is None:
                return {"ok": False, "error": "path is required"}
            if "old_text" not in args or args["old_text"] is None:
                return {"ok": False, "error": "old_text is required"}
            if "new_text" not in args or args["new_text"] is None:
                return {"ok": False, "error": "new_text is required"}
            return fs_tools.edit_file(
                working_dir,
                args["path"],
                args["old_text"],
                args["new_text"],
                _coerce_bool(args.get("replace_all"), False),
            )
        if name == "write_file":
            if args.get("path") is None:
                return {"ok": False, "error": "path is required"}
            if "content" not in args or args["content"] is None:
                return {"ok": False, "error": "content is required"}
            return fs_tools.write_file(
                working_dir,
                args["path"],
                args["content"],
            )
        if name == "run_command":
            cmd = args.get("command")
            return fs_tools.run_command(
                working_dir,
                "" if cmd is None else cmd,
                allowlist,
                timeout,
                read_only=read_only,
            )
        return {"ok": False, "error": f"Unknown tool: {name}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_execution(
    *,
    client,
    model: str,
    task: str,
    working_dir: str,
    command_allowlist: list[str],
    max_turns: int,
    command_timeout: int,
    read_only: bool = False,
    include_transcript: bool = False,
    on_progress: Optional[Callable[[str], None]] = None,
) -> dict:
    files_changed: list[str] = []
    commands_run: list[dict] = []
    steps: list[dict] = []
    transcript: list[dict] = []

    def _finalize(status: str, summary: str, turns_used: int) -> dict:
        out: dict = {
            "status": status,
            "model": model,
            "turns_used": turns_used,
            "summary": _cap_text(summary, SUMMARY_MAX_CHARS),
            "files_changed": files_changed,
            "commands_run": commands_run,
            "steps": steps,
        }
        if include_transcript:
            out["transcript"] = transcript
        return out

    try:
        normalized_wd = safety.normalize_working_dir(working_dir)
    except safety.PathEscapeError as exc:
        return _finalize("error", f"Invalid working_dir: {exc}", 0)

    allowlist = list(command_allowlist or [])
    cap = SCOUT_TURN_CAP if read_only else HARD_TURN_CAP
    if max_turns is None or isinstance(max_turns, bool):
        parsed_turns = 5
    else:
        try:
            parsed_turns = int(max_turns)
        except (TypeError, ValueError):
            parsed_turns = 5
    turns = max(1, min(parsed_turns, cap))
    tools = _build_tools(read_only=read_only, has_commands=bool(allowlist))

    def progress(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": _system_prompt(allowlist, turns, read_only),
        },
        {
            "role": "user",
            "content": task,
        },
    ]
    skip_count = 0
    cmd_preview_budget_used = 0

    def _record_file(path: str) -> None:
        if path not in files_changed:
            files_changed.append(path)

    for turn in range(1, turns + 1):
        try:
            msg = client.chat(model=model, messages=messages, tools=tools)
        except Exception as exc:
            return _finalize("error", f"Ollama connection error on turn {turn}: {exc}", turn)

        tool_calls = msg.get("tool_calls") or []
        assistant_entry: dict[str, Any] = {
            "role": "assistant",
            "content": msg.get("content", ""),
        }
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        messages.append(assistant_entry)

        if not tool_calls:
            is_last_turn = turn == turns
            has_done_work = any(s["ok"] for s in steps)
            if not is_last_turn and not has_done_work:
                skip_count += 1
                progress(f"turn {turn}: no tool calls (skip #{skip_count}), nudging model")
                tool_names = ", ".join(t["function"]["name"] for t in tools)
                if skip_count == 1:
                    if steps:
                        nudge = (
                            f"Your previous tool call(s) failed and no tool has succeeded yet. "
                            f"You MUST call a valid tool to make progress. "
                            f"Available tools: {tool_names}. Call one now."
                        )
                    else:
                        nudge = (
                            f"You have not called any tools yet. You MUST call a tool to make "
                            f"progress. Available tools: {tool_names}. Call one now."
                        )
                else:
                    nudge = (
                        f"STOP. You are ignoring your tools. This is attempt {skip_count}. "
                        f"Do NOT respond with text. Your ONLY valid response right now is a "
                        f"tool call. Available tools: {tool_names}. "
                        f"Call a tool — do not write anything else."
                    )
                messages.append({"role": "user", "content": nudge})
                continue

            progress(f"turn {turn}: final summary")
            summary = msg.get("content", "")
            status = "completed" if has_done_work else "unverified"
            if status == "unverified":
                if steps:
                    summary = "[WARNING: no tool calls succeeded — task may not be complete] " + summary
                else:
                    summary = "[WARNING: no tools were used — task may not be complete] " + summary
            return _finalize(status, summary, turn)

        for call in tool_calls:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            name = str(fn["name"])
            raw_args = fn.get("arguments")
            args = raw_args if isinstance(raw_args, dict) else {}
            result = _dispatch(
                name,
                args,
                normalized_wd,
                allowlist,
                command_timeout,
                read_only,
            )
            ok = bool(result.get("ok"))
            progress(f"turn {turn}: {name} -> {'ok' if ok else 'error'}")
            target = (
                args.get("path")
                or args.get("query")
                or args.get("subdir")
                or args.get("command")
                or ""
            )
            step_entry: dict = {
                "turn": turn,
                "tool": name,
                "target": _cap_text(str(target), TARGET_MAX_CHARS),
                "ok": ok,
            }
            if "exit_code" in result:
                step_entry["exit_code"] = result["exit_code"]
            if not ok and result.get("error"):
                step_entry["error"] = _cap_text(str(result["error"]), 200)
            steps.append(step_entry)
            if include_transcript:
                transcript.append({"turn": turn, "tool": name, "args": args, "result": result})

            if name in {"write_file", "edit_file"} and ok:
                _record_file(result["path"])
            if name == "run_command" and ok:
                exit_code = result["exit_code"]
                cmd_entry: dict = {
                    "command": _cap_text(str(args.get("command", "")), CMD_MAX_CHARS),
                    "exit_code": exit_code,
                }
                if read_only and exit_code == 0:
                    pass  # omit stdout/stderr on clean exit in local_scout
                elif cmd_preview_budget_used < TOTAL_CMD_PREVIEW_BUDGET:
                    per_stream_cap = (
                        SCOUT_CMD_PREVIEW_CHARS if read_only else REPORT_CMD_PREVIEW_CHARS
                    )
                    remaining = TOTAL_CMD_PREVIEW_BUDGET - cmd_preview_budget_used
                    out_preview = _cap_text(
                        str(result.get("stdout", "")),
                        min(per_stream_cap, remaining),
                    )
                    cmd_preview_budget_used += len(out_preview)
                    rem_after_out = TOTAL_CMD_PREVIEW_BUDGET - cmd_preview_budget_used
                    err_preview = (
                        _cap_text(
                            str(result.get("stderr", "")),
                            min(per_stream_cap, rem_after_out),
                        )
                        if rem_after_out > 0
                        else ""
                    )
                    cmd_preview_budget_used += len(err_preview)
                    cmd_entry["stdout"] = out_preview
                    cmd_entry["stderr"] = err_preview
                commands_run.append(cmd_entry)

            messages.append({
                "role": "tool",
                "name": name,
                "tool_name": name,
                "content": json.dumps(result, ensure_ascii=False),
            })

    # Final-turn synthesis: tool calls ran on turn == turns, so synthesize plain-text findings.
    has_done_work = any(s["ok"] for s in steps)
    synth_prompt = (
        "Turn budget reached. Do NOT call any tools; reply with a concise "
        "plain-text summary of your findings or changes so far."
    )
    synth_summary = ""
    try:
        synth_msg = client.chat(
            model=model,
            messages=messages + [{"role": "user", "content": synth_prompt}],
            tools=None,
        )
        synth_summary = (synth_msg.get("content") or "").strip()
    except Exception:
        synth_summary = ""

    if synth_summary:
        progress(f"turn {turns}: synthesized final summary")
        final_status = "completed" if (read_only and has_done_work) else "turn_limit_reached"
        return _finalize(final_status, synth_summary, turns)

    progress(f"turn limit ({turns}) reached")
    return _finalize(
        "turn_limit_reached",
        "Turn limit reached before the agent reported completion.",
        turns,
    )
