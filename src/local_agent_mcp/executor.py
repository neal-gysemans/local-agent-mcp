import json
from typing import Callable, Optional

from . import fs_tools

HARD_TURN_CAP = 6
SCOUT_TURN_CAP = 6
REPORT_CMD_PREVIEW_CHARS = 800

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
        "description": "Run a shell command inside the working directory. Only commands matching the allowlist run.",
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
    EDIT_FILE_TOOL,
    WRITE_FILE_TOOL,
    RUN_COMMAND_TOOL,
]


def _build_tools(read_only: bool, has_commands: bool) -> list[dict]:
    tools = [READ_FILE_TOOL, LIST_FILES_TOOL]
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
            "question accurately and concisely using only the provided read/list/command tools.\n"
            f"Allowed command patterns: {allow}\n"
            f"You have at most {max_turns} turns. Call tools directly without preamble prose, "
            "and batch independent tool calls in the same turn whenever possible. Once ready, "
            "reply with a compact plain-text report citing exact relative file:line locations "
            "and key findings (no raw log dumps, no tool calls)."
        )
    return (
        "You are a local execution agent. Implement EXACTLY the user's task using the "
        "provided tools. Stay strictly within the working directory. Prefer edit_file for "
        "surgical changes to existing files and write_file for creating new files.\n"
        f"Allowed command patterns: {allow}\n"
        f"You have at most {max_turns} turns. Call tools directly without preamble prose, and "
        "batch independent reads/edits in a single turn where safe. When the task is done, "
        "reply with a brief plain-text summary (no tool calls) describing what you changed "
        "and any verification result."
    )


def _dispatch(
    name: str,
    args: dict,
    working_dir: str,
    allowlist: list[str],
    timeout: int,
    read_only: bool,
) -> dict:
    if read_only and name in {"write_file", "edit_file"}:
        return {"ok": False, "error": f"Tool {name!r} is disabled in read-only mode"}
    if name == "read_file":
        return fs_tools.read_file(
            working_dir,
            args.get("path", ""),
            start_line=args.get("start_line"),
            end_line=args.get("end_line"),
        )
    if name == "list_files":
        return fs_tools.list_files(working_dir, args.get("subdir", "."))
    if name == "edit_file":
        return fs_tools.edit_file(
            working_dir,
            args.get("path", ""),
            args.get("old_text", ""),
            args.get("new_text", ""),
            bool(args.get("replace_all", False)),
        )
    if name == "write_file":
        return fs_tools.write_file(
            working_dir,
            args.get("path", ""),
            args.get("content", ""),
        )
    if name == "run_command":
        return fs_tools.run_command(
            working_dir,
            args.get("command", ""),
            allowlist,
            timeout,
        )
    return {"ok": False, "error": f"Unknown tool: {name}"}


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
    cap = SCOUT_TURN_CAP if read_only else HARD_TURN_CAP
    turns = max(1, min(max_turns, cap))
    tools = _build_tools(read_only=read_only, has_commands=bool(command_allowlist))

    def progress(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    messages = [
        {
            "role": "system",
            "content": _system_prompt(command_allowlist, turns, read_only),
        },
        {
            "role": "user",
            "content": task,
        },
    ]
    files_changed: list[str] = []
    commands_run: list[dict] = []
    steps: list[dict] = []
    transcript: list[dict] = []
    skip_count = 0

    def _record_file(path: str) -> None:
        if path not in files_changed:
            files_changed.append(path)

    def _finalize(status: str, summary: str, turns_used: int) -> dict:
        out: dict = {
            "status": status,
            "model": model,
            "turns_used": turns_used,
            "summary": summary,
            "files_changed": files_changed,
            "commands_run": commands_run,
            "steps": steps,
        }
        if include_transcript:
            out["transcript"] = transcript
        return out

    for turn in range(1, turns + 1):
        try:
            msg = client.chat(model=model, messages=messages, tools=tools)
        except Exception as exc:
            return _finalize("error", f"Ollama connection error on turn {turn}: {exc}", turn)

        tool_calls = msg.get("tool_calls") or []
        messages.append({
            "role": "assistant",
            "content": msg.get("content", ""),
            "tool_calls": tool_calls,
        })

        if not tool_calls:
            is_last_turn = turn == turns
            has_done_work = len(steps) > 0
            if not is_last_turn and not has_done_work:
                skip_count += 1
                progress(f"turn {turn}: no tool calls (skip #{skip_count}), nudging model")
                tool_names = ", ".join(t["function"]["name"] for t in tools)
                if skip_count == 1:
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
                summary = "[WARNING: no tools were used — task may not be complete] " + summary
            return _finalize(status, summary, turn)

        for call in tool_calls:
            fn = call["function"]
            name = fn["name"]
            args = fn.get("arguments", {}) or {}
            result = _dispatch(
                name,
                args,
                working_dir,
                command_allowlist,
                command_timeout,
                read_only,
            )
            ok = bool(result.get("ok"))
            progress(f"turn {turn}: {name} -> {'ok' if ok else 'error'}")
            target = (
                args.get("path")
                or args.get("subdir")
                or args.get("command")
                or ""
            )
            step_entry: dict = {"turn": turn, "tool": name, "target": target, "ok": ok}
            if not ok and result.get("error"):
                step_entry["error"] = fs_tools.truncate_middle(str(result["error"]), 200)
            steps.append(step_entry)
            if include_transcript:
                transcript.append({"turn": turn, "tool": name, "args": args, "result": result})

            if name in {"write_file", "edit_file"} and ok:
                _record_file(result["path"])
            if name == "run_command" and ok:
                commands_run.append({
                    "command": args.get("command", ""),
                    "exit_code": result["exit_code"],
                    "stdout": fs_tools.truncate_middle(result["stdout"], REPORT_CMD_PREVIEW_CHARS),
                    "stderr": fs_tools.truncate_middle(result["stderr"], REPORT_CMD_PREVIEW_CHARS),
                })
            messages.append({
                "role": "tool",
                "name": name,
                "tool_name": name,
                "content": json.dumps(result, ensure_ascii=False),
            })

    progress(f"turn limit ({turns}) reached")
    return _finalize(
        "turn_limit_reached",
        "Turn limit reached before the agent reported completion.",
        turns,
    )
