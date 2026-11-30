import os
import subprocess
import sys
from typing import Optional

from .safety import PathEscapeError, command_allowed, resolve_within

IGNORED_DIRS = frozenset({
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".next",
    ".nuxt",
    ".astro",
    ".svelte-kit",
    ".turbo",
    ".wrangler",
    "dist",
    "build",
    "coverage",
})
IGNORED_FILES = frozenset({".DS_Store"})


def truncate_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max((max_chars - 64) // 2, 0)
    omitted = len(text) - (2 * half)
    return f"{text[:half]}\n... [truncated {omitted} chars] ...\n{text[-half:]}"


def read_file(
    working_dir: str,
    path: str,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    max_chars: int = 60_000,
) -> dict:
    try:
        full = resolve_within(working_dir, path)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}
    if not os.path.isfile(full):
        return {"ok": False, "error": f"File not found: {path}"}

    with open(full, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()

    if start_line is not None or end_line is not None:
        lines = raw.splitlines(keepends=True)
        total = len(lines)
        s = max(1, int(start_line or 1))
        e = min(total, int(end_line if end_line is not None else total))
        content = "".join(lines[s - 1 : e]) if s <= e else ""
        truncated = len(content) > max_chars
        return {
            "ok": True,
            "content": truncate_middle(content, max_chars),
            "start_line": s,
            "end_line": e,
            "total_lines": total,
            **({"truncated": True} if truncated else {}),
        }

    truncated = len(raw) > max_chars
    out: dict = {"ok": True, "content": truncate_middle(raw, max_chars)}
    if truncated:
        out["truncated"] = True
    return out


def list_files(working_dir: str, subdir: str = ".", max_files: int = 500) -> dict:
    try:
        base = resolve_within(working_dir, subdir)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}
    if not os.path.isdir(base):
        return {"ok": False, "error": f"Directory not found: {subdir}"}
    root = os.path.realpath(working_dir)
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for name in filenames:
            if name in IGNORED_FILES:
                continue
            rel = os.path.relpath(os.path.join(dirpath, name), root)
            files.append(rel.replace(os.sep, "/"))
    files.sort()
    total = len(files)
    if total > max_files:
        return {
            "ok": True,
            "files": files[:max_files],
            "truncated": True,
            "total_files": total,
        }
    return {"ok": True, "files": files}


def write_file(working_dir: str, path: str, content: str) -> dict:
    try:
        full = resolve_within(working_dir, path)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}
    parent = os.path.dirname(full)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(full, "w", encoding="utf-8") as f:
        f.write(content)
    rel = os.path.relpath(full, os.path.realpath(working_dir)).replace(os.sep, "/")
    return {"ok": True, "path": rel}


def edit_file(
    working_dir: str,
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
) -> dict:
    try:
        full = resolve_within(working_dir, path)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}
    if not os.path.isfile(full):
        return {"ok": False, "error": f"File not found: {path}"}
    if not old_text:
        return {"ok": False, "error": "old_text must not be empty"}

    with open(full, "r", encoding="utf-8", errors="replace") as f:
        current = f.read()

    count = current.count(old_text)
    if count == 0:
        return {
            "ok": False,
            "error": f"old_text not found in {path}; call read_file first for exact context",
        }
    if count > 1 and not replace_all:
        return {
            "ok": False,
            "error": (
                f"old_text matched {count} times in {path}; include more surrounding "
                "lines or pass replace_all=true"
            ),
        }

    updated = (
        current.replace(old_text, new_text)
        if replace_all
        else current.replace(old_text, new_text, 1)
    )
    with open(full, "w", encoding="utf-8") as f:
        f.write(updated)
    rel = os.path.relpath(full, os.path.realpath(working_dir)).replace(os.sep, "/")
    return {
        "ok": True,
        "path": rel,
        "replacements": count if replace_all else 1,
    }


def run_command(
    working_dir: str,
    command: str,
    allowlist: list[str],
    timeout: int,
    max_output_chars: int = 12_000,
) -> dict:
    if not command_allowed(command, allowlist):
        return {
            "ok": False,
            "error": f"Command not allowed by allowlist: {command!r}",
        }
    env = os.environ.copy()
    py_bin = os.path.dirname(sys.executable)
    if py_bin:
        path_parts = env.get("PATH", "").split(os.pathsep)
        if py_bin not in path_parts:
            env["PATH"] = os.pathsep.join([py_bin, *path_parts])

    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=working_dir,
            env=env,
            timeout=timeout,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Command timed out after {timeout}s"}
    return {
        "ok": True,
        "exit_code": proc.returncode,
        "stdout": truncate_middle(proc.stdout, max_output_chars),
        "stderr": truncate_middle(proc.stderr, max_output_chars),
    }
