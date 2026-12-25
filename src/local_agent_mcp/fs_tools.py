from collections import deque
import math
import os
import re
import signal
import stat
import subprocess
import sys
from typing import Optional

from .safety import (
    PathEscapeError,
    is_protected_secret_path,
    normalize_working_dir,
    parse_and_validate_command,
    resolve_within,
)

MAX_FULL_READ_BYTES = 2 * 1024 * 1024
MAX_EDIT_BYTES = 16 * 1024 * 1024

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
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    half = max((max_chars - 64) // 2, 0)
    if half == 0:
        return text[:max_chars]
    omitted = len(text) - (2 * half)
    return f"{text[:half]}\n... [truncated {omitted} chars] ...\n{text[-half:]}"


class _BoundedMiddleBuffer:
    """Stream chunks in O(max_chars) memory while matching `truncate_middle` output."""

    def __init__(self, max_chars: int) -> None:
        self._max = max(0, max_chars)
        self._half = max((self._max - 64) // 2, 0)
        self.total_chars = 0
        self._head_parts: list[str] = []
        self._head_len = 0
        self._tail_parts: deque[str] = deque()
        self._tail_len = 0

    def append(self, chunk: str) -> None:
        if not chunk:
            return
        c_len = len(chunk)
        self.total_chars += c_len
        if self._max <= 0:
            return

        if self._head_len < self._max:
            need = self._max - self._head_len
            piece = chunk if c_len <= need else chunk[:need]
            self._head_parts.append(piece)
            self._head_len += len(piece)

        if self._half > 0 and self.total_chars > self._max:
            if not self._tail_parts and self.total_chars - c_len > 0:
                prev = "".join(self._head_parts)[: self.total_chars - c_len]
                seed = prev[-self._half :] if len(prev) > self._half else prev
                if seed:
                    self._tail_parts.append(seed)
                    self._tail_len += len(seed)
            tail_piece = chunk[-self._half :] if c_len > self._half else chunk
            self._tail_parts.append(tail_piece)
            self._tail_len += len(tail_piece)
            while len(self._tail_parts) > 1 and (
                self._tail_len - len(self._tail_parts[0]) >= self._half
            ):
                popped = self._tail_parts.popleft()
                self._tail_len -= len(popped)

    def render(self) -> tuple[str, bool]:
        truncated = self.total_chars > self._max
        if self._max <= 0:
            return "", self.total_chars > 0
        if not truncated:
            return "".join(self._head_parts), False
        if self._half == 0:
            return "".join(self._head_parts)[: self._max], True
        head = "".join(self._head_parts)[: self._half]
        tail = "".join(self._tail_parts)[-self._half :]
        omitted = self.total_chars - (2 * self._half)
        return f"{head}\n... [truncated {omitted} chars] ...\n{tail}", True


def _parse_optional_int(value: Optional[int], name: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got bool")
    return int(value)


def _stays_within(root: str, target: str) -> bool:
    try:
        return os.path.commonpath([root, target]) == root
    except ValueError:
        return False


def read_file(
    working_dir: str,
    path: str,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
    max_chars: int = 16_000,
) -> dict:
    try:
        base = normalize_working_dir(working_dir)
        full = resolve_within(base, path)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}

    rel = os.path.relpath(full, base).replace(os.sep, "/")
    if is_protected_secret_path(path) or is_protected_secret_path(rel):
        return {"ok": False, "error": f"Access to protected secret file is denied: {path}"}

    try:
        s_arg = _parse_optional_int(start_line, "start_line")
        e_arg = _parse_optional_int(end_line, "end_line")
    except (ValueError, TypeError) as e:
        return {"ok": False, "error": f"Invalid line range: {e}"}

    try:
        st = os.stat(full)
    except FileNotFoundError:
        return {"ok": False, "error": f"File not found: {path}"}
    except OSError as e:
        return {"ok": False, "error": f"Cannot stat {path}: {e}"}

    if not stat.S_ISREG(st.st_mode):
        if stat.S_ISDIR(st.st_mode):
            return {"ok": False, "error": f"Not a regular file (is a directory): {path}"}
        return {"ok": False, "error": f"Not a regular file: {path}"}

    if s_arg is not None or e_arg is not None:
        s = max(1, s_arg if s_arg is not None else 1)
        buf = _BoundedMiddleBuffer(max_chars)
        total = 0
        try:
            with open(full, "r", encoding="utf-8", errors="replace") as f:
                for line_no, line in enumerate(f, start=1):
                    total = line_no
                    if line_no >= s and (e_arg is None or line_no <= e_arg):
                        buf.append(line)
        except OSError as e:
            return {"ok": False, "error": f"Cannot read {path}: {e}"}

        e = max(0, min(total, e_arg if e_arg is not None else total))
        content, truncated = buf.render() if s <= e else ("", False)
        return {
            "ok": True,
            "content": content,
            "start_line": s,
            "end_line": e,
            "total_lines": total,
            **({"truncated": True} if truncated else {}),
        }

    if st.st_size > MAX_FULL_READ_BYTES:
        return {
            "ok": False,
            "error": (
                f"File {path} is {st.st_size} bytes (exceeds 2 MiB full-read limit); "
                "pass start_line and end_line to read specific line ranges."
            ),
        }

    try:
        with open(full, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
    except OSError as e:
        return {"ok": False, "error": f"Cannot read {path}: {e}"}

    truncated = len(raw) > max_chars
    out: dict = {"ok": True, "content": truncate_middle(raw, max_chars)}
    if truncated:
        out["truncated"] = True
        out["total_lines"] = raw.count("\n") + (1 if raw and not raw.endswith("\n") else 0)
        out["hint"] = "Pass start_line and end_line (or use search_files first) to read targeted sections."
    return out


def search_files(
    working_dir: str,
    query: str,
    subdir: str = ".",
    max_hits: int = 60,
    regex: bool = False,
) -> dict:
    """Fast line-numbered text/regex search across project files within `working_dir`."""
    if not isinstance(query, str) or not query.strip():
        return {"ok": False, "error": "query must not be empty"}

    try:
        root = normalize_working_dir(working_dir)
        base = resolve_within(root, subdir)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}

    sub_rel = os.path.relpath(base, root).replace(os.sep, "/")
    if is_protected_secret_path(subdir) or is_protected_secret_path(sub_rel):
        return {"ok": False, "error": f"Access to protected secret path is denied: {subdir}"}

    if os.path.isfile(base):
        candidate_files = [base]
    elif os.path.isdir(base):
        candidate_files = []
        try:
            for dirpath, dirnames, filenames in os.walk(base):
                kept_dirs: list[str] = []
                for d in dirnames:
                    if d in IGNORED_DIRS:
                        continue
                    d_full = os.path.join(dirpath, d)
                    d_rel = os.path.relpath(d_full, root).replace(os.sep, "/")
                    if is_protected_secret_path(d_rel):
                        continue
                    if not _stays_within(root, os.path.realpath(d_full)):
                        continue
                    kept_dirs.append(d)
                dirnames[:] = sorted(kept_dirs)
                for name in sorted(filenames):
                    if name in IGNORED_FILES:
                        continue
                    f_full = os.path.join(dirpath, name)
                    rel = os.path.relpath(f_full, root).replace(os.sep, "/")
                    if is_protected_secret_path(rel):
                        continue
                    f_real = os.path.realpath(f_full)
                    if not _stays_within(root, f_real):
                        continue
                    if is_protected_secret_path(os.path.relpath(f_real, root).replace(os.sep, "/")):
                        continue
                    candidate_files.append(f_full)
        except OSError as e:
            return {"ok": False, "error": f"Cannot search {subdir}: {e}"}
    else:
        return {"ok": False, "error": f"Path not found: {subdir}"}

    pattern_obj: Optional[re.Pattern[str]] = None
    needle_lower = str(query).lower()
    if regex:
        try:
            pattern_obj = re.compile(str(query), re.IGNORECASE)
        except re.error as e:
            return {"ok": False, "error": f"Invalid regex {query!r}: {e}"}

    cap = max(1, min(int(max_hits), 200))
    matches: list[str] = []
    total_matches = 0

    for f_full in candidate_files:
        try:
            st = os.stat(f_full)
            if not stat.S_ISREG(st.st_mode) or st.st_size > MAX_FULL_READ_BYTES:
                continue
            with open(f_full, "rb") as bf:
                sample = bf.read(4096)
            if b"\x00" in sample:
                continue
            rel = os.path.relpath(f_full, root).replace(os.sep, "/")
            with open(f_full, "r", encoding="utf-8", errors="replace") as tf:
                for line_no, line in enumerate(tf, start=1):
                    hit = (
                        bool(pattern_obj.search(line))
                        if pattern_obj is not None
                        else (needle_lower in line.lower())
                    )
                    if hit:
                        total_matches += 1
                        if len(matches) < cap:
                            snippet = truncate_middle(line.rstrip("\r\n").strip(), 180)
                            matches.append(f"{rel}:{line_no}: {snippet}")
        except OSError:
            continue

    out_res: dict = {"ok": True, "matches": matches, "total_matches": total_matches}
    if total_matches > cap:
        out_res["truncated"] = True
    return out_res


def list_files(working_dir: str, subdir: str = ".", max_files: int = 500) -> dict:
    try:
        root = normalize_working_dir(working_dir)
        base = resolve_within(root, subdir)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}

    sub_rel = os.path.relpath(base, root).replace(os.sep, "/")
    if is_protected_secret_path(subdir) or is_protected_secret_path(sub_rel):
        return {"ok": False, "error": f"Access to protected secret path is denied: {subdir}"}

    if not os.path.isdir(base):
        return {"ok": False, "error": f"Directory not found: {subdir}"}

    files: list[str] = []
    try:
        for dirpath, dirnames, filenames in os.walk(base):
            kept_dirs: list[str] = []
            for d in dirnames:
                if d in IGNORED_DIRS:
                    continue
                d_full = os.path.join(dirpath, d)
                d_rel = os.path.relpath(d_full, root).replace(os.sep, "/")
                if is_protected_secret_path(d_rel):
                    continue
                d_real = os.path.realpath(d_full)
                if not _stays_within(root, d_real):
                    continue
                kept_dirs.append(d)
            dirnames[:] = sorted(kept_dirs)

            for name in filenames:
                if name in IGNORED_FILES:
                    continue
                entry_full = os.path.join(dirpath, name)
                rel = os.path.relpath(entry_full, root).replace(os.sep, "/")
                if is_protected_secret_path(rel):
                    continue
                entry_real = os.path.realpath(entry_full)
                if not _stays_within(root, entry_real):
                    continue
                real_rel = os.path.relpath(entry_real, root).replace(os.sep, "/")
                if is_protected_secret_path(real_rel):
                    continue
                files.append(rel)
    except OSError as e:
        return {"ok": False, "error": f"Cannot list files in {subdir}: {e}"}

    files.sort()
    total = len(files)
    cap = max(0, int(max_files))
    if total > cap:
        return {
            "ok": True,
            "files": files[:cap],
            "truncated": True,
            "total_files": total,
        }
    return {"ok": True, "files": files}


def write_file(working_dir: str, path: str, content: str) -> dict:
    if not isinstance(content, str):
        return {
            "ok": False,
            "error": f"content must be a string, got {type(content).__name__}",
        }

    try:
        base = normalize_working_dir(working_dir)
        full = resolve_within(base, path)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}

    rel = os.path.relpath(full, base).replace(os.sep, "/")
    if is_protected_secret_path(path) or is_protected_secret_path(rel):
        return {"ok": False, "error": f"Access to protected secret file is denied: {path}"}

    if path.endswith(("/", "\\")):
        return {"ok": False, "error": f"Cannot overwrite directory: {path}"}

    try:
        st = os.stat(full)
    except FileNotFoundError:
        st = None
    except OSError as e:
        return {"ok": False, "error": f"Cannot stat {path}: {e}"}

    if st is not None:
        if stat.S_ISDIR(st.st_mode):
            return {"ok": False, "error": f"Cannot overwrite directory: {path}"}
        if not stat.S_ISREG(st.st_mode):
            return {"ok": False, "error": f"Cannot overwrite non-regular file: {path}"}

    try:
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(content)
    except OSError as e:
        return {"ok": False, "error": f"Cannot write {path}: {e}"}

    return {"ok": True, "path": rel}


def edit_file(
    working_dir: str,
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
) -> dict:
    if not isinstance(old_text, str):
        return {
            "ok": False,
            "error": f"old_text must be a string, got {type(old_text).__name__}",
        }
    if not isinstance(new_text, str):
        return {
            "ok": False,
            "error": f"new_text must be a string, got {type(new_text).__name__}",
        }

    try:
        base = normalize_working_dir(working_dir)
        full = resolve_within(base, path)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}

    rel = os.path.relpath(full, base).replace(os.sep, "/")
    if is_protected_secret_path(path) or is_protected_secret_path(rel):
        return {"ok": False, "error": f"Access to protected secret file is denied: {path}"}

    try:
        st = os.stat(full)
    except FileNotFoundError:
        return {"ok": False, "error": f"File not found: {path}"}
    except OSError as e:
        return {"ok": False, "error": f"Cannot stat {path}: {e}"}

    if not stat.S_ISREG(st.st_mode):
        return {"ok": False, "error": f"Not a regular file: {path}"}

    if st.st_size > MAX_EDIT_BYTES:
        return {
            "ok": False,
            "error": f"File {path} is {st.st_size} bytes (exceeds 16 MiB edit limit)",
        }

    if not old_text:
        return {"ok": False, "error": "old_text must not be empty"}

    try:
        with open(full, "r", encoding="utf-8", newline="") as f:
            current = f.read()
    except UnicodeDecodeError:
        return {"ok": False, "error": f"Cannot edit non-UTF-8 or binary file: {path}"}
    except OSError as e:
        return {"ok": False, "error": f"Cannot read {path}: {e}"}

    effective_old = old_text
    effective_new = new_text
    if "\r\n" in current:
        if effective_old not in current and "\r\n" not in effective_old:
            effective_old = effective_old.replace("\n", "\r\n")
            if "\r\n" not in effective_new:
                effective_new = effective_new.replace("\n", "\r\n")
        elif "\n" not in current.replace("\r\n", "") and "\r\n" not in effective_new:
            effective_new = effective_new.replace("\n", "\r\n")

    count = current.count(effective_old)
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
        current.replace(effective_old, effective_new)
        if replace_all
        else current.replace(effective_old, effective_new, 1)
    )

    try:
        with open(full, "w", encoding="utf-8", newline="") as f:
            f.write(updated)
    except OSError as e:
        return {"ok": False, "error": f"Cannot write {path}: {e}"}

    return {
        "ok": True,
        "path": rel,
        "replacements": count if replace_all else 1,
    }


def _kill_process_group(proc: subprocess.Popen) -> None:
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except OSError:
                pass
    else:  # pragma: no cover - Windows fallback
        try:
            proc.kill()
        except OSError:
            pass


def run_command(
    working_dir: str,
    command: str,
    allowlist: list[str],
    timeout: int,
    max_output_chars: int = 12_000,
    *,
    read_only: bool = False,
) -> dict:
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        return {"ok": False, "error": f"Invalid command timeout: {timeout!r}"}

    try:
        base = normalize_working_dir(working_dir)
    except PathEscapeError as e:
        return {"ok": False, "error": str(e)}

    try:
        argv = parse_and_validate_command(command, allowlist, read_only=read_only)
    except ValueError as e:
        return {"ok": False, "error": f"Command not allowed by allowlist: {e}"}

    env = os.environ.copy()
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    py_bin = os.path.dirname(sys.executable)
    if py_bin:
        raw_path = env.get("PATH", "")
        path_parts = raw_path.split(os.pathsep) if raw_path else []
        if py_bin not in path_parts:
            env["PATH"] = os.pathsep.join([py_bin, *path_parts])

    try:
        proc = subprocess.Popen(
            argv,
            shell=False,
            cwd=base,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
    except OSError as e:
        return {"ok": False, "error": f"Failed to execute command: {e}"}

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_process_group(proc)
        try:
            proc.communicate(timeout=2)
        except Exception:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        return {"ok": False, "error": f"Command timed out after {timeout}s"}
    except OSError as e:
        _kill_process_group(proc)
        proc.wait()
        return {"ok": False, "error": f"Command execution failed: {e}"}

    return {
        "ok": True,
        "exit_code": proc.returncode,
        "stdout": truncate_middle(stdout, max_output_chars),
        "stderr": truncate_middle(stderr, max_output_chars),
    }
