import os
import signal
import sys
import time
from typing import Any

import pytest

from local_agent_mcp.fs_tools import (
    edit_file,
    list_files,
    read_file,
    run_command,
    search_files,
    truncate_middle,
    write_file,
)


def test_truncate_middle_handles_small_and_large_limits():
    assert truncate_middle("hello", 10) == "hello"
    small = truncate_middle("a" * 200, 20)
    assert len(small) <= 20
    large = truncate_middle("x" * 500, 120)
    assert "truncated" in large
    assert len(large) <= 130


def test_write_then_read(tmp_path):
    wd = str(tmp_path)
    res = write_file(wd, "a.txt", "hello")
    assert res["ok"] is True
    assert read_file(wd, "a.txt")["content"] == "hello"


def test_read_line_range(tmp_path):
    wd = str(tmp_path)
    write_file(wd, "lines.txt", "one\ntwo\nthree\nfour\n")
    res = read_file(wd, "lines.txt", start_line=2, end_line=3)
    assert res["ok"] is True
    assert res["content"] == "two\nthree\n"
    assert res["total_lines"] == 4


def test_read_missing_file_returns_error(tmp_path):
    res = read_file(str(tmp_path), "nope.txt")
    assert res["ok"] is False
    assert "not found" in res["error"].lower()


def test_read_file_rejects_directory_fifo_and_invalid_line_numbers(tmp_path):
    wd = str(tmp_path)
    (tmp_path / "a.txt").write_text("line1\nline2\n")
    (tmp_path / "subdir").mkdir()

    dir_res = read_file(wd, "subdir")
    assert dir_res["ok"] is False

    dot_res = read_file(wd, ".")
    assert dot_res["ok"] is False

    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "pipe.fifo"
        os.mkfifo(fifo)
        fifo_res = read_file(wd, "pipe.fifo")
        assert fifo_res["ok"] is False

    bad_lines: tuple[Any, ...] = ("abc", [], True)
    for bad_line in bad_lines:
        bad_start = read_file(wd, "a.txt", start_line=bad_line)
        assert bad_start["ok"] is False
        bad_end = read_file(wd, "a.txt", end_line=bad_line)
        assert bad_end["ok"] is False


def test_read_file_caps_over_2mib_full_read_but_streams_line_range(tmp_path):
    wd = str(tmp_path)
    big_file = tmp_path / "huge.log"
    # Build > 2 MiB file with predictable numbered lines
    line_template = "log-entry-{:06d}-" + ("x" * 90) + "\n"
    with open(big_file, "w", encoding="utf-8") as f:
        for idx in range(1, 22_500):
            f.write(line_template.format(idx))
    assert big_file.stat().st_size > 2 * 1024 * 1024

    full_res = read_file(wd, "huge.log")
    assert full_res["ok"] is False
    assert "start_line" in full_res["error"]

    ranged_res = read_file(wd, "huge.log", start_line=10, end_line=12)
    assert ranged_res["ok"] is True
    assert ranged_res["start_line"] == 10
    assert ranged_res["end_line"] == 12
    assert ranged_res["total_lines"] == 22_499
    assert "log-entry-000010-" in ranged_res["content"]
    assert "log-entry-000012-" in ranged_res["content"]
    assert "log-entry-000013-" not in ranged_res["content"]

    # Unbounded end_line over >2 MiB file streams with bounded middle truncation
    stream_all = read_file(wd, "huge.log", start_line=1, max_chars=500)
    assert stream_all["ok"] is True
    assert stream_all["truncated"] is True
    assert stream_all["total_lines"] == 22_499
    expected = truncate_middle(big_file.read_text(encoding="utf-8"), 500)
    assert stream_all["content"] == expected


def test_write_outside_is_refused(tmp_path):
    res = write_file(str(tmp_path), "../escape.txt", "x")
    assert res["ok"] is False
    assert "outside" in res["error"].lower()


def test_write_file_rejects_directory_target_and_oserror(tmp_path):
    wd = str(tmp_path)
    assert write_file(wd, ".", "x")["ok"] is False
    (tmp_path / "sub").mkdir()
    assert write_file(wd, "sub", "x")["ok"] is False
    (tmp_path / "blocker.txt").write_text("file")
    assert write_file(wd, "blocker.txt/nested.txt", "x")["ok"] is False

    # Non-string content must NOT truncate an existing file to 0 bytes
    existing = tmp_path / "keep.json"
    existing.write_text('{"intact": true}\n', encoding="utf-8")
    bad_type_val: Any = {"not": "a string"}
    bad_write = write_file(wd, "keep.json", bad_type_val)
    assert bad_write["ok"] is False
    assert existing.read_text(encoding="utf-8") == '{"intact": true}\n'

    # Non-string edit_file inputs fail cleanly without corrupting file
    bad_edit = edit_file(wd, "keep.json", bad_type_val, "replacement")
    assert bad_edit["ok"] is False
    bad_edit2 = edit_file(wd, "keep.json", "intact", bad_type_val)
    assert bad_edit2["ok"] is False
    assert existing.read_text(encoding="utf-8") == '{"intact": true}\n'

    # Existing FIFO must be rejected immediately without blocking in open()
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "out.fifo"
        os.mkfifo(fifo)
        fifo_write = write_file(wd, "out.fifo", "hello")
        assert fifo_write["ok"] is False
        assert "non-regular" in fifo_write["error"].lower()


def test_secret_files_blocked_across_all_fs_tools_while_example_allowed(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_DOTENV_ACCESS", raising=False)
    wd = str(tmp_path)

    # Seed secret files directly via pathlib
    (tmp_path / ".env").write_text("API_KEY=secret\n")
    (tmp_path / ".env.local").write_text("TOKEN=secret\n")
    (tmp_path / "cert.pem").write_text("PRIVATE KEY\n")
    (tmp_path / ".env.example").write_text("API_KEY=\n")
    (tmp_path / "normal.txt").write_text("ok\n")
    (tmp_path / "alias_to_env.txt").symlink_to(tmp_path / ".env")

    for secret in (".env", ".env.local", "cert.pem", "alias_to_env.txt"):
        assert read_file(wd, secret)["ok"] is False
        assert write_file(wd, secret, "overwrite")["ok"] is False
        assert edit_file(wd, secret, "secret", "changed")["ok"] is False

    assert write_file(wd, "keys/id_rsa", "private")["ok"] is False

    # .env.example remains accessible across read/write/edit/list
    assert read_file(wd, ".env.example")["ok"] is True
    assert edit_file(wd, ".env.example", "API_KEY=", "API_KEY=placeholder")["ok"] is True
    assert write_file(wd, ".env.sample", "SAMPLE=1\n")["ok"] is True

    listed = set(list_files(wd, ".")["files"])
    assert listed == {".env.example", ".env.sample", "normal.txt"}

    # Explicit opt-in via ALLOW_DOTENV_ACCESS=1 permits access
    monkeypatch.setenv("ALLOW_DOTENV_ACCESS", "1")
    assert read_file(wd, ".env")["ok"] is True
    assert ".env" in set(list_files(wd, ".")["files"])


def test_edit_file_surgical_and_ambiguity_guard(tmp_path):
    wd = str(tmp_path)
    write_file(wd, "app.py", "x = 1\ny = 1\n")

    ambiguous = edit_file(wd, "app.py", "= 1", "= 2")
    assert ambiguous["ok"] is False
    assert "2 times" in ambiguous["error"]

    single = edit_file(wd, "app.py", "x = 1", "x = 42")
    assert single["ok"] is True
    assert single["replacements"] == 1
    assert read_file(wd, "app.py")["content"] == "x = 42\ny = 1\n"

    multi = edit_file(wd, "app.py", " = ", " := ", replace_all=True)
    assert multi["ok"] is True
    assert multi["replacements"] == 2
    assert read_file(wd, "app.py")["content"] == "x := 42\ny := 1\n"


def test_edit_file_preserves_crlf_line_endings(tmp_path):
    wd = str(tmp_path)
    crlf_file = tmp_path / "win.py"
    crlf_file.write_bytes(b"def greet():\r\n    return 'hi'\r\n")

    # Multi-line LF old_text and new_text on a CRLF file
    res = edit_file(
        wd,
        "win.py",
        "def greet():\n    return 'hi'",
        "def greet(name):\n    return f'hi {name}'",
    )
    assert res["ok"] is True
    assert crlf_file.read_bytes() == b"def greet(name):\r\n    return f'hi {name}'\r\n"

    # Single-line old_text replaced by multi-line LF new_text on a CRLF file stays CRLF
    res2 = edit_file(
        wd,
        "win.py",
        "def greet(name):",
        "def greet(name):\n    name = name.strip()",
    )
    assert res2["ok"] is True
    raw = crlf_file.read_bytes()
    assert b"\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")


def test_edit_file_rejects_invalid_utf8_binary_without_corrupting(tmp_path):
    wd = str(tmp_path)
    bin_file = tmp_path / "blob.bin"
    original = b"\x89PNG\r\n\x1a\n\xff\xfe\x00hello"
    bin_file.write_bytes(original)

    res = edit_file(wd, "blob.bin", "hello", "world")
    assert res["ok"] is False
    assert "non-utf-8 or binary" in res["error"].lower()
    assert bin_file.read_bytes() == original


def test_list_files_returns_relative_paths_and_prunes_noise_and_escaping_symlinks(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")

    (root / "x.txt").write_text("1")
    (root / ".DS_Store").write_text("junk")
    (root / "sub").mkdir()
    (root / "sub" / "y.txt").write_text("2")
    (root / "escape.txt").symlink_to(outside)
    (root / "internal_link.txt").symlink_to(root / "x.txt")
    for noisy in (".git", "node_modules", ".venv", "dist"):
        (root / noisy).mkdir()
        (root / noisy / "secret.txt").write_text("ignored")
    names = set(list_files(str(root), ".")["files"])
    assert names == {"x.txt", "sub/y.txt", "internal_link.txt"}

    zero_cap = list_files(str(root), ".", max_files=-1)
    assert zero_cap["ok"] is True
    assert zero_cap["files"] == []
    assert zero_cap["truncated"] is True


def test_run_command_allowed_without_shell_expansion(tmp_path):
    py = sys.executable
    res = run_command(
        str(tmp_path),
        f'"{py}" -c "import sys; print(sys.argv[1])" "$UNEXPANDED_LITERAL"',
        allowlist=[f'"{py}"*', "python*"],
        timeout=30,
    )
    assert res["ok"] is True
    assert res["exit_code"] == 0
    assert "$UNEXPANDED_LITERAL" in res["stdout"]


def test_run_command_denied_and_rejects_chaining_and_read_only_mutations(tmp_path):
    wd = str(tmp_path)
    py = sys.executable

    res = run_command(wd, "rm -rf /", allowlist=["pytest*"], timeout=30)
    assert res["ok"] is False
    assert "not allowed" in res["error"].lower()

    chained = run_command(
        wd,
        f'"{py}" -V && echo pwned',
        allowlist=[f'"{py}"*'],
        timeout=30,
    )
    assert chained["ok"] is False

    ro_py_c = run_command(
        wd,
        f'"{py}" -c "print(1)"',
        allowlist=[f'"{py}"*'],
        timeout=30,
        read_only=True,
    )
    assert ro_py_c["ok"] is False

    ro_git = run_command(
        wd,
        "git reset --hard",
        allowlist=["git*"],
        timeout=30,
        read_only=True,
    )
    assert ro_git["ok"] is False


def test_run_command_handles_missing_working_dir_and_missing_binary(tmp_path):
    missing_wd = run_command(
        str(tmp_path / "does_not_exist"),
        "pytest -q",
        allowlist=["pytest*"],
        timeout=10,
    )
    assert missing_wd["ok"] is False

    missing_bin = run_command(
        str(tmp_path),
        "nonexistent_binary_xyz_987 --version",
        allowlist=["nonexistent_binary_xyz_987*"],
        timeout=10,
    )
    assert missing_bin["ok"] is False


def test_run_command_timeout_kills_entire_process_group(tmp_path):
    py = sys.executable
    pid_file = tmp_path / "child.pid"
    script = tmp_path / "spawner.py"
    script.write_text(
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"pathlib.Path({pid_file.name!r}).write_text(str(child.pid))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    res = run_command(
        str(tmp_path),
        f'"{py}" spawner.py',
        allowlist=[f'"{py}"*'],
        timeout=1,
    )
    assert res["ok"] is False
    assert "timed out" in res["error"].lower()

    assert pid_file.exists()
    child_pid = int(pid_file.read_text().strip())
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)

    # Detached grandchild (start_new_session=True) holding inherited pipe open must not hang timeout cleanup
    detached_pid_file = tmp_path / "detached.pid"
    detach_script = tmp_path / "detacher.py"
    detach_script.write_text(
        "import pathlib, subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'], start_new_session=True)\n"
        f"pathlib.Path({detached_pid_file.name!r}).write_text(str(gc.pid))\n"
        "time.sleep(15)\n",
        encoding="utf-8",
    )
    try:
        t0 = time.monotonic()
        res_detached = run_command(
            str(tmp_path),
            f'"{py}" detacher.py',
            allowlist=[f'"{py}"*'],
            timeout=1,
        )
        elapsed = time.monotonic() - t0
        assert res_detached["ok"] is False
        assert "timed out" in res_detached["error"].lower()
        assert detached_pid_file.exists()
        assert elapsed < 8.0
    finally:
        if detached_pid_file.exists():
            try:
                os.kill(int(detached_pid_file.read_text().strip()), signal.SIGKILL)
            except (ProcessLookupError, ValueError):
                pass

    bad_timeouts: tuple[Any, ...] = (0, float("nan"), float("inf"))
    for bad_timeout in bad_timeouts:
        assert (
            run_command(
                str(tmp_path),
                f'"{py}" --version',
                allowlist=[f'"{py}"*'],
                timeout=bad_timeout,
            )["ok"]
            is False
        )


def test_search_files_finds_lines_skips_secrets_and_binaries(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_DOTENV_ACCESS", raising=False)
    wd = str(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "services.yaml").write_text(
        "tiers:\n  - id: tier-compact\n    title: Compacte website van 1–3 pagina’s\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("SECRET=Compacte website\n", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\x00\x00Compacte website")

    res = search_files(wd, "Compacte website")
    assert res["ok"] is True
    assert res["total_matches"] == 1
    assert res["matches"][0].startswith("src/services.yaml:3:")

    rx = search_files(wd, r"tier-(compact|complete)", regex=True)
    assert rx["ok"] is True
    assert rx["total_matches"] == 1

    bad_rx = search_files(wd, "[unclosed", regex=True)
    assert bad_rx["ok"] is False
