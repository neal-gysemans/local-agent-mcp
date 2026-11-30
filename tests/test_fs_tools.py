import sys

from local_agent_mcp.fs_tools import (
    edit_file,
    list_files,
    read_file,
    run_command,
    write_file,
)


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


def test_write_outside_is_refused(tmp_path):
    res = write_file(str(tmp_path), "../escape.txt", "x")
    assert res["ok"] is False
    assert "outside" in res["error"].lower()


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


def test_list_files_returns_relative_paths_and_prunes_noise(tmp_path):
    (tmp_path / "x.txt").write_text("1")
    (tmp_path / ".DS_Store").write_text("junk")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "y.txt").write_text("2")
    for noisy in (".git", "node_modules", ".venv", "dist"):
        (tmp_path / noisy).mkdir()
        (tmp_path / noisy / "secret.txt").write_text("ignored")
    names = set(list_files(str(tmp_path), ".")["files"])
    assert names == {"x.txt", "sub/y.txt"}


def test_run_command_allowed(tmp_path):
    py = sys.executable
    res = run_command(
        str(tmp_path),
        f'"{py}" -c "print(\'hi\')"',
        allowlist=[f'"{py}"*', "python*"],
        timeout=30,
    )
    assert res["ok"] is True
    assert res["exit_code"] == 0
    assert "hi" in res["stdout"]


def test_run_command_denied(tmp_path):
    res = run_command(str(tmp_path), "rm -rf /", allowlist=["pytest*"], timeout=30)
    assert res["ok"] is False
    assert "not allowed" in res["error"].lower()


def test_run_command_timeout(tmp_path):
    py = sys.executable
    res = run_command(
        str(tmp_path),
        f'"{py}" -c "import time; time.sleep(5)"',
        allowlist=[f'"{py}"*', "python*"],
        timeout=1,
    )
    assert res["ok"] is False
    assert "timed out" in res["error"].lower()
