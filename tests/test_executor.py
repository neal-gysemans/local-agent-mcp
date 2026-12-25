import sys
from typing import Any

from local_agent_mcp import fs_tools
from local_agent_mcp.executor import run_execution


class FakeClient:
    """Returns a scripted sequence of assistant messages, one per chat() call."""

    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.calls = 0
        self.tool_turns = 0
        self.last_tools = None
        self.first_messages = None
        self.all_messages = []

    def chat(self, model, messages, tools=None):
        if self.calls == 0:
            self.first_messages = list(messages)
        self.calls += 1
        if tools is not None:
            self.tool_turns += 1
        self.last_tools = tools
        self.all_messages.append(list(messages))
        if not self._scripted:
            return {"role": "assistant", "content": "", "tool_calls": []}
        nxt = self._scripted.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _tool_call(name, args):
    return {"function": {"name": name, "arguments": args}}


def test_writes_and_edits_file_with_compact_report(tmp_path):
    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tool_call("write_file", {"path": "a.txt", "content": "hello world"}),
                _tool_call("edit_file", {"path": "a.txt", "old_text": "world", "new_text": "local"}),
            ],
        },
        {"role": "assistant", "content": "Done. Updated a.txt.", "tool_calls": []},
    ])
    report = run_execution(
        client=client,
        model="qwen3-coder:30b",
        task="write and edit a.txt",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=3,
        command_timeout=30,
    )
    assert report["status"] == "completed"
    assert report["model"] == "qwen3-coder:30b"
    assert client.first_messages is not None
    assert [m["role"] for m in client.first_messages] == ["system", "user"]
    assert client.first_messages[1]["content"] == "write and edit a.txt"
    assert report["files_changed"] == ["a.txt"]
    assert "transcript" not in report  # compact by default (no frontier token bloat)
    assert len(report["steps"]) == 2
    assert (tmp_path / "a.txt").read_text() == "hello local"


def test_read_only_scout_blocks_mutations_and_allows_six_turns(tmp_path):
    (tmp_path / "notes.txt").write_text("line 1\n")
    read_turn = {
        "role": "assistant",
        "content": "",
        "tool_calls": [_tool_call("read_file", {"path": "notes.txt"})],
    }
    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("write_file", {"path": "notes.txt", "content": "hacked"})],
        },
        read_turn,
        read_turn,
        read_turn,
        read_turn,
        {"role": "assistant", "content": "Scout report across 6 turns.", "tool_calls": []},
    ])
    report = run_execution(
        client=client,
        model="m",
        task="inspect notes.txt",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=99,
        command_timeout=30,
        read_only=True,
    )
    tool_names = {t["function"]["name"] for t in (client.last_tools or [])}
    assert "write_file" not in tool_names
    assert "edit_file" not in tool_names
    assert report["steps"][0]["ok"] is False
    assert report["turns_used"] == 6
    assert report["status"] == "completed"
    assert (tmp_path / "notes.txt").read_text() == "line 1\n"


def test_invalid_working_dir_returns_error_immediately(tmp_path):
    missing = tmp_path / "does_not_exist"
    client = FakeClient([{"role": "assistant", "content": "hi", "tool_calls": []}])
    report = run_execution(
        client=client,
        model="m",
        task="write file",
        working_dir=str(missing),
        command_allowlist=[],
        max_turns=3,
        command_timeout=30,
    )
    assert report["status"] == "error"
    assert report["turns_used"] == 0
    assert "Invalid working_dir" in report["summary"]
    assert client.calls == 0
    assert not missing.exists()


def test_failed_tool_call_does_not_count_as_completed_work(tmp_path):
    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("read_file", {"path": "missing.txt"})],
        },
        {"role": "assistant", "content": "Everything succeeded!", "tool_calls": []},
        {"role": "assistant", "content": "Still claiming success without ok tools.", "tool_calls": []},
    ])
    report = run_execution(
        client=client,
        model="m",
        task="read missing",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=3,
        command_timeout=30,
    )
    assert client.calls == 3  # Turn 2 was nudged instead of accepted as completed
    assert report["status"] == "unverified"
    assert "[WARNING:" in report["summary"]


def test_dispatch_catches_unexpected_exceptions_and_caps_step_target(monkeypatch, tmp_path):
    def _boom(*args, **kwargs):
        raise IsADirectoryError("cannot write directory")

    monkeypatch.setattr(fs_tools, "write_file", _boom)
    long_path = "sub/" + ("a" * 300) + ".txt"
    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tool_call("write_file", {"path": long_path, "content": "x"}),
                _tool_call("list_files", {"subdir": "."}),
            ],
        },
        {"role": "assistant", "content": "Recovered cleanly.", "tool_calls": []},
    ])
    report = run_execution(
        client=client,
        model="m",
        task="test dispatch safety",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=3,
        command_timeout=30,
    )
    assert report["status"] == "completed"
    assert report["steps"][0]["ok"] is False
    assert "IsADirectoryError" in report["steps"][0]["error"]
    assert len(report["steps"][0]["target"]) <= 200


def test_stops_at_turn_cap(tmp_path):
    looping = {
        "role": "assistant",
        "content": "",
        "tool_calls": [_tool_call("write_file", {"path": "a.txt", "content": "x"})],
    }
    client = FakeClient([looping] * 5)
    report = run_execution(
        client=client,
        model="m",
        task="loop forever",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=3,
        command_timeout=30,
    )
    assert report["status"] == "turn_limit_reached"
    assert report["turns_used"] == 3
    assert client.tool_turns == 3
    assert client.calls == 4  # 3 tool turns + 1 tool-less synthesis call
    assert client.last_tools is None


def test_max_turns_clamped_to_hard_cap(tmp_path):
    looping = {
        "role": "assistant",
        "content": "",
        "tool_calls": [_tool_call("list_files", {"subdir": "."})],
    }
    client = FakeClient([looping] * 10)
    report = run_execution(
        client=client,
        model="m",
        task="loop",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=99,
        command_timeout=30,
    )
    assert client.tool_turns == 6
    assert client.calls == 7  # 6 tool turns + 1 synthesis call
    assert report["status"] == "turn_limit_reached"


def test_final_turn_synthesis_for_scout_and_execute_and_drop_fallback(tmp_path):
    (tmp_path / "app.py").write_text("def main():\n    return 42\n")

    # 1. Read-only scout using its final turn for read_file still synthesizes & completes
    scout_client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("list_files", {"subdir": "."})],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("read_file", {"path": "app.py"})],
        },
        {
            "role": "assistant",
            "content": "main() is defined at app.py:1 returning 42.",
            "tool_calls": [],
        },
    ])
    scout_report = run_execution(
        client=scout_client,
        model="m",
        task="where is main?",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=2,
        command_timeout=30,
        read_only=True,
    )
    assert scout_report["status"] == "completed"
    assert scout_report["turns_used"] == 2
    assert "app.py:1" in scout_report["summary"]
    assert scout_client.last_tools is None

    # 2. Execute hitting turn limit synthesizes summary but keeps turn_limit_reached
    exec_client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("write_file", {"path": "b.txt", "content": "1"})],
        },
        {
            "role": "assistant",
            "content": "Created b.txt; did not run verification yet.",
            "tool_calls": [],
        },
    ])
    exec_report = run_execution(
        client=exec_client,
        model="m",
        task="write b.txt and verify",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=1,
        command_timeout=30,
        read_only=False,
    )
    assert exec_report["status"] == "turn_limit_reached"
    assert "Created b.txt" in exec_report["summary"]

    # 3. Synthesis connection error falls back gracefully
    drop_client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("read_file", {"path": "app.py"})],
        },
        ConnectionError("ollama dropped during synthesis"),
    ])
    drop_report = run_execution(
        client=drop_client,
        model="m",
        task="read app.py",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=1,
        command_timeout=30,
        read_only=True,
    )
    assert drop_report["status"] == "turn_limit_reached"


def test_token_economics_caps_summary_and_scout_command_previews(monkeypatch, tmp_path):
    call_idx = 0

    def _fake_run_command(wd, command, allowlist, timeout, *args, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return {"ok": True, "exit_code": 0, "stdout": "PASS " * 500, "stderr": ""}
        return {
            "ok": True,
            "exit_code": 1,
            "stdout": "OUT-" + ("x" * 1000),
            "stderr": "ERR-" + ("y" * 1000),
        }

    monkeypatch.setattr(fs_tools, "run_command", _fake_run_command)
    long_cmd = f'"{sys.executable}" -m pytest ' + ("tests/test_very_long_name.py " * 10)
    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("run_command", {"command": long_cmd}) for _ in range(7)],
        },
        {"role": "assistant", "content": "S" * 6_000, "tool_calls": []},
    ])
    report = run_execution(
        client=client,
        model="m",
        task="run suite",
        working_dir=str(tmp_path),
        command_allowlist=[f'"{sys.executable}" -m pytest*'],
        max_turns=3,
        command_timeout=30,
        read_only=True,
    )
    assert len(report["summary"]) <= 4_000
    cmds = report["commands_run"]
    assert len(cmds) == 7
    # Command #1 had exit_code == 0 -> stdout/stderr omitted in read_only scout
    assert cmds[0]["exit_code"] == 0
    assert "stdout" not in cmds[0]
    assert "stderr" not in cmds[0]
    assert len(cmds[0]["command"]) <= 200
    assert report["steps"][0]["exit_code"] == 0

    # Failing commands cap stdout/stderr at <= 400 chars each and total preview budget <= 3200
    assert cmds[1]["exit_code"] == 1
    assert len(cmds[1]["stdout"]) <= 400
    assert len(cmds[1]["stderr"]) <= 400
    total_preview = sum(len(c.get("stdout", "")) + len(c.get("stderr", "")) for c in cmds)
    assert total_preview <= 3_200
    # Later command once 3200 budget is exhausted omits stdout/stderr previews
    assert "stdout" not in cmds[-1]
    assert "stderr" not in cmds[-1]


def test_executor_passes_read_only_to_real_run_command(tmp_path):
    (tmp_path / "sample.py").write_text("x = 1\n")
    py_exe = f'"{sys.executable}"'
    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                _tool_call("run_command", {"command": f"{py_exe} -c \"print(1)\""}),
                _tool_call("run_command", {"command": f"{py_exe} --version"}),
            ],
        },
        {"role": "assistant", "content": "Checked python version.", "tool_calls": []},
    ])
    report = run_execution(
        client=client,
        model="m",
        task="check python",
        working_dir=str(tmp_path),
        command_allowlist=[f"{py_exe}*"],
        max_turns=3,
        command_timeout=30,
        read_only=True,
    )
    assert report["status"] == "completed"
    # `-c` inline execution was blocked by read_only=True in run_command
    assert report["steps"][0]["ok"] is False
    # `--version` succeeded with exit_code == 0 and omitted stdout/stderr in scout report
    assert report["steps"][1]["ok"] is True
    assert report["steps"][1]["exit_code"] == 0
    assert report["commands_run"] == [{"command": f"{py_exe} --version", "exit_code": 0}]


def test_nudges_tool_skipping_model_and_marks_unverified_if_never_called(tmp_path):
    no_tools = {"role": "assistant", "content": "All done!", "tool_calls": []}
    client = FakeClient([no_tools, no_tools, no_tools])
    report = run_execution(
        client=client,
        model="m",
        task="do work",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=3,
        command_timeout=30,
    )
    assert client.calls == 3
    assert report["status"] == "unverified"
    assert "[WARNING: no tools were used" in report["summary"]


def test_connection_error_returns_structured_error(tmp_path):
    class DroppingClient:
        def chat(self, model, messages, tools=None):
            raise ConnectionError("connection reset")

    report = run_execution(
        client=DroppingClient(),
        model="m",
        task="do work",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=3,
        command_timeout=30,
    )
    assert report["status"] == "error"
    assert "connection reset" in report["summary"]


def test_progress_events_emitted(tmp_path):
    events = []
    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("write_file", {"path": "a.txt", "content": "y"})],
        },
        {"role": "assistant", "content": "done", "tool_calls": []},
    ])
    run_execution(
        client=client,
        model="m",
        task="t",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=3,
        command_timeout=30,
        on_progress=lambda msg: events.append(msg),
    )
    assert any("write_file" in e for e in events)


def test_string_booleans_null_args_and_missing_required_write_fields(tmp_path):
    target = tmp_path / "code.py"
    target.write_text("val = call(a[0])\nval = call(a[0])\n", encoding="utf-8")

    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                # Hallucinated arg names ('text' / 'replacement') must NOT wipe or delete file content
                _tool_call("write_file", {"path": "code.py", "text": "wrong key"}),
                _tool_call("edit_file", {"path": "code.py", "old_text": "val = call(a[0])", "replacement": "wrong key"}),
                # String "false" for replace_all must NOT coerce to True (so duplicate match errors)
                _tool_call("edit_file", {
                    "path": "code.py",
                    "old_text": "val = call(a[0])",
                    "new_text": "val = call(a[1])",
                    "replace_all": "false",
                }),
                # String "false" for regex + subdir=None must search literally (unbalanced '[' in regex)
                _tool_call("search_files", {"query": "call(a[0", "subdir": None, "regex": "false"}),
                # String "true" for replace_all replaces both occurrences cleanly
                _tool_call("edit_file", {
                    "path": "code.py",
                    "old_text": "val = call(a[0])",
                    "new_text": "val = call(a[1])",
                    "replace_all": "true",
                }),
            ],
        },
        {"role": "assistant", "content": "Updated both lines.", "tool_calls": []},
    ])
    none_turns: Any = None
    report = run_execution(
        client=client,
        model="m",
        task="update code.py",
        working_dir=str(tmp_path),
        command_allowlist=[],
        max_turns=none_turns,
        command_timeout=30,
    )
    assert report["status"] == "completed"
    assert [s["ok"] for s in report["steps"]] == [False, False, False, True, True]
    assert target.read_text(encoding="utf-8") == "val = call(a[1])\nval = call(a[1])\n"
