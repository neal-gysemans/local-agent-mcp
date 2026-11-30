from local_agent_mcp.executor import run_execution


class FakeClient:
    """Returns a scripted sequence of assistant messages, one per chat() call."""

    def __init__(self, scripted):
        self._scripted = list(scripted)
        self.calls = 0
        self.last_tools = None
        self.first_messages = None

    def chat(self, model, messages, tools=None):
        if self.calls == 0:
            self.first_messages = list(messages)
        self.calls += 1
        self.last_tools = tools
        return self._scripted.pop(0)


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
    assert [m["role"] for m in client.first_messages] == ["system", "user"]
    assert client.first_messages[1]["content"] == "write and edit a.txt"
    assert report["files_changed"] == ["a.txt"]
    assert "transcript" not in report  # compact by default (no frontier token bloat)
    assert len(report["steps"]) == 2
    assert (tmp_path / "a.txt").read_text() == "hello local"


def test_read_only_scout_blocks_mutations_and_allows_four_turns(tmp_path):
    (tmp_path / "notes.txt").write_text("line 1\n")
    client = FakeClient([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tool_call("write_file", {"path": "notes.txt", "content": "hacked"})],
        },
        {"role": "assistant", "content": "Scout report.", "tool_calls": []},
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
    assert (tmp_path / "notes.txt").read_text() == "line 1\n"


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
    assert client.calls == 3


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
    assert client.calls == 6
    assert report["status"] == "turn_limit_reached"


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
