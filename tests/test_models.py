import asyncio
import subprocess
import sys
from typing import Any

import ollama
import pytest

from local_agent_mcp import server
from local_agent_mcp.config import (
    Config,
    _match_tag,
    estimate_reclaimable_ram_gib,
    resolve_model,
)
from local_agent_mcp.ollama_client import OllamaClient, parse_inline_tool_calls
from local_agent_mcp.server import (
    _client,
    _make_progress_hook,
    build_mcp_server,
    mcp,
    select_model,
    shape_models_list,
)


def _cfg(**overrides: Any) -> Config:
    base: dict[str, Any] = {
        "ollama_host": "http://localhost:11434",
        "default_model": "auto",
        "primary_model": "qwen3-coder:30b",
        "fallback_model": "qwen3.8:27b-mlx",
        "light_model": "gemma4:12b-mlx",
        "num_ctx": 32768,
        "command_timeout": 120,
        "min_heavy_ram_gib": 21.0,
        "read_only": False,
        "ollama_timeout": 180.0,
    }
    base.update(overrides)
    return Config(**base)


class FakeClient:
    def list_models(self):
        return [
            {"name": "qwen3-coder:30b", "size": 19_000_000_000, "modified_at": "2026-11-30"},
            {"name": "qwen3.8:27b-mlx", "size": 18_000_000_000, "modified_at": "2026-08-16"},
            {"name": "gemma4:12b-mlx", "size": 8_000_000_000, "modified_at": "2026-08-16"},
        ]

    def list_running(self):
        return []


def test_config_defaults_and_env_overrides(monkeypatch):
    monkeypatch.delenv("MIN_HEAVY_RAM_GIB", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT", raising=False)
    cfg = Config.from_env()
    assert cfg.min_heavy_ram_gib == 14.5
    assert cfg.ollama_timeout == 180.0

    monkeypatch.setenv("MIN_HEAVY_RAM_GIB", "24.5")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "90")
    cfg2 = Config.from_env()
    assert cfg2.min_heavy_ram_gib == 24.5
    assert cfg2.ollama_timeout == 90.0

    # Empty, whitespace, invalid, non-positive, or non-finite env overrides fall back safely
    monkeypatch.setenv("OLLAMA_HOST", "   ")
    monkeypatch.setenv("DEFAULT_MODEL", "")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "")
    monkeypatch.setenv("COMMAND_TIMEOUT", "-10")
    monkeypatch.setenv("MIN_HEAVY_RAM_GIB", "nan")
    monkeypatch.setenv("OLLAMA_TIMEOUT", "inf")
    cfg3 = Config.from_env()
    assert cfg3.ollama_host == "http://localhost:11434"
    assert cfg3.default_model == "auto"
    assert cfg3.num_ctx == 32768
    assert cfg3.command_timeout == 120
    assert cfg3.min_heavy_ram_gib == 14.5
    assert cfg3.ollama_timeout == 180.0


def test_estimate_reclaimable_ram_gib_uses_file_backed_without_purgeable_double_count(monkeypatch):
    synthetic_xnu = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                    65536.\n"
        "Pages active:                                 500000.\n"
        "Pages inactive:                               655360.\n"
        "Pages speculative:                             65536.\n"
        "Pages wired down:                             300000.\n"
        "Pages purgeable:                              131072.\n"
        "File-backed pages:                            524288.\n"
        "Anonymous pages:                              800000.\n"
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: synthetic_xnu)
    # (65536 + 524288) * 16384 / 1024**3 == 1.0 + 8.0 == 9.0 GiB
    assert estimate_reclaimable_ram_gib() == 9.0


def test_estimate_reclaimable_ram_gib_fallback_without_file_backed_excludes_purgeable(monkeypatch):
    synthetic_legacy = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                                    65536.\n"
        "Pages inactive:                               196608.\n"
        "Pages speculative:                             65536.\n"
        "Pages purgeable:                              131072.\n"
    )
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: synthetic_legacy)
    # (65536 + 196608 + 65536) * 16384 / 1024**3 == 5.0 GiB (purgeable NOT added)
    assert estimate_reclaimable_ram_gib() == 5.0


def test_match_tag_strict_boundaries():
    assert _match_tag("qwen3-coder:30b", ["qwen3-coder:30b-q8_0"]) is None
    assert _match_tag("qwen3", ["qwen3-coder:30b"]) is None
    assert _match_tag("qwen3-coder:30b", ["qwen3-coder:30b"]) == "qwen3-coder:30b"
    assert _match_tag("llama3.1", ["llama3.1:8b", "llama3.1:latest"]) == "llama3.1:latest"
    assert _match_tag("llama3.1", ["llama3.1:8b"]) == "llama3.1:8b"


def test_shape_models_list():
    out = shape_models_list(FakeClient(), _cfg())
    assert out["models"][0]["name"] == "qwen3-coder:30b"
    assert out["models"][0]["size"] == 19_000_000_000
    assert "auto_selected_model" in out


def test_resolve_model_prefers_primary_when_ram_healthy():
    installed = ["qwen3.8:27b-mlx", "qwen3-coder:30b", "gemma4:12b-mlx"]
    chosen = resolve_model("auto", _cfg(), installed=installed, reclaimable_gib=22.0)
    assert chosen == "qwen3-coder:30b"


def test_resolve_model_falls_back_to_qwen38_before_coder_pulled():
    installed = ["qwen3.8:27b-mlx", "gemma4:12b-mlx"]
    chosen = resolve_model("auto", _cfg(), installed=installed, reclaimable_gib=22.0)
    assert chosen == "qwen3.8:27b-mlx"


def test_resolve_model_shifts_to_light_model_under_memory_pressure():
    installed = ["qwen3-coder:30b", "qwen3.8:27b-mlx", "gemma4:12b-mlx"]
    chosen = resolve_model("auto", _cfg(), installed=installed, running=[], reclaimable_gib=10.5)
    assert chosen == "gemma4:12b-mlx"


def test_resolve_model_keeps_already_warm_heavy_model_even_when_free_ram_looks_low():
    installed = ["qwen3-coder:30b", "gemma4:12b-mlx"]
    running = [{"name": "qwen3-coder:30b", "size": 19 * 1024 ** 3, "size_vram": 19 * 1024 ** 3}]
    chosen = resolve_model("auto", _cfg(), installed=installed, running=running, reclaimable_gib=6.0)
    assert chosen == "qwen3-coder:30b"


def test_resolve_model_uses_max_running_slot_not_sum_and_checks_footprint():
    installed = ["qwen3-coder:30b", "gemma4:12b-mlx"]
    running = [
        {"name": "embed-a:latest", "size_vram": 8 * 1024 ** 3},
        {"name": "embed-b:latest", "size_vram": 8 * 1024 ** 3},
    ]
    # max slot is 8 GiB + 8 GiB reclaimable == 16 GiB < 21.0 GiB (sum would have been 24 GiB)
    chosen = resolve_model("auto", _cfg(), installed=installed, running=running, reclaimable_gib=8.0)
    assert chosen == "gemma4:12b-mlx"

    # Footprint check: 25 GiB model requires 25 + 3.5 = 28.5 GiB > 21.5 GiB effective RAM
    installed2 = ["qwen3.8:27b-mlx", "gemma4:12b-mlx"]
    sizes2 = {"qwen3.8:27b-mlx": 25 * 1024 ** 3, "gemma4:12b-mlx": 8 * 1024 ** 3}
    chosen2 = resolve_model(
        "auto",
        _cfg(),
        installed=installed2,
        reclaimable_gib=21.5,
        installed_sizes=sizes2,
    )
    assert chosen2 == "gemma4:12b-mlx"


def test_resolve_model_tight_ram_fallback_picks_smallest_installed_not_heavy():
    installed = ["qwen3-coder:30b", "llama3.1:latest"]
    chosen_no_sizes = resolve_model("auto", _cfg(), installed=installed, reclaimable_gib=12.0)
    assert chosen_no_sizes == "llama3.1:latest"

    installed_multi = ["qwen3-coder:30b", "llama3.1:latest", "phi4-mini:latest"]
    sizes = {
        "qwen3-coder:30b": 19_000_000_000,
        "llama3.1:latest": 4_700_000_000,
        "phi4-mini:latest": 2_500_000_000,
    }
    chosen_with_sizes = resolve_model(
        "auto",
        _cfg(),
        installed=installed_multi,
        reclaimable_gib=12.0,
        installed_sizes=sizes,
    )
    assert chosen_with_sizes == "phi4-mini:latest"


def test_ollama_client_timeout_and_think_false_retry(monkeypatch):
    captured_init = {}
    chat_calls = []

    class DummyRawClient:
        def __init__(self, host=None, **kwargs):
            captured_init["host"] = host
            captured_init["kwargs"] = kwargs

        def chat(self, **kwargs):
            chat_calls.append(kwargs)
            if len(chat_calls) == 1 and "think" in kwargs and kwargs["model"] == "legacy-model":
                raise ollama.ResponseError("model 'legacy-model' does not support thinking", 400)
            if kwargs["model"] == "missing-model":
                raise ollama.ResponseError("model 'missing-model' not found", 404)
            return {"message": {"role": "assistant", "content": "ok", "tool_calls": []}}

    monkeypatch.setattr(ollama, "Client", DummyRawClient)
    client = OllamaClient("http://127.0.0.1:11434", num_ctx=16384, timeout=75.0)
    assert captured_init["kwargs"].get("timeout") == 75.0

    # Normal call passes think=False by default
    res = client.chat("qwen3.8:27b-mlx", [{"role": "user", "content": "hi"}])
    assert res["content"] == "ok"
    assert chat_calls[-1]["think"] is False

    # Model rejecting `think` falls back cleanly without `think`
    chat_calls.clear()
    res2 = client.chat("legacy-model", [{"role": "user", "content": "hi"}])
    assert res2["content"] == "ok"
    assert len(chat_calls) == 2
    assert chat_calls[0]["think"] is False
    assert "think" not in chat_calls[1]

    # Unrelated ResponseError is NOT retried
    chat_calls.clear()
    with pytest.raises(ollama.ResponseError):
        client.chat("missing-model", [{"role": "user", "content": "hi"}])
    assert len(chat_calls) == 1


def test_mcp_exposes_expected_tools_and_readonly_omits_execute():
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert {"local_execute", "local_scout", "local_consult", "local_models"} <= set(tools)
    for tool in tools.values():
        schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", {})
        assert "ctx" not in schema.get("properties", {})

    ro_srv = build_mcp_server(_cfg(read_only=True))
    ro_tools = {t.name: t for t in asyncio.run(ro_srv.list_tools())}
    assert "local_execute" not in ro_tools
    assert set(ro_tools) == {"local_scout", "local_consult", "local_models"}
    ann = getattr(ro_tools["local_models"], "annotations", None)
    if server.ToolAnnotations is not None:
        assert ann is not None
        assert ann.read_only_hint is True


def test_readonly_scout_refuses_non_empty_command_allowlist(monkeypatch, tmp_path):
    ro_srv = build_mcp_server(_cfg(read_only=True))
    mcp_res = asyncio.run(
        ro_srv.call_tool(
            "local_scout",
            {
                "question": "run tests",
                "working_dir": str(tmp_path),
                "command_allowlist": ["pytest*"],
            },
        )
    )
    assert "LOCAL_AGENT_READONLY=1" in str(mcp_res)

    monkeypatch.setattr(server, "CONFIG", _cfg(read_only=True))
    res = asyncio.run(
        server.local_scout(
            question="run tests",
            working_dir=str(tmp_path),
            command_allowlist=["pytest*"],
        )
    )
    assert res["status"] == "refused"
    assert "LOCAL_AGENT_READONLY=1" in res["error"]


def test_unreachable_ollama_returns_structured_error_and_reuses_client(monkeypatch, tmp_path):
    unreachable_cfg = _cfg(ollama_host="http://127.0.0.1:1", ollama_timeout=0.5)
    c1 = _client(unreachable_cfg)
    c2 = _client(unreachable_cfg)
    assert c1 is c2

    monkeypatch.setattr(server, "CONFIG", unreachable_cfg)
    exec_res = asyncio.run(
        server.local_execute(
            task="test",
            working_dir=str(tmp_path),
            command_allowlist=[],
        )
    )
    assert exec_res["status"] == "error"
    assert exec_res["turns_used"] == 0
    assert exec_res["model"] == "auto"
    assert "Ollama connection error" in exec_res["summary"]

    scout_res = asyncio.run(
        server.local_scout(
            question="test",
            working_dir=str(tmp_path),
            command_allowlist=[],
        )
    )
    assert scout_res["status"] == "error"
    assert scout_res["turns_used"] == 0

    consult_res = asyncio.run(server.local_consult(prompt="hi"))
    assert consult_res["status"] == "error"

    models_res = asyncio.run(server.local_models(action="list"))
    assert models_res["status"] == "error"


def test_consult_caps_response_and_progress_hook_flushes(monkeypatch):
    class HugeConsultClient:
        def list_models(self):
            return [{"name": "qwen3-coder:30b", "size": 19_000_000_000}]

        def list_running(self):
            return [{"name": "qwen3-coder:30b", "size_vram": 19_000_000_000}]

        def chat(self, model, messages, tools=None):
            return {"role": "assistant", "content": "x" * 15_000, "tool_calls": []}

    monkeypatch.setattr(server, "_client", lambda cfg=None: HugeConsultClient())
    out = asyncio.run(server.local_consult(prompt="summarize"))
    assert len(out["response"]) <= 8_000

    seen = []

    class DummyCtx:
        async def report_progress(self, progress: float, message: str):
            await asyncio.sleep(0.01)
            seen.append((progress, message))

    async def _exercise_hook():
        emit, flush = _make_progress_hook(DummyCtx())
        assert emit is not None
        emit("step 1")
        emit("step 2")
        await flush()

    asyncio.run(_exercise_hook())
    assert seen == [(1.0, "step 1"), (2.0, "step 2")]

    # Regression: instant report_progress completing before flush() must never busy-spin
    class InstantCtx:
        async def report_progress(self, progress: float, message: str):
            seen.append((progress, message))

    async def _exercise_instant_hook():
        emit, flush = _make_progress_hook(InstantCtx())
        assert emit is not None
        emit("fast 1")
        await asyncio.sleep(0.02)
        await asyncio.wait_for(flush(), timeout=0.5)

    seen.clear()
    asyncio.run(_exercise_instant_hook())
    assert seen == [(1.0, "fast 1")]


def test_parse_inline_qwen_xml_tool_calls_preserves_indentation():
    raw = (
        "Let me edit the file.\n\n"
        "<function=edit_file>\n"
        "<parameter=path>\nmath_utils.py\n</parameter>\n"
        "<parameter=old_text>\n    return a - b\n</parameter>\n"
        "<parameter=new_text>\n    return a + b\n</parameter>\n"
        "<parameter=replace_all>\nfalse\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    cleaned, calls = parse_inline_tool_calls(raw)
    assert cleaned == "Let me edit the file."
    assert len(calls) == 1
    fn = calls[0]["function"]
    assert fn["name"] == "edit_file"
    assert fn["arguments"] == {
        "path": "math_utils.py",
        "old_text": "    return a - b",
        "new_text": "    return a + b",
        "replace_all": False,
    }


def test_parse_inline_tool_calls_masks_code_respects_allowlist_and_nested_param():
    # 1. Backticked inline and fenced code blocks in prose must NEVER execute
    prose = (
        "I avoided calling `<function=edit_file><parameter=path>a.py</parameter></function>` "
        "and instead documented:\n"
        "```xml\n"
        "<function=write_file>\n<parameter=path>b.py</parameter>\n<parameter=content>x</parameter>\n</function>\n"
        "```"
    )
    cleaned_prose, no_calls = parse_inline_tool_calls(prose)
    assert no_calls == []
    assert cleaned_prose == prose

    # 2. Disallowed tool names ignored when allowed_tools is provided
    _, filtered = parse_inline_tool_calls(
        "<function=edit_file><parameter=path>a.py</parameter></function>",
        allowed_tools={"read_file", "list_files"},
    )
    assert filtered == []

    # 3. Literal </parameter> inside code snippet & inline vs multiline newline handling
    nested = (
        "<function=edit_file>\n"
        "<parameter=path>parser.py</parameter>\n"
        "<parameter=old_text>tag = \"old\"\n</parameter>\n"
        "<parameter=new_text>\n"
        "if ch == '`':\n"
        "    closing = \"</parameter>\"\n"
        "\n"
        "</parameter>\n"
        "</function>"
    )
    _, nested_calls = parse_inline_tool_calls(nested, allowed_tools={"edit_file"})
    assert len(nested_calls) == 1
    args = nested_calls[0]["function"]["arguments"]
    assert args["path"] == "parser.py"
    # Inline param (no leading newline) keeps trailing newline
    assert args["old_text"] == 'tag = "old"\n'
    # Multiline param strips exactly one leading & one trailing newline, preserving nested </parameter> and trailing \n
    assert args["new_text"] == "if ch == '`':\n    closing = \"</parameter>\"\n"

    # 4. XML search_files coerces `<parameter=regex>false</parameter>` to boolean False
    _, search_calls = parse_inline_tool_calls(
        "<function=search_files>\n"
        "<parameter=query>foo(bar)</parameter>\n"
        "<parameter=regex>false</parameter>\n"
        "</function>",
        allowed_tools={"search_files"},
    )
    assert len(search_calls) == 1
    assert search_calls[0]["function"]["arguments"]["regex"] is False


def test_blank_model_fallbacks_and_local_models_validation(monkeypatch):
    installed = ["qwen3-coder:30b", "gemma4:12b-mlx"]
    assert resolve_model("   ", _cfg(), installed=installed, reclaimable_gib=25.0) == "qwen3-coder:30b"

    monkeypatch.setattr("local_agent_mcp.server.estimate_reclaimable_ram_gib", lambda: 25.0)
    assert select_model(FakeClient(), "   ", _cfg()) == "qwen3-coder:30b"

    monkeypatch.setattr(server, "_client", lambda cfg=None: FakeClient())
    monkeypatch.setattr(server, "CONFIG", _cfg(read_only=False))
    listed = asyncio.run(server.local_models(action=" LIST "))
    assert listed["models"][0]["name"] == "qwen3-coder:30b"

    blank_pull = asyncio.run(server.local_models(action="pull", name="   "))
    assert blank_pull["status"] == "error"

    unknown_act = asyncio.run(server.local_models(action="delete"))
    assert unknown_act["status"] == "error"

    monkeypatch.setattr(server, "CONFIG", _cfg(read_only=True))
    ro_pull = asyncio.run(server.local_models(action="pull", name="gemma4:12b-mlx"))
    assert ro_pull["status"] == "refused"
