import asyncio

from local_agent_mcp.config import Config, resolve_model
from local_agent_mcp.ollama_client import parse_inline_tool_calls
from local_agent_mcp.server import mcp, shape_models_list


def _cfg(**overrides) -> Config:
    base = dict(
        ollama_host="http://localhost:11434",
        default_model="auto",
        primary_model="qwen3-coder:30b",
        fallback_model="qwen3.8:27b-mlx",
        light_model="gemma4:12b-mlx",
        num_ctx=32768,
        command_timeout=120,
        min_heavy_ram_gib=16.5,
        read_only=False,
    )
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


def test_mcp_exposes_expected_tools_without_leaking_ctx():
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    assert {"local_execute", "local_scout", "local_consult", "local_models"} <= set(tools)
    for tool in tools.values():
        assert "ctx" not in tool.input_schema.get("properties", {})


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
