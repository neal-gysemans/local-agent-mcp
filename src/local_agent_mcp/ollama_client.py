import json
import re
from typing import Any, Callable, Optional

import ollama

_FUNC_BLOCK_RE = re.compile(
    r"(?:<tool_call>\s*)?<function=([A-Za-z0-9_.-]+)>(.*?)</function>(?:\s*</tool_call>)?",
    re.DOTALL,
)
_PARAM_BLOCK_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.-]+)>(.*?)</parameter>",
    re.DOTALL,
)
_JSON_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>",
    re.DOTALL,
)
_INT_PARAMS = frozenset({"start_line", "end_line"})
_BOOL_PARAMS = frozenset({"replace_all"})


def _normalize_arguments(raw_args: Any) -> dict:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    try:
        return dict(raw_args)
    except Exception:
        return {}


def _coerce_xml_param(key: str, raw_val: str) -> Any:
    val = re.sub(r"^\r?\n", "", raw_val)
    val = re.sub(r"\r?\n$", "", val)
    if key in _INT_PARAMS:
        s = val.strip()
        if s.lstrip("-").isdigit():
            return int(s)
    if key in _BOOL_PARAMS:
        s = val.strip().lower()
        if s in {"true", "false"}:
            return s == "true"
    return val


def parse_inline_tool_calls(content: str) -> tuple[str, list[dict]]:
    """Fallback parser for Qwen3-Coder XML `<function=...>` or `<tool_call>{...}` tags
    when prose precedes a tool call and Ollama leaves `message.tool_calls` empty."""
    if not content or ("<function=" not in content and "<tool_call>" not in content):
        return content, []

    calls: list[dict] = []
    cleaned = content

    for match in _FUNC_BLOCK_RE.finditer(content):
        fn_name = match.group(1).strip()
        body = match.group(2)
        args: dict[str, Any] = {}
        for p_match in _PARAM_BLOCK_RE.finditer(body):
            p_key = p_match.group(1).strip()
            args[p_key] = _coerce_xml_param(p_key, p_match.group(2))
        calls.append({"function": {"name": fn_name, "arguments": args}})

    if calls:
        cleaned = _FUNC_BLOCK_RE.sub("", cleaned)
        cleaned = cleaned.replace("</tool_call>", "").replace("<tool_call>", "").strip()
        return cleaned, calls

    for match in _JSON_TOOL_CALL_RE.finditer(content):
        try:
            payload = json.loads(match.group(1))
        except Exception:
            continue
        if isinstance(payload, dict) and payload.get("name"):
            calls.append({
                "function": {
                    "name": str(payload["name"]),
                    "arguments": _normalize_arguments(payload.get("arguments")),
                }
            })

    if calls:
        cleaned = _JSON_TOOL_CALL_RE.sub("", cleaned).strip()

    return cleaned, calls


class OllamaClient:
    """Thin wrapper over the ollama Python client with explicit context sizing."""

    def __init__(self, host: str, num_ctx: int = 32768):
        self._client = ollama.Client(host=host)
        self._num_ctx = num_ctx

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
        num_ctx: Optional[int] = None,
    ) -> dict:
        """One chat round. Returns normalized 'message' dict with 'content' & 'tool_calls'."""
        resp = self._client.chat(
            model=model,
            messages=messages,
            tools=tools,
            options={
                "num_ctx": num_ctx or self._num_ctx,
                "temperature": 0.1,
            },
        )
        msg = resp["message"]
        raw_calls = msg.get("tool_calls") or []
        norm_calls = []
        for tc in raw_calls:
            fn = tc.get("function") if isinstance(tc, dict) else getattr(tc, "function", None)
            if fn is None:
                continue
            name = fn.get("name") if isinstance(fn, dict) else getattr(fn, "name", "")
            raw_args = fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", None)
            norm_calls.append({
                "function": {
                    "name": name,
                    "arguments": _normalize_arguments(raw_args),
                }
            })

        content = msg.get("content", "") or ""
        if not norm_calls and tools:
            content, norm_calls = parse_inline_tool_calls(content)

        return {
            "role": msg.get("role", "assistant"),
            "content": content,
            "tool_calls": norm_calls,
        }

    def list_models(self) -> list[dict]:
        data = self._client.list()
        models = data.get("models", []) if isinstance(data, dict) else getattr(data, "models", [])
        out = []
        for m in models:
            if isinstance(m, dict):
                name = m.get("model") or m.get("name")
                size = m.get("size")
                modified_at = str(m.get("modified_at", ""))
            else:
                name = getattr(m, "model", None) or getattr(m, "name", None)
                size = getattr(m, "size", None)
                modified_at = str(getattr(m, "modified_at", ""))
            out.append({
                "name": name,
                "size": size,
                "modified_at": modified_at,
            })
        return out

    def list_running(self) -> list[dict]:
        """Return currently loaded models in Ollama memory via /api/ps."""
        try:
            data = self._client.ps()
        except Exception:
            return []
        models = data.get("models", []) if isinstance(data, dict) else getattr(data, "models", [])
        out = []
        for m in models:
            if isinstance(m, dict):
                name = m.get("model") or m.get("name")
                size = m.get("size")
                size_vram = m.get("size_vram")
            else:
                name = getattr(m, "model", None) or getattr(m, "name", None)
                size = getattr(m, "size", None)
                size_vram = getattr(m, "size_vram", None)
            if name:
                out.append({"name": name, "size": size, "size_vram": size_vram})
        return out

    def pull_model(
        self,
        name: str,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> dict:
        last_status = ""
        for chunk in self._client.pull(name, stream=True):
            status = chunk.get("status", "") if isinstance(chunk, dict) else getattr(chunk, "status", "")
            if status and status != last_status:
                last_status = status
                if on_progress:
                    on_progress(status)
        return {"status": last_status or "completed", "name": name}
