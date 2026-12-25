import json
import re
from typing import Any, Callable, Optional

import ollama

_TOP_LEVEL_TOKEN_RE = re.compile(
    r"(?P<fence>`{3,}[\s\S]*?`{3,}|~{3,}[\s\S]*?~{3,}|`{2,}[\s\S]*?`{2,}|`[^`\r\n]+`|`[^`]*?</(?:function|tool_call)>\s*`)"
    r"|(?P<xml_call>(?:<tool_call>\s*)?<function=(?P<fn_name>[A-Za-z0-9_.-]+)>(?P<fn_body>[\s\S]*?)</function>(?:\s*</tool_call>)?)"
    r"|(?P<json_call><tool_call>\s*(?P<json_body>\{[\s\S]*?\})\s*</tool_call>)",
    re.DOTALL,
)
_PARAM_BLOCK_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.-]+)>(.*?)</parameter>(?=\s*(?:<parameter=|</function>))",
    re.DOTALL,
)
_INT_PARAMS = frozenset({"start_line", "end_line"})
_BOOL_PARAMS = frozenset({"replace_all", "regex"})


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


def _strip_single_newline_pair(raw_val: str) -> str:
    if raw_val.startswith("\r\n"):
        val = raw_val[2:]
    elif raw_val.startswith("\n"):
        val = raw_val[1:]
    else:
        return raw_val

    if val.endswith("\r\n"):
        return val[:-2]
    if val.endswith("\n"):
        return val[:-1]
    return val


def _coerce_xml_param(key: str, raw_val: str) -> Any:
    val = _strip_single_newline_pair(raw_val)
    if key in _INT_PARAMS:
        s = val.strip()
        if s.lstrip("-").isdigit():
            return int(s)
    if key in _BOOL_PARAMS:
        s = val.strip().lower()
        if s in {"true", "false"}:
            return s == "true"
    return val


def parse_inline_tool_calls(
    content: str,
    allowed_tools: Optional[set[str]] = None,
) -> tuple[str, list[dict]]:
    """Fallback parser for Qwen3-Coder XML `<function=...>` or `<tool_call>{...}` tags
    when prose precedes a tool call and Ollama leaves `message.tool_calls` empty.

    Ignores fenced markdown code blocks and inline backtick spans so prose quoting
    tool-call syntax is never executed, and filters by `allowed_tools` when provided.
    """
    if not content or ("<function=" not in content and "<tool_call>" not in content):
        return content, []

    calls: list[dict] = []
    spans_to_strip: list[tuple[int, int]] = []

    for match in _TOP_LEVEL_TOKEN_RE.finditer(content):
        kind = match.lastgroup
        if kind == "fence":
            continue
        if kind == "xml_call":
            fn_name = match.group("fn_name").strip()
            if allowed_tools is not None and fn_name not in allowed_tools:
                continue
            body_with_sentinel = match.group("fn_body") + "</function>"
            args: dict[str, Any] = {}
            for p_match in _PARAM_BLOCK_RE.finditer(body_with_sentinel):
                p_key = p_match.group(1).strip()
                args[p_key] = _coerce_xml_param(p_key, p_match.group(2))
            calls.append({"function": {"name": fn_name, "arguments": args}})
            spans_to_strip.append((match.start(), match.end()))
        elif kind == "json_call":
            try:
                payload = json.loads(match.group("json_body"))
            except Exception:
                continue
            if not (isinstance(payload, dict) and payload.get("name")):
                continue
            fn_name = str(payload["name"])
            if allowed_tools is not None and fn_name not in allowed_tools:
                continue
            calls.append({
                "function": {
                    "name": fn_name,
                    "arguments": _normalize_arguments(payload.get("arguments")),
                }
            })
            spans_to_strip.append((match.start(), match.end()))

    if not calls:
        return content, []

    parts: list[str] = []
    cursor = 0
    for start, end in spans_to_strip:
        parts.append(content[cursor:start])
        cursor = end
    parts.append(content[cursor:])
    cleaned = "".join(parts).strip()
    return cleaned, calls


class OllamaClient:
    """Thin wrapper over the ollama Python client with explicit timeout, num_ctx, and think=False."""

    def __init__(self, host: str, num_ctx: int = 32768, timeout: float = 180.0):
        self._client = ollama.Client(host=host, timeout=timeout)
        self._num_ctx = num_ctx
        self._timeout = timeout

    def chat(
        self,
        model: str,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
        num_ctx: Optional[int] = None,
        think: Optional[bool] = False,
    ) -> dict:
        """One chat round. Returns normalized 'message' dict with 'content' & 'tool_calls'."""
        chat_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "options": {
                "num_ctx": num_ctx or self._num_ctx,
                "temperature": 0.1,
            },
        }
        if think is not None:
            chat_kwargs["think"] = think

        try:
            resp = self._client.chat(**chat_kwargs)
        except ollama.ResponseError as exc:
            err_lower = str(exc).lower()
            if think is not None and ("think" in err_lower or "reasoning" in err_lower):
                chat_kwargs.pop("think", None)
                resp = self._client.chat(**chat_kwargs)
            else:
                raise

        msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
        if msg is None:
            msg = {}
        raw_calls = (
            msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
        ) or []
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

        raw_content = (
            msg.get("content", "") if isinstance(msg, dict) else getattr(msg, "content", "")
        )
        content = raw_content or ""
        if not norm_calls and tools:
            allowed = {
                t["function"]["name"]
                for t in tools
                if isinstance(t, dict)
                and isinstance(t.get("function"), dict)
                and t["function"].get("name")
            }
            content, norm_calls = parse_inline_tool_calls(
                content,
                allowed_tools=allowed if allowed else None,
            )

        raw_role = (
            msg.get("role", "assistant")
            if isinstance(msg, dict)
            else getattr(msg, "role", "assistant")
        )
        return {
            "role": raw_role or "assistant",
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
