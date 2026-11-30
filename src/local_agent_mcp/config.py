import os
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Iterable, Optional


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    ollama_host: str
    default_model: str
    primary_model: str
    fallback_model: str
    light_model: str
    num_ctx: int
    command_timeout: int  # seconds, per run_command
    min_heavy_ram_gib: float
    read_only: bool

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            ollama_host=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
            default_model=os.environ.get("DEFAULT_MODEL", "auto"),
            primary_model=os.environ.get("PRIMARY_MODEL", "qwen3-coder:30b"),
            fallback_model=os.environ.get("FALLBACK_MODEL", "qwen3.8:27b-mlx"),
            light_model=os.environ.get("LIGHT_MODEL", "gemma4:12b-mlx"),
            num_ctx=int(os.environ.get("OLLAMA_NUM_CTX", "32768")),
            command_timeout=int(os.environ.get("COMMAND_TIMEOUT", "120")),
            min_heavy_ram_gib=float(os.environ.get("MIN_HEAVY_RAM_GIB", "16.5")),
            read_only=_env_bool("LOCAL_AGENT_READONLY", False),
        )


def estimate_reclaimable_ram_gib() -> Optional[float]:
    """Estimate reclaimable unified memory in GiB on macOS via vm_stat.

    Returns None on non-macOS platforms or if vm_stat cannot be parsed.
    """
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
    except Exception:
        return None

    m = re.search(r"page size of (\d+) bytes", out)
    page_size = int(m.group(1)) if m else 16384

    reclaimable_keys = {
        "Pages free",
        "Pages inactive",
        "Pages speculative",
        "Pages purgeable",
    }
    pages = 0
    found = False
    for line in out.splitlines():
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        if key in reclaimable_keys:
            digits = re.sub(r"[^\d]", "", raw_val)
            if digits:
                pages += int(digits)
                found = True

    if not found:
        return None
    return round((pages * page_size) / (1024 ** 3), 2)


def _match_tag(candidate: str, pool: Iterable[str]) -> Optional[str]:
    pool_list = list(pool)
    if candidate in pool_list:
        return candidate
    base = candidate.split(":", 1)[0]
    for item in pool_list:
        if item.startswith(candidate) or item.split(":", 1)[0] == base and ":" not in candidate:
            return item
    return None


def resolve_model(
    requested: Optional[str],
    config: Config,
    installed: Iterable[str] = (),
    running: Iterable[dict] = (),
    reclaimable_gib: Optional[float] = None,
) -> str:
    """Resolve explicit model names or 'auto' based on installed models & RAM headroom.

    Accounts for memory already held by currently loaded Ollama models (since
    OLLAMA_MAX_LOADED_MODELS=1 reclaims the previous model slot on swap) and
    prefers keeping an already-warm heavy coding model resident.
    """
    req = (requested or config.default_model or "auto").strip()
    if req.lower() != "auto":
        return req

    installed_list = list(dict.fromkeys(m for m in installed if m))
    running_list = list(running)
    running_names = [r.get("name", "") for r in running_list if r.get("name")]

    heavy_candidates = list(dict.fromkeys([
        config.primary_model,
        config.fallback_model,
        "qwen3-coder:30b",
        "qwen3.8:27b-mlx",
    ]))
    light_candidates = list(dict.fromkeys([
        config.light_model,
        "gemma4:12b-mlx",
    ]))

    # 1. If a heavy coding model is already resident in Ollama, keep using it (zero load latency).
    for cand in heavy_candidates:
        warm = _match_tag(cand, running_names)
        if warm:
            return warm

    # 2. Compute effective Ollama memory budget (reclaimable OS pages + currently loaded Ollama slot).
    loaded_bytes = sum(
        int(r.get("size_vram") or r.get("size") or 0) for r in running_list
    )
    effective_gib: Optional[float] = (
        reclaimable_gib + (loaded_bytes / (1024 ** 3))
        if reclaimable_gib is not None
        else None
    )
    ram_healthy = effective_gib is None or effective_gib >= config.min_heavy_ram_gib

    if not installed_list:
        return config.primary_model if ram_healthy else config.light_model

    if ram_healthy:
        for cand in heavy_candidates:
            matched = _match_tag(cand, installed_list)
            if matched:
                return matched

    # 3. Tight unified memory (or no heavy model installed yet): route to lightweight model.
    for cand in light_candidates:
        matched = _match_tag(cand, installed_list)
        if matched:
            return matched

    # 4. Last-resort fallback to any heavy or installed model.
    for cand in heavy_candidates:
        matched = _match_tag(cand, installed_list)
        if matched:
            return matched
    return installed_list[0]
