import math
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


def _env_str(name: str, default: str) -> str:
    val = os.environ.get(name, "").strip()
    return val if val else default


def _env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
    except ValueError:
        return default
    return val if val > 0 else default


def _env_positive_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return val if math.isfinite(val) and val > 0 else default


def _env_nonneg_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return val if math.isfinite(val) and val >= 0 else default


@dataclass(frozen=True)
class Config:
    ollama_host: str = "http://localhost:11434"
    default_model: str = "auto"
    primary_model: str = "qwen3-coder:30b"
    fallback_model: str = "qwen3.8:27b-mlx"
    light_model: str = "gemma4:12b-mlx"
    num_ctx: int = 32768
    command_timeout: int = 120  # seconds, per run_command
    min_heavy_ram_gib: float = 14.5
    read_only: bool = False
    ollama_timeout: float = 180.0

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            ollama_host=_env_str("OLLAMA_HOST", "http://localhost:11434"),
            default_model=_env_str("DEFAULT_MODEL", "auto"),
            primary_model=_env_str("PRIMARY_MODEL", "qwen3-coder:30b"),
            fallback_model=_env_str("FALLBACK_MODEL", "qwen3.8:27b-mlx"),
            light_model=_env_str("LIGHT_MODEL", "gemma4:12b-mlx"),
            num_ctx=_env_positive_int("OLLAMA_NUM_CTX", 32768),
            command_timeout=_env_positive_int("COMMAND_TIMEOUT", 120),
            min_heavy_ram_gib=_env_nonneg_float("MIN_HEAVY_RAM_GIB", 14.5),
            read_only=_env_bool("LOCAL_AGENT_READONLY", False),
            ollama_timeout=_env_positive_float("OLLAMA_TIMEOUT", 180.0),
        )


def estimate_reclaimable_ram_gib() -> Optional[float]:
    """Estimate zero-swap evictable unified memory in GiB on macOS via vm_stat.

    Uses `(Pages free + File-backed pages)` when XNU reports `File-backed pages`
    (matching Activity Monitor's Free + Cached Files without counting dirty
    anonymous inactive pages or double-counting purgeable pages). Falls back to
    `(Pages free + Pages inactive + Pages speculative)` only if `File-backed pages`
    is absent. Returns None on non-macOS platforms or if vm_stat cannot be parsed.
    """
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=2)
    except Exception:
        return None

    m = re.search(r"page size of (\d+) bytes", out)
    page_size = int(m.group(1)) if m else 16384

    counts: dict[str, int] = {}
    for line in out.splitlines():
        if ":" not in line:
            continue
        key, raw_val = line.split(":", 1)
        key = key.strip()
        digits = re.sub(r"[^\d]", "", raw_val)
        if digits:
            counts[key] = int(digits)

    if "File-backed pages" in counts:
        pages = counts.get("Pages free", 0) + counts["File-backed pages"]
    else:
        fallback_keys = ("Pages free", "Pages inactive", "Pages speculative")
        if not any(k in counts for k in fallback_keys):
            return None
        pages = sum(counts.get(k, 0) for k in fallback_keys)

    return round((pages * page_size) / (1024 ** 3), 2)


def _match_tag(candidate: str, pool: Iterable[str]) -> Optional[str]:
    if not candidate:
        return None
    pool_list = list(pool)
    if candidate in pool_list:
        return candidate
    if ":" not in candidate:
        latest = f"{candidate}:latest"
        if latest in pool_list:
            return latest
        for item in pool_list:
            if item.split(":", 1)[0] == candidate:
                return item
    return None


def resolve_model(
    requested: Optional[str],
    config: Config,
    installed: Iterable[str] = (),
    running: Iterable[dict] = (),
    reclaimable_gib: Optional[float] = None,
    installed_sizes: Optional[dict[str, int]] = None,
) -> str:
    """Resolve explicit model names or 'auto' based on installed models, sizes & RAM headroom.

    Accounts for memory held by the largest currently loaded Ollama model slot (since
    OLLAMA_MAX_LOADED_MODELS=1 reclaims one warm slot on swap), checks candidate model
    footprint against effective RAM when sizes are known, and prefers keeping an
    already-warm heavy coding model resident.
    """
    req = (requested or "").strip() or (config.default_model or "").strip() or "auto"
    if req.lower() != "auto":
        return req

    installed_list = list(dict.fromkeys(m for m in installed if m))
    running_list = [r for r in running if isinstance(r, dict)]
    running_names = [r.get("name", "") for r in running_list if r.get("name")]
    sizes = installed_sizes or {}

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

    # 2. Compute effective Ollama memory budget (reclaimable OS pages + single reclaimed warm slot).
    def _slot_bytes(entry: dict) -> int:
        raw = entry.get("size_vram") or entry.get("size") or 0
        try:
            return max(0, int(raw))
        except (TypeError, ValueError):
            return 0

    loaded_bytes = max(
        (_slot_bytes(r) for r in running_list),
        default=0,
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
                size_bytes = sizes.get(matched)
                if size_bytes is not None and effective_gib is not None:
                    size_gib = int(size_bytes) / (1024 ** 3)
                    # MLX models allocate a ~4 GiB workspace buffer above weights; GGUF MoE
                    # models share Metal unified memory cleanly with ~3 GiB background compression.
                    margin_gib = 3.5 if "mlx" in matched.lower() else -3.0
                    required_gib = max(config.min_heavy_ram_gib, size_gib + margin_gib)
                    if effective_gib < required_gib:
                        continue
                return matched

    # 3. Tight unified memory (or heavy candidates exceed footprint): route to lightweight model.
    for cand in light_candidates:
        matched = _match_tag(cand, installed_list)
        if matched:
            return matched

    # 4. Last-resort fallback: pick the smallest installed model (preferring non-heavy models).
    def _is_heavy(model_name: str) -> bool:
        return any(_match_tag(cand, [model_name]) is not None for cand in heavy_candidates)

    def _fallback_key(idx_and_name: tuple[int, str]) -> tuple[float, bool, int]:
        idx, name = idx_and_name
        raw_size = sizes.get(name)
        size_val = float(raw_size) if raw_size is not None else float("inf")
        return (size_val, _is_heavy(name), idx)

    return min(enumerate(installed_list), key=_fallback_key)[1]
