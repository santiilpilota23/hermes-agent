"""Gateway runtime-metadata footer.

Renders a compact footer showing runtime state and appends it to the FINAL
message of an agent turn when enabled.  Off by default.

Config (``~/.hermes/config.yaml``)::

    display:
      runtime_footer:
        enabled: true
        fields: [model, ctx_bar, toks_per_sec, output_tokens, elapsed, turn, compaction_dot]

Per-platform overrides live under ``display.platforms.<platform>.runtime_footer``.
Users can toggle the global setting with ``/footer on|off``.

The footer is appended to the final response text in ``gateway/run.py`` right
before returning the response to the adapter send path.  When streaming is on
and the final text has already been delivered piecemeal, the footer is sent as
a separate trailing message via ``send_trailing_footer()``.

Available fields
----------------
model            : short model name (vendor/ prefix stripped)
ctx_bar          : visual bar of ctx% toward compaction threshold  e.g. 🧠 [████████░░] 78%
context_pct      : plain numeric ctx% toward compaction threshold  e.g. 78%
toks_per_sec     : output generation speed                         e.g. ⚡ 23 t/s
output_tokens    : output tokens this turn                         e.g. 📝 847 tok
elapsed          : wall-clock turn time                            e.g. ⏱ 36s
turn             : turn number in session                          e.g. 🔄 #12
compaction_dot   : session-health dot (🟡≥3, 🟠≥5, 🔴≥7 compressions)
cwd              : current working directory (~ collapsed)
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional

_DEFAULT_FIELDS: tuple[str, ...] = ("model", "ctx_bar", "toks_per_sec", "output_tokens", "elapsed", "turn", "compaction_dot")
_SEP = "  "

# Compaction-dot thresholds (number of compressions → dot colour)
_DOT_YELLOW = 3
_DOT_ORANGE = 5
_DOT_RED = 7

BAR_FILLED = "█"
BAR_EMPTY = "░"
BAR_WIDTH = 10


def _home_relative_cwd(cwd: str) -> str:
    if not cwd:
        return ""
    try:
        home = os.path.expanduser("~")
        p = os.path.abspath(cwd)
        if home and (p == home or p.startswith(home + os.sep)):
            return "~" + p[len(home):]
        return p
    except Exception:
        return cwd


def _model_short(model: Optional[str]) -> str:
    if not model:
        return ""
    import re
    name = model.rsplit("/", 1)[-1]
    name = re.sub(r"\.gguf$", "", name, flags=re.IGNORECASE)
    # strip quantization suffix: -UD-Q4_K_XL_unsloth, -Q4_K_M, -q4_k_m, etc.
    name = re.sub(r"-(?:[A-Z]{2,3}-)?[Qq]\d.*$", "", name)
    return name


def _ctx_bar(context_tokens: int, threshold_tokens: int) -> str:
    """Render visual bar of ctx% toward compaction threshold."""
    if threshold_tokens <= 0:
        return ""
    pct = max(0, min(100, round((context_tokens / threshold_tokens) * 100)))
    filled = round(pct / 100 * BAR_WIDTH)
    bar = BAR_FILLED * filled + BAR_EMPTY * (BAR_WIDTH - filled)
    return f"🧠 [{bar}] {pct}%"


def _compaction_dot(compression_count: int) -> str:
    if compression_count >= _DOT_RED:
        return "🔴"
    if compression_count >= _DOT_ORANGE:
        return "🟠"
    if compression_count >= _DOT_YELLOW:
        return "🟡"
    return ""


def resolve_footer_config(
    user_config: dict[str, Any] | None,
    platform_key: str | None = None,
) -> dict[str, Any]:
    """Resolve effective runtime-footer config for *platform_key*.

    Merge order (later wins):
        1. Built-in defaults (enabled=False)
        2. ``display.runtime_footer``
        3. ``display.platforms.<platform_key>.runtime_footer``
    """
    resolved = {"enabled": False, "fields": list(_DEFAULT_FIELDS)}
    cfg = (user_config or {}).get("display") or {}

    global_cfg = cfg.get("runtime_footer")
    if isinstance(global_cfg, dict):
        if "enabled" in global_cfg:
            resolved["enabled"] = bool(global_cfg.get("enabled"))
        if isinstance(global_cfg.get("fields"), list) and global_cfg["fields"]:
            resolved["fields"] = [str(f) for f in global_cfg["fields"]]

    if platform_key:
        platforms = cfg.get("platforms") or {}
        plat_cfg = platforms.get(platform_key)
        if isinstance(plat_cfg, dict):
            plat_footer = plat_cfg.get("runtime_footer")
            if isinstance(plat_footer, dict):
                if "enabled" in plat_footer:
                    resolved["enabled"] = bool(plat_footer.get("enabled"))
                if isinstance(plat_footer.get("fields"), list) and plat_footer["fields"]:
                    resolved["fields"] = [str(f) for f in plat_footer["fields"]]

    return resolved


def format_runtime_footer(
    *,
    model: Optional[str],
    context_tokens: int,
    context_length: Optional[int],
    compress_threshold_tokens: Optional[int] = None,
    compression_count: int = 0,
    output_tokens: int = 0,
    toks_per_sec: float = 0.0,
    elapsed_sec: float = 0.0,
    turn: int = 0,
    cwd: Optional[str] = None,
    has_reasoning: bool = False,
    fields: Iterable[str] = _DEFAULT_FIELDS,
) -> str:
    """Render the footer line, or return "" if no fields have data."""
    # Effective threshold for progress bar: prefer explicit threshold_tokens,
    # fall back to context_length (shows % of full window instead).
    _threshold = compress_threshold_tokens or context_length or 0

    parts: list[str] = []
    for field in fields:
        if field == "model":
            m = _model_short(model)
            if m:
                parts.append(m)

        elif field == "ctx_bar":
            if _threshold > 0 and context_tokens >= 0:
                parts.append(_ctx_bar(context_tokens, _threshold))

        elif field == "context_pct":
            if _threshold > 0 and context_tokens >= 0:
                pct = max(0, min(100, round((context_tokens / _threshold) * 100)))
                parts.append(f"{pct}%")

        elif field == "toks_per_sec":
            if toks_per_sec > 0:
                parts.append(f"⚡ {toks_per_sec:.0f} t/s")

        elif field == "output_tokens":
            if output_tokens > 0:
                parts.append(f"📝 {output_tokens:,} tok")

        elif field == "elapsed":
            if elapsed_sec > 0:
                parts.append(f"⏱ {elapsed_sec:.0f}s")

        elif field == "turn":
            if turn > 0:
                parts.append(f"🔄 #{turn}")

        elif field == "compaction_dot":
            dot = _compaction_dot(compression_count)
            if dot:
                parts.append(dot)

        elif field == "cwd":
            rel = _home_relative_cwd(cwd or os.environ.get("TERMINAL_CWD", ""))
            if rel:
                parts.append(rel)

        elif field == "thinking":
            parts.append("🧠 think:on" if has_reasoning else "💬 think:off")

        # Unknown field names are silently ignored.

    if not parts:
        return ""
    return _SEP.join(parts)


def build_footer_line(
    *,
    user_config: dict[str, Any] | None,
    platform_key: str | None,
    model: Optional[str],
    context_tokens: int,
    context_length: Optional[int],
    compress_threshold_tokens: Optional[int] = None,
    compression_count: int = 0,
    output_tokens: int = 0,
    toks_per_sec: float = 0.0,
    elapsed_sec: float = 0.0,
    turn: int = 0,
    cwd: Optional[str] = None,
    has_reasoning: bool = False,
) -> str:
    """Top-level entry point used by gateway/run.py."""
    cfg = resolve_footer_config(user_config, platform_key)
    if not cfg.get("enabled"):
        return ""
    return format_runtime_footer(
        model=model,
        context_tokens=context_tokens,
        context_length=context_length,
        compress_threshold_tokens=compress_threshold_tokens,
        compression_count=compression_count,
        output_tokens=output_tokens,
        toks_per_sec=toks_per_sec,
        elapsed_sec=elapsed_sec,
        turn=turn,
        cwd=cwd,
        has_reasoning=has_reasoning,
        fields=cfg.get("fields") or _DEFAULT_FIELDS,
    )
