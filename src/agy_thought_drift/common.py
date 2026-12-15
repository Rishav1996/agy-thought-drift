"""Stdlib-only shared utilities for agy-thought-drift (zero heavy third-party imports).

Imported by both the sub-10ms lifecycle hook (`agy_thought_drift.hook`) and the
MCP server (`db.py`, `llm_eval.py`, `server.py`) so workspace IDs, prompt
sanitization, ignored tool names, and data paths never drift apart.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

DEFAULT_DATA_DIR = Path.home() / ".agy-thought-drift"

IGNORED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "update_focus",
        "update_steps",
        "enter_plan_mode",
        "exit_plan_mode",
        "view_drift_dashboard",
        "check_project_drift",
        "log_thought_turn",
        "analyze_changepoints",
        "analyze_session_changepoints",
        "get_pretask_briefing",
        "mark_turn_feedback",
        "apply_drift_recovery",
        "evaluate_turn_with_llm",
        "get_unjudged_turns",
        "submit_turn_judgment",
        "get_analysis_flow_packet",
        "submit_story_analysis",
        "submit_structured_analysis",
        "set_root_goal",
        "check_prompt_guardrail",
        "check_thought_guardrail",
        "check_plugin_setup",
        "configure_llm_reviewer",
    }
)

_META_TAG_NAMES = (
    r"ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE|CONTEXT_SUMMARY|"
    r"EPHEMERAL_MESSAGE|USER_PERTURBATION|BROWSER_HOST_FACTS"
)
_USER_REQ_CLOSED_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL | re.IGNORECASE)
_USER_REQ_OPEN_RE = re.compile(r"^.*?<USER_REQUEST>\s*", re.DOTALL | re.IGNORECASE)
_META_CLOSED_RE = re.compile(
    rf"<(?P<tag>{_META_TAG_NAMES})\b[^>]*>.*?</(?P=tag)>",
    re.DOTALL | re.IGNORECASE,
)
_META_OPEN_TAIL_RE = re.compile(
    rf"<(?:{_META_TAG_NAMES}|/USER_REQUEST)\b.*$",
    re.DOTALL | re.IGNORECASE,
)


def utf8_clean(value: Any) -> str:
    """Replace any lone UTF-16 surrogates so UTF-8 hashing and SQLite bindings never raise."""
    if value is None:
        return ""
    return str(value).encode("utf-8", errors="replace").decode("utf-8")


def normalize_workspace_arg(raw: str | None) -> str | None:
    """Normalize a filesystem path or `file://` URI into a clean directory string."""
    val = (raw or "").strip()
    if not val:
        return None
    if val.lower().startswith("file://"):
        parsed = urlparse(val)
        path_part = unquote(parsed.path or "")
        if len(path_part) >= 3 and path_part[0] == "/" and path_part[2] == ":":
            path_part = path_part[1:]
        val = path_part
    else:
        val = unquote(val)
    return val or None


def derive_project_id(workspace_path: str | None) -> str:
    """Derive a stable, readable project_id from a workspace directory path or file:// URI."""
    cleaned = normalize_workspace_arg(utf8_clean(workspace_path) if workspace_path else None)
    if not cleaned:
        return "default-project"
    try:
        resolved = str(Path(cleaned).resolve())
    except Exception:
        resolved = cleaned
    norm = resolved.replace("\\", "/").rstrip("/")
    name = norm.split("/")[-1].lower() or "workspace"
    safe_name = "".join(c if (c.isalnum() or c in "-_") else "-" for c in name).strip("-") or "workspace"
    digest = hashlib.sha256(norm.lower().encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{safe_name}-{digest}"


def strip_prompt_wrappers(raw: str | None, max_len: int = 0) -> str:
    """Extract clean user request text, stripping Antigravity metadata XML wrappers."""
    if not raw:
        return ""
    text = utf8_clean(raw).strip()
    m = _USER_REQ_CLOSED_RE.search(text)
    if m:
        text = m.group(1).strip()
    elif "<user_request>" in text.lower():
        text = _USER_REQ_OPEN_RE.sub("", text, count=1)
        text = _META_CLOSED_RE.sub("", text)
        text = _META_OPEN_TAIL_RE.sub("", text).strip()
    else:
        text = _META_CLOSED_RE.sub("", text)
        text = _META_OPEN_TAIL_RE.sub("", text).strip()
    if max_len > 0 and len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def normalize_http_url(url: str | None, default_url: str = "http://127.0.0.1:11434") -> str:
    """Ensure an HTTP/HTTPS URL has an explicit scheme and no trailing slash."""
    val = (url or "").strip().rstrip("/")
    if not val:
        return default_url.rstrip("/")
    if "://" not in val:
        val = f"http://{val}"
    return val


_PROJ_HASH_SUFFIX_RE = re.compile(r"-[0-9a-f]{6,12}$", re.IGNORECASE)
_UUID_LIKE_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_SESSION_HEX_RE = re.compile(r"^(?:session|chat)\s+[0-9a-f]{6,16}$", re.IGNORECASE)
_LEADING_SLASH_CMD_RE = re.compile(r"^/[a-z0-9_-]+\s*", re.IGNORECASE)
_LEADING_FILLER_RE = re.compile(
    r"^(?:please|can you|could you|help me|i want to|i need to|let'?s|we will|we need to|only focus on)\s+",
    re.IGNORECASE,
)


def format_project_display_name(project_id: str | None) -> str:
    """Strip internal hash suffix from project_id to produce a clean human-readable project name."""
    raw = utf8_clean(project_id).strip()
    if not raw or raw == "default-project":
        return "Workspace Project"
    cleaned = _PROJ_HASH_SUFFIX_RE.sub("", raw).strip("-_ ")
    return cleaned or raw


def is_raw_chat_id_like(label: str | None) -> bool:
    """Return True if a label looks like a raw UUID, hex chat_id, or 'Session <hex>' placeholder."""
    val = utf8_clean(label).strip()
    if not val:
        return True
    if val.lower() in ("default-chat", "this chat", "session", "chat", "current chat"):
        return True
    if _UUID_LIKE_RE.match(val) or _SESSION_HEX_RE.match(val):
        return True
    if _LEADING_SLASH_CMD_RE.fullmatch(val):
        return True
    if len(val) >= 8 and all(c in "0123456789abcdef-" for c in val.lower()) and any(c.isdigit() for c in val):
        return True
    return False


def derive_contextual_chat_name(
    first_prompt: str | None,
    project_label: str = "",
    max_chars: int = 54,
) -> str:
    """Derive a concise, human-readable contextual chat name from the opening request (never a UUID/hex ID)."""
    clean = strip_prompt_wrappers(first_prompt or "")
    clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", clean)
    clean = re.sub(r"[`*_#>]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip(" .,:;-–—")
    # Strip leading slash command(s); bare slash commands like "/inspect-drift" fall back to project context
    if _LEADING_SLASH_CMD_RE.match(clean):
        clean = _LEADING_SLASH_CMD_RE.sub("", clean).strip(" .,:;-–—")
    for _ in range(2):
        trimmed = _LEADING_FILLER_RE.sub("", clean).strip(" .,:;-–—")
        if trimmed and trimmed != clean:
            clean = trimmed
        else:
            break

    # Take first sentence/clause so the chat name stays scannable
    clause = re.split(r"(?<=[.!?])\s+|\s*[\n\r]+\s*|,\s+(?=[a-z])", clean, maxsplit=1)[0].strip(" .,:;-–—")
    if len(clause) < 10 and len(clean) > len(clause):
        clause = clean
    words = clause.split()
    if words:
        selected: list[str] = []
        total = 0
        for w in words[:9]:
            add = len(w) + (1 if selected else 0)
            if total + add > max_chars and selected:
                break
            selected.append(w)
            total += add
        candidate = " ".join(selected).strip(" .,:;-–—")
        if candidate:
            # Capitalize first letter without breaking camelCase or file names
            return candidate[0].upper() + candidate[1:]

    proj = format_project_display_name(project_label)
    return f"{proj} Investigation" if proj and proj != "Workspace Project" else "Workspace Investigation"
