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
        "analyze_session_changepoints",
        "get_pretask_briefing",
        "mark_turn_feedback",
        "apply_drift_recovery",
        "evaluate_turn_with_llm",
        "get_unjudged_turns",
        "submit_turn_judgment",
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
