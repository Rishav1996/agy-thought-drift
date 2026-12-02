#!/usr/bin/env python3
"""Sub-10ms stdlib-only Antigravity lifecycle hook for thought drift telemetry.

Reads the Antigravity hook JSON payload from stdin, extracts task prompts,
reasoning/thought blocks, and tool metadata, and appends one row to
`~/.agy-thought-drift/telemetry.db` (`raw_hook_events` table in WAL mode).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

_TAIL_READ_BYTES = 16384
_MAX_TEXT_LEN = 4000
_MAX_ARGS_LEN = 600


def _truncate(value, limit: int) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _derive_project_id(workspace_path: str) -> str:
    if not workspace_path or not workspace_path.strip():
        return "default-project"
    try:
        resolved = str(Path(workspace_path).resolve())
    except Exception:
        resolved = workspace_path
    norm = resolved.replace("\\", "/").rstrip("/")
    name = norm.split("/")[-1].lower() or "workspace"
    safe = "".join(c if (c.isalnum() or c in "-_") else "-" for c in name).strip("-") or "workspace"
    digest = hashlib.sha256(norm.lower().encode("utf-8")).hexdigest()[:8]
    return f"{safe}-{digest}"


def _resolve_workspace_root(payload: dict) -> str:
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd.strip() and os.path.isdir(cwd):
        return cwd
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for p in ws_paths:
            if isinstance(p, str) and p.strip() and os.path.isdir(p):
                return p
    return os.getcwd()


def _extract_thought_from_payload(payload: dict) -> str:
    for key in ("thought", "reasoning", "thinking", "modelThought", "rationale"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return _truncate(val, _MAX_TEXT_LEN)
        if isinstance(val, dict):
            nested = val.get("text") or val.get("content") or val.get("thought")
            if isinstance(nested, str) and nested.strip():
                return _truncate(nested, _MAX_TEXT_LEN)
    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        for key in ("thought", "reasoning", "rationale"):
            val = tool_call.get(key)
            if isinstance(val, str) and val.strip():
                return _truncate(val, _MAX_TEXT_LEN)
    return ""


def _extract_thought_from_transcript(transcript_path: str | None) -> str:
    if not transcript_path or not isinstance(transcript_path, str):
        return ""
    try:
        if not os.path.isfile(transcript_path):
            return ""
        size = os.path.getsize(transcript_path)
        with open(transcript_path, "rb") as fh:
            if size > _TAIL_READ_BYTES:
                fh.seek(size - _TAIL_READ_BYTES)
                chunk = fh.read(_TAIL_READ_BYTES)
                nl = chunk.find(b"\n")
                if nl != -1:
                    chunk = chunk[nl + 1 :]
            else:
                chunk = fh.read()
        for raw_line in reversed(chunk.decode("utf-8", errors="ignore").splitlines()):
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                entry = json.loads(raw_line)
            except Exception:
                continue
            if not isinstance(entry, dict):
                continue
            for key in ("thought", "reasoning", "thinking", "modelThought"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    return _truncate(val, _MAX_TEXT_LEN)
            content = entry.get("content") or entry.get("parts")
            if isinstance(content, list):
                for part in reversed(content):
                    if isinstance(part, dict) and part.get("type") in ("thinking", "thought", "reasoning"):
                        txt = part.get("thinking") or part.get("thought") or part.get("text")
                        if isinstance(txt, str) and txt.strip():
                            return _truncate(txt, _MAX_TEXT_LEN)
    except Exception:
        return ""
    return ""


def _summarize_args(args) -> str:
    if args is None:
        return ""
    if isinstance(args, str):
        return _truncate(args, _MAX_ARGS_LEN)
    if isinstance(args, dict):
        try:
            return _truncate(json.dumps(args, separators=(",", ":"), ensure_ascii=False), _MAX_ARGS_LEN)
        except Exception:
            return _truncate(repr(args), _MAX_ARGS_LEN)
    return _truncate(repr(args), _MAX_ARGS_LEN)


def _record_event(payload: dict) -> None:
    hook_event = str(payload.get("hookEventName") or "PostToolUse")
    chat_id = str(payload.get("conversationId") or "default-chat")
    workspace_root = _resolve_workspace_root(payload)
    project_id = str(payload.get("projectId") or _derive_project_id(workspace_root))
    task_prompt = _truncate(payload.get("lastUserInput") or payload.get("prompt") or "", _MAX_TEXT_LEN)

    tool_call = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    tool_name = str(
        tool_call.get("name")
        or payload.get("toolName")
        or ("agent_stop" if hook_event == "Stop" else "unknown")
    )
    tool_args_summary = _summarize_args(tool_call.get("args") or payload.get("toolArgs"))

    error_val = payload.get("error")
    error_str = _truncate(error_val, _MAX_TEXT_LEN) if error_val else ""
    if hook_event == "Stop":
        tool_status = "error" if error_str else "stopped"
    else:
        tool_status = "error" if error_str else "success"

    thought = _extract_thought_from_payload(payload)
    if not thought:
        thought = _extract_thought_from_transcript(payload.get("transcriptPath"))
    if not thought and hook_event == "Stop":
        reason = payload.get("terminationReason") or "NO_TOOL_CALL"
        thought = f"Execution loop terminated ({reason})."

    step_idx = payload.get("stepIdx")
    if not isinstance(step_idx, int):
        step_idx = payload.get("executionNum") if isinstance(payload.get("executionNum"), int) else None

    db_path = Path(os.environ.get("AGY_DRIFT_DB_PATH") or (Path.home() / ".agy-thought-drift" / "telemetry.db")).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    conn = sqlite3.connect(str(db_path), timeout=3.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=3000;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_hook_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id TEXT NOT NULL,
                chat_id TEXT NOT NULL,
                step_idx INTEGER,
                hook_event TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                task_prompt TEXT NOT NULL DEFAULT '',
                thought TEXT NOT NULL DEFAULT '',
                tool_name TEXT NOT NULL DEFAULT '',
                tool_args_summary TEXT NOT NULL DEFAULT '',
                tool_status TEXT NOT NULL DEFAULT 'success',
                error TEXT,
                workspace_root TEXT NOT NULL DEFAULT '',
                processed INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            INSERT INTO raw_hook_events (
                project_id, chat_id, step_idx, hook_event, timestamp,
                task_prompt, thought, tool_name, tool_args_summary,
                tool_status, error, workspace_root, processed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                project_id,
                chat_id,
                step_idx,
                hook_event,
                ts,
                task_prompt,
                thought,
                tool_name,
                tool_args_summary,
                tool_status,
                error_str if error_str else None,
                workspace_root,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def main() -> None:
    hook_event = ""
    try:
        raw = sys.stdin.read()
        if raw and raw.strip():
            payload = json.loads(raw)
            if isinstance(payload, dict):
                hook_event = str(payload.get("hookEventName") or "")
                _record_event(payload)
    except Exception:
        # Never block or crash the agent execution loop due to telemetry errors.
        pass

    if hook_event == "Stop":
        sys.stdout.write('{"decision":"allow"}\n')
    else:
        sys.stdout.write("{}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
