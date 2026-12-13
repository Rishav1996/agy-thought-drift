#!/usr/bin/env python3
"""Sub-10ms stdlib-only Antigravity lifecycle hook for thought drift telemetry.

Reads the Antigravity hook JSON payload from stdin, extracts clean user requests,
assistant reasoning/conclusions, and real tool metadata (ignoring self-telemetry
and UI progress-bar housekeeping tools), and appends one row to
`~/.agy-thought-drift/telemetry.db` (`raw_hook_events` table in WAL mode).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

_READ_CHUNK_BYTES = 65536
_MAX_SCAN_BYTES = 524288
_MAX_TEXT_LEN = 4000
_MAX_ARGS_LEN = 600

# Self-telemetry & UI housekeeping tools excluded from behavioral drift scoring
_IGNORED_TOOL_NAMES = frozenset(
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


def _truncate(value, limit: int) -> str:
    if value is None:
        return ""
    text = str(value).encode("utf-8", errors="replace").decode("utf-8").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _clean_user_prompt(raw: str | None) -> str:
    if not raw:
        return ""
    text = str(raw).strip()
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
    return _truncate(text, _MAX_TEXT_LEN)


def _is_ignored_tool(tool_name: str) -> bool:
    norm = (tool_name or "").strip().lower()
    if not norm:
        return False
    if norm in _IGNORED_TOOL_NAMES:
        return True
    # Namespaced MCP calls such as agy-thought-drift_agy-thought-drift:check_project_drift
    if "agy-thought-drift" in norm or "agy_thought_drift" in norm:
        return True
    for suffix in _IGNORED_TOOL_NAMES:
        if norm.endswith(f":{suffix}") or norm.endswith(f"/{suffix}") or norm.endswith(f"__{suffix}"):
            return True
    return False


def _uri_or_path_to_dir(raw: str) -> str | None:
    val = (raw or "").strip()
    if not val:
        return None
    if val.lower().startswith("file://"):
        parsed = urlparse(val)
        path_part = unquote(parsed.path or "")
        # Windows file:///e:/Workspace -> /e:/Workspace
        if len(path_part) >= 3 and path_part[0] == "/" and path_part[2] == ":":
            path_part = path_part[1:]
        val = path_part
    else:
        val = unquote(val)
    if os.path.isdir(val):
        return val
    return None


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
    digest = hashlib.sha256(norm.lower().encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{safe}-{digest}"


def _resolve_workspace_root(payload: dict) -> str:
    for key in ("cwd", "workspaceRoot", "workspacePath"):
        val = payload.get(key)
        if isinstance(val, str):
            resolved = _uri_or_path_to_dir(val)
            if resolved:
                return resolved

    for list_key in ("workspacePaths", "workspaceUris"):
        items = payload.get(list_key)
        if isinstance(items, list):
            for item in items:
                if isinstance(item, str):
                    resolved = _uri_or_path_to_dir(item)
                    if resolved:
                        return resolved

    # Avoid misattributing unrelated workspaces to the plugin's own install directory
    cwd_fallback = os.getcwd()
    norm_cwd = cwd_fallback.replace("\\", "/").lower()
    if "/.gemini/config/plugins/" in norm_cwd or "/antigravity/builtin/plugins/" in norm_cwd:
        return ""
    return cwd_fallback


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


def _combine_thought_and_conclusion(thinking: str, conclusion: str) -> str:
    t_clean = (thinking or "").strip()
    c_clean = (conclusion or "").strip()
    if t_clean and c_clean and c_clean not in t_clean:
        t_part = _truncate(t_clean, 2200)
        c_part = _truncate(c_clean, 1750)
        return _truncate(f"{t_part}\n\n{c_part}", _MAX_TEXT_LEN)
    return _truncate(t_clean or c_clean, _MAX_TEXT_LEN)


def _iter_transcript_lines_reverse(fh, file_size: int):
    """Yield complete UTF-8 lines from the end of `fh` up to `_MAX_SCAN_BYTES`."""
    pos = file_size
    scanned = 0
    carry = b""
    while pos > 0 and scanned < _MAX_SCAN_BYTES:
        read_len = min(_READ_CHUNK_BYTES, pos, _MAX_SCAN_BYTES - scanned)
        pos -= read_len
        scanned += read_len
        fh.seek(pos)
        buf = fh.read(read_len) + carry
        lines = buf.split(b"\n")
        if pos > 0:
            carry = lines[0]
            complete = lines[1:]
        else:
            carry = b""
            complete = lines
        for raw_bytes in reversed(complete):
            line = raw_bytes.decode("utf-8", errors="ignore").strip()
            if line:
                yield line


def _extract_context_from_transcript(transcript_path: str | None) -> tuple[str, str, str]:
    """Return `(latest_model_thought, latest_user_prompt, latest_deliverable)` from transcript.jsonl."""
    if not transcript_path or not isinstance(transcript_path, str):
        return "", "", ""
    try:
        if not os.path.isfile(transcript_path):
            return "", "", ""
        size = os.path.getsize(transcript_path)
        if size <= 0:
            return "", "", ""

        found_thought = ""
        found_prompt = ""
        found_conclusion = ""
        with open(transcript_path, "rb") as fh:
            for raw_line in _iter_transcript_lines_reverse(fh, size):
                try:
                    entry = json.loads(raw_line)
                except Exception:
                    continue
                if not isinstance(entry, dict):
                    continue

                entry_type = str(entry.get("type") or "").upper()
                source = str(entry.get("source") or "").upper()

                if not found_prompt and (entry_type == "USER_INPUT" or source == "USER_EXPLICIT"):
                    raw_u = entry.get("content") or entry.get("text")
                    if isinstance(raw_u, list):
                        text_chunks = [
                            (p.get("text") or p.get("content") or "")
                            if isinstance(p, dict)
                            else (p if isinstance(p, str) else "")
                            for p in raw_u
                            if not isinstance(p, dict) or str(p.get("type") or "text").lower() in ("", "text", "input_text")
                        ]
                        raw_u = "\n".join(c for c in text_chunks if isinstance(c, str) and c.strip())
                    if isinstance(raw_u, str) and raw_u.strip():
                        cleaned_u = _clean_user_prompt(raw_u)
                        if cleaned_u:
                            found_prompt = cleaned_u

                # Skip raw tool-output GENERIC blobs when looking for model reasoning
                if (not found_thought or not found_conclusion) and entry_type != "GENERIC":
                    thinking_val = ""
                    content_val = ""
                    for key in ("thinking", "thought", "reasoning", "modelThought"):
                        val = entry.get(key)
                        if isinstance(val, str) and val.strip():
                            thinking_val = val.strip()
                            break
                    if entry_type in ("PLANNER_RESPONSE", "MODEL_RESPONSE", "ASSISTANT"):
                        c_val = entry.get("content")
                        if isinstance(c_val, str) and c_val.strip():
                            content_val = c_val.strip()
                    parts = entry.get("content") or entry.get("parts")
                    if isinstance(parts, list):
                        for part in reversed(parts):
                            if not isinstance(part, dict):
                                continue
                            ptype = str(part.get("type") or "").lower()
                            if not thinking_val and ptype in ("thinking", "thought", "reasoning"):
                                txt = part.get("thinking") or part.get("thought") or part.get("text")
                                if isinstance(txt, str) and txt.strip():
                                    thinking_val = txt.strip()
                            elif not content_val and ptype == "text":
                                txt = part.get("text") or part.get("content")
                                if isinstance(txt, str) and txt.strip():
                                    content_val = txt.strip()
                    if not found_conclusion and content_val:
                        found_conclusion = _truncate(content_val, _MAX_TEXT_LEN)
                    if not found_thought and (thinking_val or content_val):
                        found_thought = _combine_thought_and_conclusion(thinking_val, content_val)

                if found_thought and found_prompt and found_conclusion:
                    break
        return found_thought, found_prompt, found_conclusion
    except Exception:
        return "", "", ""


def _summarize_args(args) -> str:
    if args is None:
        return ""
    if isinstance(args, str):
        return _truncate(args, _MAX_ARGS_LEN)
    if isinstance(args, dict):
        # Unwrap nested call_mcp_tool ServerName/ToolName if present
        try:
            return _truncate(json.dumps(args, separators=(",", ":"), ensure_ascii=False), _MAX_ARGS_LEN)
        except Exception:
            return _truncate(repr(args), _MAX_ARGS_LEN)
    return _truncate(repr(args), _MAX_ARGS_LEN)


def _record_event(payload: dict) -> str | None:
    hook_event = str(payload.get("hookEventName") or "PostToolUse")
    tool_call = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    raw_tool_name = str(
        tool_call.get("name")
        or payload.get("toolName")
        or ("agent_stop" if hook_event == "Stop" else "unknown")
    )

    # Check if this is a self-telemetry or UI progress-bar call (including via call_mcp_tool or drift subagents)
    raw_args = tool_call.get("args") or payload.get("toolArgs")
    parsed_args = raw_args
    if isinstance(raw_args, str) and raw_args.strip().startswith("{"):
        try:
            maybe_dict = json.loads(raw_args)
            if isinstance(maybe_dict, dict):
                parsed_args = maybe_dict
        except Exception:
            pass
    if hook_event not in ("Stop", "PreInvocation"):
        if _is_ignored_tool(raw_tool_name):
            return None
        if raw_tool_name.lower() == "invoke_subagent" and isinstance(parsed_args, dict):
            sub_type = str(parsed_args.get("TypeName") or parsed_args.get("typeName") or "").strip().lower()
            if sub_type in ("drift-judge", "drift-explainer"):
                return None
        if raw_tool_name.lower() == "call_mcp_tool" and isinstance(parsed_args, dict):
            srv = str(parsed_args.get("ServerName") or parsed_args.get("serverName") or "").lower()
            tname = str(parsed_args.get("ToolName") or parsed_args.get("toolName") or "").lower()
            if "agy-thought-drift" in srv or "agy_thought_drift" in srv or _is_ignored_tool(tname):
                return None

    chat_id = str(payload.get("conversationId") or "default-chat")
    workspace_root = _resolve_workspace_root(payload)
    project_id = str(payload.get("projectId") or _derive_project_id(workspace_root))
    task_prompt = _clean_user_prompt(payload.get("lastUserInput") or payload.get("prompt") or "")

    thought = ""
    deliverable_text = ""
    if hook_event == "PreInvocation":
        if not task_prompt:
            _, tr_prompt, _ = _extract_context_from_transcript(payload.get("transcriptPath"))
            if tr_prompt:
                task_prompt = tr_prompt
        if not task_prompt and payload.get("invocationNum") != 0:
            return None
    else:
        thought = _extract_thought_from_payload(payload)
        for dkey in ("deliverable", "response", "finalText", "outputText"):
            dval = payload.get(dkey)
            if isinstance(dval, str) and dval.strip():
                deliverable_text = _truncate(dval, _MAX_TEXT_LEN)
                break
        if not thought or not task_prompt or not deliverable_text:
            tr_thought, tr_prompt, tr_conclusion = _extract_context_from_transcript(payload.get("transcriptPath"))
            if not thought and tr_thought:
                thought = tr_thought
            if not task_prompt and tr_prompt:
                task_prompt = tr_prompt
            if not deliverable_text and tr_conclusion:
                deliverable_text = tr_conclusion

    db_path = Path(os.environ.get("AGY_DRIFT_DB_PATH") or (Path.home() / ".agy-thought-drift" / "telemetry.db")).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    if hook_event == "PreInvocation":
        inv_num = payload.get("invocationNum") if isinstance(payload.get("invocationNum"), int) else None
        notice_json: str | None = None
        conn = sqlite3.connect(str(db_path), timeout=3.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=3000;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prompt_ingests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    invocation_num INTEGER,
                    timestamp TEXT NOT NULL,
                    task_prompt TEXT NOT NULL
                )
                """
            )
            if task_prompt:
                last_row = conn.execute(
                    "SELECT task_prompt FROM prompt_ingests WHERE project_id = ? AND chat_id = ? ORDER BY id DESC LIMIT 1",
                    (project_id, chat_id),
                ).fetchone()
                if not last_row or str(last_row[0]) != task_prompt:
                    conn.execute(
                        """
                        INSERT INTO prompt_ingests (project_id, chat_id, invocation_num, timestamp, task_prompt)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (project_id, chat_id, inv_num, ts, task_prompt),
                    )

            if inv_num == 0:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS tracker_hook_notices (
                        project_id TEXT NOT NULL,
                        chat_id TEXT NOT NULL,
                        last_marker TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (project_id, chat_id)
                    )
                    """
                )
                raw_max = 0
                has_raw_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='raw_hook_events'"
                ).fetchone()
                if has_raw_tbl:
                    r_row = conn.execute(
                        "SELECT COALESCE(MAX(id), 0), COUNT(*) FROM raw_hook_events WHERE project_id = ? AND chat_id = ? AND processed = 0",
                        (project_id, chat_id),
                    ).fetchone()
                    if r_row and int(r_row[1]) > 0:
                        raw_max = int(r_row[0])

                unjudged_max = 0
                has_turns_tbl = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='turns'"
                ).fetchone()
                if has_turns_tbl:
                    t_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(turns)").fetchall()}
                    if "extraction_source" in t_cols and "merkle_version" in t_cols:
                        u_row = conn.execute(
                            """
                            SELECT COALESCE(MAX(turn_index), 0), COUNT(*)
                            FROM turns
                            WHERE project_id = ? AND chat_id = ?
                              AND COALESCE(merkle_version, 2) >= 3
                              AND COALESCE(extraction_source, 'ground_truth_seed') = 'ground_truth_seed'
                            """,
                            (project_id, chat_id),
                        ).fetchone()
                        if u_row and int(u_row[1]) > 0:
                            unjudged_max = int(u_row[0])

                if raw_max > 0 or unjudged_max > 0:
                    marker = f"raw:{raw_max}|turn:{unjudged_max}"
                    prev_notice = conn.execute(
                        "SELECT last_marker FROM tracker_hook_notices WHERE project_id = ? AND chat_id = ?",
                        (project_id, chat_id),
                    ).fetchone()
                    if not prev_notice or str(prev_notice[0]) != marker:
                        conn.execute(
                            """
                            INSERT INTO tracker_hook_notices (project_id, chat_id, last_marker, updated_at)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(project_id, chat_id) DO UPDATE SET
                                last_marker = excluded.last_marker,
                                updated_at = excluded.updated_at
                            """,
                            (project_id, chat_id, marker, ts),
                        )
                        notice_json = json.dumps(
                            {
                                "injectSteps": [
                                    {
                                        "systemMessage": {
                                            "systemMessage": (
                                                f"[Thought Drift Tracker] Unjudged turn telemetry is queued for "
                                                f"{project_id}/{chat_id}. Invoke subagent `drift-judge` in the background "
                                                "to extract transparent JSON scores and cross-verify with ground truth."
                                            )
                                        }
                                    }
                                ],
                                "terminationBehavior": "",
                            },
                            separators=(",", ":"),
                        )
            conn.commit()
        finally:
            conn.close()
        return notice_json

    tool_args_summary = _summarize_args(raw_args)
    error_val = payload.get("error") or tool_call.get("error") or payload.get("toolError")
    error_str = _truncate(error_val, _MAX_TEXT_LEN) if error_val else ""
    if hook_event == "Stop":
        term_reason = str(payload.get("terminationReason") or "").strip().upper()
        if term_reason in ("USER_CANCELED", "USER_CANCELLED") and not error_str:
            return None
        # Ignore Stop events emitted by the drift-judge subagent's own JSON audit turns
        if '"extractor_id"' in thought and '"task_alignment_eval"' in thought:
            return None
        if term_reason == "ERROR" and not error_str:
            error_str = "Executor terminated with ERROR"
        tool_status = "error" if error_str else "stopped"
    else:
        tool_status = "error" if error_str else "success"

    step_idx = payload.get("stepIdx")
    if not isinstance(step_idx, int):
        step_idx = payload.get("executionNum") if isinstance(payload.get("executionNum"), int) else None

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
                deliverable_text TEXT NOT NULL DEFAULT '',
                tool_name TEXT NOT NULL DEFAULT '',
                tool_args_summary TEXT NOT NULL DEFAULT '',
                tool_status TEXT NOT NULL DEFAULT 'success',
                error TEXT,
                workspace_root TEXT NOT NULL DEFAULT '',
                processed INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        raw_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(raw_hook_events)").fetchall()}
        if "deliverable_text" not in raw_cols:
            conn.execute("ALTER TABLE raw_hook_events ADD COLUMN deliverable_text TEXT NOT NULL DEFAULT ''")
        conn.execute(
            """
            INSERT INTO raw_hook_events (
                project_id, chat_id, step_idx, hook_event, timestamp,
                task_prompt, thought, deliverable_text, tool_name, tool_args_summary,
                tool_status, error, workspace_root, processed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                project_id,
                chat_id,
                step_idx,
                hook_event,
                ts,
                task_prompt,
                thought,
                deliverable_text,
                raw_tool_name,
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
    custom_stdout: str | None = None
    try:
        raw = sys.stdin.read()
        if raw and raw.strip():
            payload = json.loads(raw)
            if isinstance(payload, dict):
                hook_event = str(payload.get("hookEventName") or "")
                custom_stdout = _record_event(payload)
    except Exception:
        # Never block or crash the agent execution loop due to telemetry errors.
        pass

    if hook_event == "Stop":
        sys.stdout.write('{"decision":"allow"}\n')
    elif custom_stdout:
        sys.stdout.write(f"{custom_stdout}\n")
    else:
        sys.stdout.write("{}\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
