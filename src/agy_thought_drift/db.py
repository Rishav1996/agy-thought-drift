"""SQLite persistence with SHA-256 Merkle hash-chaining and hook event staging.

Implements append-only immutable session logging (Saigal, May 2026) and
Merkle-chained turn memory + multiplicative feedback tracking (Nautilus Compass,
arXiv:2605.09863).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import unquote, urlparse

from .alignment_drift import ALIGNMENT_FEATURE_NAMES
from .common import (
    DEFAULT_DATA_DIR,
    derive_contextual_chat_name,
    derive_project_id,
    format_project_display_name,
    is_raw_chat_id_like,
    normalize_workspace_arg,
    utf8_clean,
)
from .extractors import ALL_FEATURE_NAMES
from .prompt_drift import PROMPT_FEATURE_NAMES

DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "telemetry.db"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


_normalize_workspace_arg = normalize_workspace_arg
_utf8_clean = utf8_clean


def compute_turn_merkle_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    """Compute SHA-256 Merkle link over previous hash and canonical turn payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(f"{prev_hash}|{canonical}".encode("utf-8", errors="replace")).hexdigest()


class TelemetryStore:
    """Thread-safe WAL SQLite store for 34D telemetry, baselines, and change points."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = db_path or os.environ.get("AGY_DRIFT_DB_PATH") or DEFAULT_DB_PATH
        self.db_path = Path(raw_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    task_prompt TEXT NOT NULL DEFAULT '',
                    thought_text TEXT NOT NULL DEFAULT '',
                    tool_events_json TEXT NOT NULL DEFAULT '[]',
                    z_ling_json TEXT NOT NULL,
                    z_act_json TEXT NOT NULL,
                    persona_dims_json TEXT NOT NULL DEFAULT '{}',
                    unified_drift_score REAL NOT NULL,
                    ema_drift_score REAL NOT NULL,
                    linguistic_drift REAL NOT NULL,
                    structural_action_drift REAL NOT NULL,
                    cross_modal_discordance REAL NOT NULL,
                    anchor_drift_score REAL NOT NULL DEFAULT 0.0,
                    cross_chat_cka REAL,
                    top_signals_json TEXT NOT NULL DEFAULT '[]',
                    all_signals_json TEXT NOT NULL DEFAULT '[]',
                    math_breakdown_json TEXT NOT NULL DEFAULT '{}',
                    corrective_guidance TEXT NOT NULL DEFAULT '',
                    accepted_for_baseline INTEGER NOT NULL DEFAULT 1,
                    feedback_label TEXT,
                    prev_hash TEXT NOT NULL,
                    merkle_hash TEXT NOT NULL,
                    UNIQUE(project_id, chat_id, turn_index)
                );

                CREATE INDEX IF NOT EXISTS idx_turns_proj_chat
                    ON turns(project_id, chat_id, turn_index);
                CREATE INDEX IF NOT EXISTS idx_turns_proj_accepted
                    ON turns(project_id, accepted_for_baseline);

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
                );

                CREATE INDEX IF NOT EXISTS idx_raw_hook_pending
                    ON raw_hook_events(processed, project_id, chat_id, id);

                CREATE TABLE IF NOT EXISTS project_baselines (
                    project_id TEXT PRIMARY KEY,
                    n_samples INTEGER NOT NULL,
                    mu_ling_json TEXT NOT NULL,
                    mu_act_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS signal_weights (
                    project_id TEXT NOT NULL,
                    feature_name TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    tp_count INTEGER NOT NULL DEFAULT 0,
                    fp_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, feature_name)
                );

                CREATE TABLE IF NOT EXISTS changepoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    turn_tau INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    severity_score REAL NOT NULL,
                    pre_mean_drift REAL NOT NULL,
                    post_mean_drift REAL NOT NULL,
                    drift_delta REAL NOT NULL,
                    top_shift_signals_json TEXT NOT NULL DEFAULT '[]',
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_cp_proj_chat
                    ON changepoints(project_id, chat_id, turn_tau);

                CREATE TABLE IF NOT EXISTS prompt_ingests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    invocation_num INTEGER,
                    timestamp TEXT NOT NULL,
                    task_prompt TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_prompt_ingests_proj_chat
                    ON prompt_ingests(project_id, chat_id, id DESC);

                CREATE TABLE IF NOT EXISTS guardrail_checks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    request_key TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    check_number INTEGER NOT NULL,
                    score REAL NOT NULL DEFAULT 0.0,
                    origin_divergence REAL NOT NULL DEFAULT 0.0,
                    prior_divergence REAL NOT NULL DEFAULT 0.0,
                    concern_raised INTEGER NOT NULL DEFAULT 0,
                    concern_summary TEXT NOT NULL DEFAULT '',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    UNIQUE(project_id, chat_id, request_key, stage)
                );

                CREATE INDEX IF NOT EXISTS idx_guardrail_proj_chat_req
                    ON guardrail_checks(project_id, chat_id, request_key, check_number);

                CREATE TABLE IF NOT EXISTS stream_baselines (
                    project_id TEXT NOT NULL,
                    stream_kind TEXT NOT NULL,
                    n_samples INTEGER NOT NULL,
                    mu_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, stream_kind)
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    top_signals_json TEXT NOT NULL DEFAULT '[]',
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_metadata (
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    chat_name TEXT NOT NULL DEFAULT '',
                    chat_goal_summary TEXT NOT NULL DEFAULT '',
                    chat_initial_goal TEXT NOT NULL DEFAULT '',
                    name_source TEXT NOT NULL DEFAULT 'derived',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, chat_id)
                );

                CREATE TABLE IF NOT EXISTS project_metadata (
                    project_id TEXT PRIMARY KEY,
                    project_name TEXT NOT NULL DEFAULT '',
                    project_root_goal TEXT NOT NULL DEFAULT '',
                    root_goal_source TEXT NOT NULL DEFAULT 'derived',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_story_reports (
                    project_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    analysis_fingerprint TEXT NOT NULL,
                    schema_version TEXT NOT NULL DEFAULT '4.0',
                    story_json TEXT NOT NULL,
                    guardrail_audit_json TEXT NOT NULL DEFAULT '{}',
                    extractor_id TEXT NOT NULL DEFAULT 'subagent:drift-judge',
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (project_id, chat_id)
                );
                """
            )
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(turns)").fetchall()}
            if "all_signals_json" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN all_signals_json TEXT NOT NULL DEFAULT '[]'")
            if "math_breakdown_json" not in cols:
                conn.execute("ALTER TABLE turns ADD COLUMN math_breakdown_json TEXT NOT NULL DEFAULT '{}'")
            v3_turn_cols = (
                ("deliverable_text", "TEXT NOT NULL DEFAULT ''"),
                ("z_prompt_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("z_align_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("prompt_stat_score", "REAL NOT NULL DEFAULT 0.0"),
                ("prompt_drift_score", "REAL NOT NULL DEFAULT 0.0"),
                ("prompt_ema_score", "REAL NOT NULL DEFAULT 0.0"),
                ("prompt_shift_type", "TEXT NOT NULL DEFAULT 'aligned_continuation'"),
                ("align_stat_score", "REAL NOT NULL DEFAULT 0.0"),
                ("align_drift_score", "REAL NOT NULL DEFAULT 0.0"),
                ("align_ema_score", "REAL NOT NULL DEFAULT 0.0"),
                ("prompt_math_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("align_math_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("llm_eval_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("merkle_version", "INTEGER NOT NULL DEFAULT 2"),
                ("extraction_source", "TEXT NOT NULL DEFAULT 'ground_truth_seed'"),
                ("judge_trace_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("ground_truth_json", "TEXT NOT NULL DEFAULT '{}'"),
            )
            for col_name, col_def in v3_turn_cols:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE turns ADD COLUMN {col_name} {col_def}")
            raw_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(raw_hook_events)").fetchall()}
            if "deliverable_text" not in raw_cols:
                conn.execute("ALTER TABLE raw_hook_events ADD COLUMN deliverable_text TEXT NOT NULL DEFAULT ''")
            if "chat_title" not in raw_cols:
                conn.execute("ALTER TABLE raw_hook_events ADD COLUMN chat_title TEXT NOT NULL DEFAULT ''")
            cp_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(changepoints)").fetchall()}
            if "drift_kind" not in cp_cols:
                conn.execute("ALTER TABLE changepoints ADD COLUMN drift_kind TEXT NOT NULL DEFAULT 'thought'")
            if "calcification_index" in cols:
                try:
                    conn.execute("ALTER TABLE turns DROP COLUMN calcification_index")
                except sqlite3.OperationalError:
                    pass

    def get_latest_prompt_ingest(self, project_id: str, chat_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, project_id, chat_id, invocation_num, timestamp, task_prompt
                FROM prompt_ingests
                WHERE project_id = ? AND chat_id = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (project_id, chat_id),
            ).fetchone()
        return dict(row) if row else None

    def append_raw_hook_event(self, event: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO raw_hook_events (
                    project_id, chat_id, step_idx, hook_event, timestamp,
                    task_prompt, thought, deliverable_text, tool_name, tool_args_summary,
                    tool_status, error, workspace_root, processed
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    _utf8_clean(event.get("project_id") or "default-project"),
                    _utf8_clean(event.get("chat_id") or "default-chat"),
                    event.get("step_idx"),
                    _utf8_clean(event.get("hook_event") or "PostToolUse"),
                    _utf8_clean(event.get("timestamp") or utc_now_iso()),
                    _utf8_clean(event.get("task_prompt") or ""),
                    _utf8_clean(event.get("thought") or ""),
                    _utf8_clean(event.get("deliverable_text") or ""),
                    _utf8_clean(event.get("tool_name") or ""),
                    _utf8_clean(event.get("tool_args_summary") or ""),
                    _utf8_clean(event.get("tool_status") or "success"),
                    _utf8_clean(event["error"]) if event.get("error") is not None else None,
                    _utf8_clean(event.get("workspace_root") or ""),
                ),
            )
            return int(cur.lastrowid or 0)

    def pop_raw_hook_events(
        self,
        project_id: str | None = None,
        chat_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch unprocessed hook events atomically under BEGIN IMMEDIATE and prune stale processed rows."""
        clauses = ["processed = 0"]
        params: list[Any] = []
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        if chat_id:
            clauses.append("chat_id = ?")
            params.append(chat_id)
        where = " AND ".join(clauses)

        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("BEGIN IMMEDIATE;")
            rows = conn.execute(
                f"SELECT * FROM raw_hook_events WHERE {where} ORDER BY id ASC",
                params,
            ).fetchall()
            if not rows:
                conn.execute("COMMIT;")
                return []
            ids = [int(r["id"]) for r in rows]
            for start in range(0, len(ids), 400):
                batch_ids = ids[start : start + 400]
                placeholders = ",".join("?" for _ in batch_ids)
                conn.execute(
                    f"UPDATE raw_hook_events SET processed = 1 WHERE id IN ({placeholders})",
                    batch_ids,
                )
            max_id = ids[-1]
            if max_id > 600:
                conn.execute(
                    "DELETE FROM raw_hook_events WHERE processed = 1 AND id <= ?",
                    (max_id - 500,),
                )
            conn.execute("COMMIT;")
            return [dict(r) for r in rows]
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def get_last_turn_info(self, project_id: str, chat_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT turn_index, ema_drift_score, merkle_hash
                FROM turns
                WHERE project_id = ? AND chat_id = ?
                ORDER BY turn_index DESC
                LIMIT 1
                """,
                (project_id, chat_id),
            ).fetchone()
            return dict(row) if row else None

    def insert_turn(self, row_data: dict[str, Any]) -> str:
        """Append a turn atomically with Merkle hash-chaining and return the new merkle_hash."""
        project_id = _utf8_clean(row_data["project_id"])
        chat_id = _utf8_clean(row_data["chat_id"])
        clean_prompt = _utf8_clean(row_data.get("task_prompt", ""))
        clean_thought = _utf8_clean(row_data.get("thought_text", ""))
        clean_ts = _utf8_clean(row_data["timestamp"])
        clean_guidance = _utf8_clean(row_data.get("corrective_guidance", ""))
        requested_idx = row_data.get("turn_index")
        auto_idx = bool(row_data.get("auto_turn_index", False)) or requested_idx is None

        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("BEGIN IMMEDIATE;")
            last = conn.execute(
                """
                SELECT turn_index, ema_drift_score, merkle_hash
                FROM turns
                WHERE project_id = ? AND chat_id = ?
                ORDER BY turn_index DESC
                LIMIT 1
                """,
                (project_id, chat_id),
            ).fetchone()
            prev_hash = str(last["merkle_hash"]) if last else "GENESIS"
            if auto_idx:
                turn_index = (int(last["turn_index"]) + 1) if last else 1
            else:
                turn_index = int(requested_idx)
                # Guard against concurrent auto-increment collisions if turn_index already exists
                if last and turn_index <= int(last["turn_index"]):
                    existing = conn.execute(
                        "SELECT 1 FROM turns WHERE project_id = ? AND chat_id = ? AND turn_index = ?",
                        (project_id, chat_id, turn_index),
                    ).fetchone()
                    if existing:
                        turn_index = int(last["turn_index"]) + 1
            row_data["turn_index"] = turn_index

            z_prompt_vals = [round(float(x), 6) for x in (row_data.get("z_prompt") or [])]
            z_align_vals = [round(float(x), 6) for x in (row_data.get("z_align") or [])]
            merkle_version = int(row_data.get("merkle_version", 3))
            prompt_stat = float(row_data.get("prompt_stat_score", row_data.get("prompt_drift_score", 0.0)))
            align_stat = float(row_data.get("align_stat_score", row_data.get("align_drift_score", 0.0)))

            if merkle_version >= 3:
                merkle_payload: dict[str, Any] = {
                    "merkle_version": 3,
                    "project_id": project_id,
                    "chat_id": chat_id,
                    "turn_index": turn_index,
                    "timestamp": clean_ts,
                    "task_prompt": clean_prompt,
                    "thought_text": clean_thought,
                    "z_ling": [round(float(x), 6) for x in row_data["z_ling"]],
                    "z_act": [round(float(x), 6) for x in row_data["z_act"]],
                    "z_prompt": z_prompt_vals,
                    "z_align": z_align_vals,
                    "unified_drift_score": round(float(row_data["unified_drift_score"]), 6),
                    "prompt_stat_score": round(prompt_stat, 6),
                    "align_stat_score": round(align_stat, 6),
                }
            else:
                merkle_payload = {
                    "project_id": project_id,
                    "chat_id": chat_id,
                    "turn_index": turn_index,
                    "timestamp": clean_ts,
                    "task_prompt": clean_prompt,
                    "thought_text": clean_thought,
                    "z_ling": [round(float(x), 6) for x in row_data["z_ling"]],
                    "z_act": [round(float(x), 6) for x in row_data["z_act"]],
                    "unified_drift_score": round(float(row_data["unified_drift_score"]), 6),
                }
            merkle_hash = compute_turn_merkle_hash(prev_hash, merkle_payload)

            tool_events_s = _utf8_clean(json.dumps(row_data.get("tool_events", []), ensure_ascii=False))
            top_sigs_s = _utf8_clean(json.dumps(row_data.get("top_signals", []), ensure_ascii=False))
            all_sigs_s = _utf8_clean(json.dumps(row_data.get("all_signals", []), ensure_ascii=False))
            math_bd_s = _utf8_clean(json.dumps(row_data.get("math_breakdown", {}), ensure_ascii=False))
            clean_deliverable = _utf8_clean(row_data.get("deliverable_text", ""))
            prompt_math_s = _utf8_clean(json.dumps(row_data.get("prompt_math", {}), ensure_ascii=False))
            align_math_s = _utf8_clean(json.dumps(row_data.get("align_math", {}), ensure_ascii=False))
            llm_eval_s = _utf8_clean(json.dumps(row_data.get("llm_eval", {}), ensure_ascii=False))
            extraction_src_s = _utf8_clean(row_data.get("extraction_source") or "ground_truth_seed")
            judge_trace_s = _utf8_clean(json.dumps(row_data.get("judge_trace", {}), ensure_ascii=False))
            ground_truth_s = _utf8_clean(json.dumps(row_data.get("ground_truth", {}), ensure_ascii=False))

            conn.execute(
                """
                INSERT INTO turns (
                    project_id, chat_id, turn_index, timestamp, task_prompt, thought_text,
                    deliverable_text, tool_events_json, z_ling_json, z_act_json, persona_dims_json,
                    unified_drift_score, ema_drift_score, linguistic_drift,
                    structural_action_drift, cross_modal_discordance,
                    anchor_drift_score, cross_chat_cka, top_signals_json,
                    all_signals_json, math_breakdown_json, corrective_guidance,
                    accepted_for_baseline, feedback_label,
                    z_prompt_json, z_align_json, prompt_stat_score, prompt_drift_score,
                    prompt_ema_score, prompt_shift_type,
                    align_stat_score, align_drift_score, align_ema_score,
                    prompt_math_json, align_math_json, llm_eval_json, merkle_version,
                    extraction_source, judge_trace_json, ground_truth_json,
                    prev_hash, merkle_hash
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?
                )
                """,
                (
                    project_id,
                    chat_id,
                    turn_index,
                    clean_ts,
                    clean_prompt,
                    clean_thought,
                    clean_deliverable,
                    tool_events_s,
                    json.dumps([round(float(x), 6) for x in row_data["z_ling"]]),
                    json.dumps([round(float(x), 6) for x in row_data["z_act"]]),
                    json.dumps(row_data.get("persona_dims", {})),
                    float(row_data["unified_drift_score"]),
                    float(row_data["ema_drift_score"]),
                    float(row_data["linguistic_drift"]),
                    float(row_data["structural_action_drift"]),
                    float(row_data["cross_modal_discordance"]),
                    float(row_data.get("anchor_drift_score", 0.0)),
                    row_data.get("cross_chat_cka"),
                    top_sigs_s,
                    all_sigs_s,
                    math_bd_s,
                    clean_guidance,
                    1 if row_data.get("accepted_for_baseline", True) else 0,
                    row_data.get("feedback_label"),
                    json.dumps(z_prompt_vals),
                    json.dumps(z_align_vals),
                    prompt_stat,
                    float(row_data.get("prompt_drift_score", prompt_stat)),
                    float(row_data.get("prompt_ema_score", prompt_stat)),
                    _utf8_clean(row_data.get("prompt_shift_type", "aligned_continuation")),
                    align_stat,
                    float(row_data.get("align_drift_score", align_stat)),
                    float(row_data.get("align_ema_score", align_stat)),
                    prompt_math_s,
                    align_math_s,
                    llm_eval_s,
                    merkle_version,
                    extraction_src_s,
                    judge_trace_s,
                    ground_truth_s,
                    prev_hash,
                    merkle_hash,
                ),
            )
            conn.execute("COMMIT;")
            return merkle_hash
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def get_chat_turns(self, project_id: str, chat_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM turns
                WHERE project_id = ? AND chat_id = ?
                ORDER BY turn_index ASC
                """,
                (project_id, chat_id),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item.pop("calcification_index", None)
            item["tool_events"] = json.loads(item["tool_events_json"])
            item["z_ling"] = json.loads(item["z_ling_json"])
            item["z_act"] = json.loads(item["z_act_json"])
            item["persona_dims"] = json.loads(item["persona_dims_json"])
            item["top_signals"] = json.loads(item["top_signals_json"])
            item["all_signals"] = json.loads(item.get("all_signals_json") or "[]")
            item["math_breakdown"] = json.loads(item.get("math_breakdown_json") or "{}")
            item["z_prompt"] = json.loads(item.get("z_prompt_json") or "[]")
            item["z_align"] = json.loads(item.get("z_align_json") or "[]")
            item["prompt_math"] = json.loads(item.get("prompt_math_json") or "{}")
            item["align_math"] = json.loads(item.get("align_math_json") or "{}")
            item["llm_eval"] = json.loads(item.get("llm_eval_json") or "{}")
            item["extraction_source"] = str(item.get("extraction_source") or "ground_truth_seed")
            item["judge_trace"] = json.loads(item.get("judge_trace_json") or "{}")
            item["ground_truth"] = json.loads(item.get("ground_truth_json") or "{}")
            item["merkle_version"] = int(item.get("merkle_version") or 2)
            item["accepted_for_baseline"] = bool(item["accepted_for_baseline"])
            out.append(item)
        return out

    def get_accepted_stream_vectors(
        self,
        project_id: str,
        stream_kind: str,
        exclude_chat_id: str | None = None,
    ) -> list[list[float]]:
        """Return accepted baseline vectors for `'prompt'` (16D) or `'alignment'` (14D)."""
        col = "z_prompt_json" if stream_kind == "prompt" else "z_align_json"
        expected_len = 16 if stream_kind == "prompt" else 14
        with self._connect() as conn:
            if exclude_chat_id:
                rows = conn.execute(
                    f"SELECT {col} FROM turns WHERE project_id = ? AND accepted_for_baseline = 1 AND chat_id != ? ORDER BY id ASC",
                    (project_id, exclude_chat_id),
                ).fetchall()
                if not rows:
                    rows = conn.execute(
                        f"SELECT {col} FROM turns WHERE project_id = ? AND accepted_for_baseline = 1 ORDER BY id ASC",
                        (project_id,),
                    ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT {col} FROM turns WHERE project_id = ? AND accepted_for_baseline = 1 ORDER BY id ASC",
                    (project_id,),
                ).fetchall()
        vecs: list[list[float]] = []
        for r in rows:
            try:
                parsed = json.loads(r[col] or "[]")
            except Exception:
                continue
            if isinstance(parsed, list) and len(parsed) == expected_len:
                vecs.append(parsed)
        return vecs

    def save_stream_baseline_summary(
        self,
        project_id: str,
        stream_kind: str,
        n_samples: int,
        mu: list[float],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO stream_baselines (project_id, stream_kind, n_samples, mu_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(project_id, stream_kind) DO UPDATE SET
                    n_samples = excluded.n_samples,
                    mu_json = excluded.mu_json,
                    updated_at = excluded.updated_at
                """,
                (project_id, stream_kind, int(n_samples), json.dumps(mu), utc_now_iso()),
            )

    def save_llm_eval_for_turn(
        self,
        project_id: str,
        chat_id: str,
        turn_index: int,
        llm_eval_dict: dict[str, Any],
        prompt_drift_score: float,
        align_drift_score: float,
        prompt_math: dict[str, Any] | None = None,
        align_math: dict[str, Any] | None = None,
    ) -> None:
        """Persist Tier-2 LLM Judge evaluation and fused scores without mutating immutable Merkle columns."""
        with self._connect() as conn:
            if prompt_math is not None and align_math is not None:
                conn.execute(
                    """
                    UPDATE turns
                    SET llm_eval_json = ?, prompt_drift_score = ?, align_drift_score = ?,
                        prompt_math_json = ?, align_math_json = ?
                    WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                    """,
                    (
                        _utf8_clean(json.dumps(llm_eval_dict, ensure_ascii=False)),
                        float(prompt_drift_score),
                        float(align_drift_score),
                        _utf8_clean(json.dumps(prompt_math, ensure_ascii=False)),
                        _utf8_clean(json.dumps(align_math, ensure_ascii=False)),
                        project_id,
                        chat_id,
                        int(turn_index),
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE turns
                    SET llm_eval_json = ?, prompt_drift_score = ?, align_drift_score = ?
                    WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                    """,
                    (
                        _utf8_clean(json.dumps(llm_eval_dict, ensure_ascii=False)),
                        float(prompt_drift_score),
                        float(align_drift_score),
                        project_id,
                        chat_id,
                        int(turn_index),
                    ),
                )

    def get_accepted_baseline_vectors(
        self,
        project_id: str,
        exclude_chat_id: str | None = None,
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Return `(z_ling_rows, z_act_rows)` for accepted turns in `project_id`."""
        with self._connect() as conn:
            if exclude_chat_id:
                rows = conn.execute(
                    """
                    SELECT z_ling_json, z_act_json FROM turns
                    WHERE project_id = ? AND accepted_for_baseline = 1 AND chat_id != ?
                    ORDER BY id ASC
                    """,
                    (project_id, exclude_chat_id),
                ).fetchall()
                if not rows:
                    rows = conn.execute(
                        """
                        SELECT z_ling_json, z_act_json FROM turns
                        WHERE project_id = ? AND accepted_for_baseline = 1
                        ORDER BY id ASC
                        """,
                        (project_id,),
                    ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT z_ling_json, z_act_json FROM turns
                    WHERE project_id = ? AND accepted_for_baseline = 1
                    ORDER BY id ASC
                    """,
                    (project_id,),
                ).fetchall()
        ling = [json.loads(r["z_ling_json"]) for r in rows]
        act = [json.loads(r["z_act_json"]) for r in rows]
        return ling, act

    def get_prior_chat_trajectories(
        self,
        project_id: str,
        exclude_chat_id: str,
        limit_chats: int = 8,
    ) -> dict[str, list[list[float]]]:
        """Return 34D trajectories for prior accepted chats in the same project."""
        with self._connect() as conn:
            chat_rows = conn.execute(
                """
                SELECT DISTINCT chat_id FROM turns
                WHERE project_id = ? AND chat_id != ? AND accepted_for_baseline = 1
                ORDER BY id DESC
                LIMIT ?
                """,
                (project_id, exclude_chat_id, limit_chats),
            ).fetchall()
            trajectories: dict[str, list[list[float]]] = {}
            for cr in chat_rows:
                cid = str(cr["chat_id"])
                turns = conn.execute(
                    """
                    SELECT z_ling_json, z_act_json FROM turns
                    WHERE project_id = ? AND chat_id = ? AND accepted_for_baseline = 1
                    ORDER BY turn_index ASC
                    """,
                    (project_id, cid),
                ).fetchall()
                trajectories[cid] = [
                    json.loads(t["z_ling_json"]) + json.loads(t["z_act_json"])
                    for t in turns
                ]
        return trajectories

    def save_baseline_summary(
        self,
        project_id: str,
        n_samples: int,
        mu_ling: list[float],
        mu_act: list[float],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO project_baselines (project_id, n_samples, mu_ling_json, mu_act_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    n_samples = excluded.n_samples,
                    mu_ling_json = excluded.mu_ling_json,
                    mu_act_json = excluded.mu_act_json,
                    updated_at = excluded.updated_at
                """,
                (project_id, int(n_samples), json.dumps(mu_ling), json.dumps(mu_act), utc_now_iso()),
            )

    def get_signal_weights(self, project_id: str) -> dict[str, float]:
        all_names = ALL_FEATURE_NAMES + PROMPT_FEATURE_NAMES + ALIGNMENT_FEATURE_NAMES
        weights = {name: 1.0 for name in all_names}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT feature_name, weight FROM signal_weights WHERE project_id = ?",
                (project_id,),
            ).fetchall()
        for r in rows:
            fname = str(r["feature_name"])
            if fname in weights:
                weights[fname] = float(r["weight"])
        return weights

    def update_signal_weights(
        self,
        project_id: str,
        feature_names: list[str],
        label: str,
        factor: float | None = None,
        undo_prev_label: str | None = None,
    ) -> dict[str, float]:
        """Apply Nautilus Compass multiplicative signal reweighting (`tp` boosts, `fp` decays)."""
        norm_label = label.strip().lower()
        prev_norm = (undo_prev_label or "").strip().lower()
        if factor is None:
            if norm_label == "fp":
                factor = 0.72
            elif norm_label == "tp":
                factor = 1.25
            else:
                factor = 1.0

        undo_factor = 1.0
        tp_undo = 0
        fp_undo = 0
        if prev_norm == "fp" and norm_label != "fp":
            undo_factor = 1.0 / 0.72
            fp_undo = 1
        elif prev_norm == "tp" and norm_label != "tp":
            undo_factor = 1.0 / 1.25
            tp_undo = 1

        current = self.get_signal_weights(project_id)
        updated: dict[str, float] = {}
        now = utc_now_iso()
        with self._connect() as conn:
            for fname in feature_names:
                if fname not in current:
                    continue
                restored = current[fname] * undo_factor
                new_w = max(0.25, min(4.0, restored * factor))
                updated[fname] = round(new_w, 4)
                tp_inc = 1 if norm_label == "tp" else 0
                fp_inc = 1 if norm_label == "fp" else 0
                conn.execute(
                    """
                    INSERT INTO signal_weights (project_id, feature_name, weight, tp_count, fp_count, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(project_id, feature_name) DO UPDATE SET
                        weight = excluded.weight,
                        tp_count = MAX(0, signal_weights.tp_count - ? + excluded.tp_count),
                        fp_count = MAX(0, signal_weights.fp_count - ? + excluded.fp_count),
                        updated_at = excluded.updated_at
                    """,
                    (project_id, fname, new_w, tp_inc, fp_inc, now, tp_undo, fp_undo),
                )
        return updated

    def record_feedback(
        self,
        project_id: str,
        chat_id: str,
        turn_index: int,
        label: str,
        note: str = "",
    ) -> tuple[bool, dict[str, float]]:
        """Record user feedback, override baseline acceptance, and reweight top signals."""
        norm_label = label.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT top_signals_json, accepted_for_baseline, feedback_label FROM turns
                WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                """,
                (project_id, chat_id, turn_index),
            ).fetchone()
            if not row:
                raise ValueError(f"Turn {turn_index} not found for {project_id}/{chat_id}")

            canon = {"reject": "tp", "accept": "fp", "tp": "tp", "fp": "fp"}
            raw_prev = str(row["feedback_label"] or "").strip().lower()
            prev_label = canon.get(raw_prev, raw_prev)
            weight_label = canon.get(norm_label, norm_label)
            already_applied = prev_label == weight_label
            top_signals = json.loads(row["top_signals_json"])
            signal_names = [s["feature_name"] for s in top_signals if isinstance(s, dict) and "feature_name" in s]

            if norm_label in ("tp", "reject"):
                accepted = False
                conn.execute(
                    """
                    UPDATE turns
                    SET accepted_for_baseline = 0, feedback_label = ?,
                        all_signals_json = '[]', math_breakdown_json = '{}'
                    WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                    """,
                    (norm_label, project_id, chat_id, turn_index),
                )
            elif norm_label in ("fp", "accept"):
                accepted = True
                conn.execute(
                    """
                    UPDATE turns
                    SET accepted_for_baseline = 1, feedback_label = ?,
                        all_signals_json = '[]', math_breakdown_json = '{}'
                    WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                    """,
                    (norm_label, project_id, chat_id, turn_index),
                )
            else:
                accepted = bool(row["accepted_for_baseline"])
                conn.execute(
                    """
                    UPDATE turns
                    SET accepted_for_baseline = ?, feedback_label = ?,
                        all_signals_json = '[]', math_breakdown_json = '{}'
                    WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                    """,
                    (1 if accepted else 0, norm_label, project_id, chat_id, turn_index),
                )
            conn.execute(
                """
                INSERT INTO feedback (project_id, chat_id, turn_index, label, top_signals_json, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, chat_id, turn_index, norm_label, json.dumps(signal_names), note, utc_now_iso()),
            )

        if already_applied:
            # Idempotent: repeated clicks of the same verdict must not compound signal weights
            current = self.get_signal_weights(project_id)
            return accepted, {n: round(current[n], 4) for n in signal_names if n in current}
        undo_prev = prev_label if prev_label in ("tp", "fp") else None
        updated_weights = self.update_signal_weights(
            project_id, signal_names, weight_label, undo_prev_label=undo_prev
        )
        return accepted, updated_weights

    def save_changepoints(
        self,
        project_id: str,
        chat_id: str,
        source: str,
        segments: list[dict[str, Any]],
        drift_kind: str = "thought",
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM changepoints WHERE project_id = ? AND chat_id = ? AND source = ? AND drift_kind = ?",
                (project_id, chat_id, source, drift_kind),
            )
            for seg in segments:
                conn.execute(
                    """
                    INSERT INTO changepoints (
                        project_id, chat_id, turn_tau, source, drift_kind, severity, severity_score,
                        pre_mean_drift, post_mean_drift, drift_delta, top_shift_signals_json,
                        summary, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project_id,
                        chat_id,
                        int(seg["turn_tau"]),
                        source,
                        drift_kind,
                        str(seg["severity"]),
                        float(seg["severity_score"]),
                        float(seg["pre_mean_drift"]),
                        float(seg["post_mean_drift"]),
                        float(seg["drift_delta"]),
                        json.dumps(seg.get("top_shift_signals", [])),
                        str(seg.get("summary", "")),
                        now,
                    ),
                )

    def get_project_changepoints(
        self,
        project_id: str,
        limit: int = 20,
        chat_id: str | None = None,
        drift_kind: str | None = "thought",
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            clauses = ["project_id = ?", "source NOT LIKE 'bocpd%'"]
            params: list[Any] = [project_id]
            if chat_id:
                clauses.append("chat_id = ?")
                params.append(chat_id)
            if drift_kind is not None:
                clauses.append("COALESCE(drift_kind, 'thought') = ?")
                params.append(drift_kind)
            params.append(limit)
            rows = conn.execute(
                f"SELECT * FROM changepoints WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["top_shift_signals"] = json.loads(item["top_shift_signals_json"])
            out.append(item)
        return out

    def verify_merkle_chain(self, project_id: str, chat_id: str) -> bool:
        """Verify SHA-256 Merkle chain integrity across all turns of a chat (supports v2 and v3 rows)."""
        turns = self.get_chat_turns(project_id, chat_id)
        if not turns:
            return True
        expected_prev = "GENESIS"
        for t in turns:
            if t["prev_hash"] != expected_prev:
                return False
            m_ver = int(t.get("merkle_version") or 2)
            if m_ver >= 3:
                payload: dict[str, Any] = {
                    "merkle_version": 3,
                    "project_id": t["project_id"],
                    "chat_id": t["chat_id"],
                    "turn_index": int(t["turn_index"]),
                    "timestamp": t["timestamp"],
                    "task_prompt": t["task_prompt"],
                    "thought_text": t["thought_text"],
                    "z_ling": [round(float(x), 6) for x in t["z_ling"]],
                    "z_act": [round(float(x), 6) for x in t["z_act"]],
                    "z_prompt": [round(float(x), 6) for x in (t.get("z_prompt") or [])],
                    "z_align": [round(float(x), 6) for x in (t.get("z_align") or [])],
                    "unified_drift_score": round(float(t["unified_drift_score"]), 6),
                    "prompt_stat_score": round(float(t.get("prompt_stat_score", 0.0)), 6),
                    "align_stat_score": round(float(t.get("align_stat_score", 0.0)), 6),
                }
            else:
                payload = {
                    "project_id": t["project_id"],
                    "chat_id": t["chat_id"],
                    "turn_index": int(t["turn_index"]),
                    "timestamp": t["timestamp"],
                    "task_prompt": t["task_prompt"],
                    "thought_text": t["thought_text"],
                    "z_ling": [round(float(x), 6) for x in t["z_ling"]],
                    "z_act": [round(float(x), 6) for x in t["z_act"]],
                    "unified_drift_score": round(float(t["unified_drift_score"]), 6),
                }
            expected_hash = compute_turn_merkle_hash(expected_prev, payload)
            if t["merkle_hash"] != expected_hash:
                return False
            expected_prev = expected_hash
        return True

    def list_projects_and_chats(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT turns.project_id, turns.chat_id, COUNT(*) AS turn_count,
                       MAX(turns.timestamp) AS last_timestamp,
                       MAX(turns.unified_drift_score) AS peak_drift,
                       COALESCE(cm.chat_name, '') AS chat_name,
                       COALESCE(cm.chat_goal_summary, '') AS chat_goal_summary,
                       COALESCE(cm.chat_initial_goal, '') AS chat_initial_goal,
                       COALESCE(cm.name_source, '') AS name_source,
                       (SELECT t1.task_prompt FROM turns t1
                        WHERE t1.project_id = turns.project_id
                          AND t1.chat_id = turns.chat_id
                          AND TRIM(COALESCE(t1.task_prompt, '')) != ''
                        ORDER BY t1.turn_index ASC LIMIT 1) AS first_prompt,
                       (SELECT t2.task_prompt FROM turns t2
                        WHERE t2.project_id = turns.project_id
                          AND t2.chat_id = turns.chat_id
                          AND TRIM(COALESCE(t2.task_prompt, '')) != ''
                        ORDER BY t2.turn_index DESC LIMIT 1) AS latest_prompt
                FROM turns
                LEFT JOIN chat_metadata cm
                  ON cm.project_id = turns.project_id
                 AND cm.chat_id = turns.chat_id
                GROUP BY turns.project_id, turns.chat_id
                ORDER BY last_timestamp DESC
                """
            ).fetchall()
            pending = conn.execute(
                """
                SELECT DISTINCT project_id, chat_id FROM raw_hook_events WHERE processed = 0
                """
            ).fetchall()
        seen = {(str(r["project_id"]), str(r["chat_id"])) for r in rows}
        out = [dict(r) for r in rows]
        for p in pending:
            key = (str(p["project_id"]), str(p["chat_id"]))
            if key not in seen:
                out.append(
                    {
                        "project_id": key[0],
                        "chat_id": key[1],
                        "turn_count": 0,
                        "last_timestamp": utc_now_iso(),
                        "peak_drift": 0.0,
                        "chat_name": "",
                        "chat_goal_summary": "",
                        "chat_initial_goal": "",
                        "name_source": "",
                    }
                )
        return out

    def recover_to_turn(
        self,
        project_id: str,
        chat_id: str,
        rewind_to_turn: int,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Reject drifted turns after `rewind_to_turn` and boost weights."""
        with self._connect() as conn:
            drifted_rows = conn.execute(
                """
                SELECT top_signals_json FROM turns
                WHERE project_id = ? AND chat_id = ? AND turn_index > ?
                  AND COALESCE(feedback_label, '') != 'tp'
                """,
                (project_id, chat_id, int(rewind_to_turn)),
            ).fetchall()
            cur = conn.execute(
                """
                UPDATE turns
                SET accepted_for_baseline = 0, feedback_label = 'tp'
                WHERE project_id = ? AND chat_id = ? AND turn_index > ?
                """,
                (project_id, chat_id, int(rewind_to_turn)),
            )
            affected = int(cur.rowcount or 0)
            conn.execute(
                "DELETE FROM changepoints WHERE project_id = ? AND chat_id = ? AND turn_tau > ?",
                (project_id, chat_id, int(rewind_to_turn)),
            )
            conn.commit()

        boost_features: list[str] = []
        for r in drifted_rows:
            for sig in json.loads(r["top_signals_json"] or "[]"):
                if isinstance(sig, dict) and sig.get("feature_name"):
                    boost_features.append(str(sig["feature_name"]))
        if boost_features:
            self.update_signal_weights(project_id, list(dict.fromkeys(boost_features)), "tp")

        all_turns = self.get_chat_turns(project_id, chat_id)
        clean_turns = [t for t in all_turns if int(t["turn_index"]) <= int(rewind_to_turn)]
        return affected, clean_turns

    def adopt_new_baseline(
        self,
        project_id: str,
        chat_id: str,
        pivot_turn: int,
        scope: str = "project",
    ) -> tuple[int, int]:
        """Retire old baseline turns (keeping audit trail) and promote turns >= `pivot_turn`."""
        with self._connect() as conn:
            cur1 = conn.execute(
                """
                UPDATE turns
                SET accepted_for_baseline = 0, feedback_label = 'superseded'
                WHERE project_id = ? AND chat_id = ? AND turn_index < ?
                """,
                (project_id, chat_id, int(pivot_turn)),
            )
            affected = int(cur1.rowcount or 0)

            if scope == "project":
                cur2 = conn.execute(
                    """
                    UPDATE turns
                    SET accepted_for_baseline = 0, feedback_label = 'superseded'
                    WHERE project_id = ? AND chat_id != ?
                    """,
                    (project_id, chat_id),
                )
                affected += int(cur2.rowcount or 0)
                conn.execute("DELETE FROM project_baselines WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM stream_baselines WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM changepoints WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM signal_weights WHERE project_id = ?", (project_id,))
            else:
                conn.execute("DELETE FROM project_baselines WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM stream_baselines WHERE project_id = ?", (project_id,))
                conn.execute(
                    "DELETE FROM changepoints WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )

            cur3 = conn.execute(
                """
                UPDATE turns
                SET accepted_for_baseline = 1, feedback_label = 'new_baseline',
                    all_signals_json = '[]', math_breakdown_json = '{}'
                WHERE project_id = ? AND chat_id = ? AND turn_index >= ?
                """,
                (project_id, chat_id, int(pivot_turn)),
            )
            remaining = int(cur3.rowcount or 0)
            conn.commit()
        return affected, remaining

    def eradicate_old_knowledge(
        self,
        project_id: str,
        chat_id: str,
        pivot_turn: int,
        scope: str = "project",
        rescore_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    ) -> tuple[int, int]:
        """Permanently purge pre-pivot knowledge and re-anchor surviving turns with a GENESIS Merkle chain."""
        with self._connect() as conn:
            cur1 = conn.execute(
                """
                DELETE FROM turns
                WHERE project_id = ? AND chat_id = ? AND turn_index < ?
                """,
                (project_id, chat_id, int(pivot_turn)),
            )
            deleted = int(cur1.rowcount or 0)

            if scope == "project":
                cur2 = conn.execute(
                    "DELETE FROM turns WHERE project_id = ? AND chat_id != ?",
                    (project_id, chat_id),
                )
                deleted += int(cur2.rowcount or 0)
                conn.execute("DELETE FROM project_baselines WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM stream_baselines WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM changepoints WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM signal_weights WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM feedback WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM prompt_ingests WHERE project_id = ? AND chat_id != ?", (project_id, chat_id))
                conn.execute("DELETE FROM raw_hook_events WHERE project_id = ? AND chat_id != ?", (project_id, chat_id))
                conn.execute("DELETE FROM chat_story_reports WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM chat_metadata WHERE project_id = ? AND chat_id != ?", (project_id, chat_id))
            else:
                conn.execute("DELETE FROM project_baselines WHERE project_id = ?", (project_id,))
                conn.execute("DELETE FROM stream_baselines WHERE project_id = ?", (project_id,))
                conn.execute(
                    "DELETE FROM changepoints WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )
                conn.execute(
                    "DELETE FROM feedback WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )
                conn.execute(
                    "DELETE FROM chat_story_reports WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )
            if int(pivot_turn) > 1:
                conn.execute(
                    "DELETE FROM raw_hook_events WHERE project_id = ? AND chat_id = ? AND processed = 1",
                    (project_id, chat_id),
                )

            surviving_rows = conn.execute(
                """
                SELECT * FROM turns
                WHERE project_id = ? AND chat_id = ?
                ORDER BY turn_index ASC
                """,
                (project_id, chat_id),
            ).fetchall()

            # Re-index surviving turns 1..M and rebuild a fresh GENESIS SHA-256 Merkle chain
            # Offset turn_index temporarily to avoid UNIQUE(project_id, chat_id, turn_index) collisions.
            if surviving_rows:
                rescored_list: list[dict[str, Any]] | None = None
                if rescore_fn is not None:
                    inputs: list[dict[str, Any]] = []
                    for new_idx, row in enumerate(surviving_rows, start=1):
                        inputs.append(
                            {
                                "turn_index": new_idx,
                                "task_prompt": row["task_prompt"],
                                "thought_text": row["thought_text"],
                                "deliverable_text": row["deliverable_text"] if "deliverable_text" in row.keys() else "",
                                "z_ling": json.loads(row["z_ling_json"]),
                                "z_act": json.loads(row["z_act_json"]),
                                "z_prompt": json.loads(row["z_prompt_json"] or "[]") if "z_prompt_json" in row.keys() else [],
                                "z_align": json.loads(row["z_align_json"] or "[]") if "z_align_json" in row.keys() else [],
                                "anchor_drift_score": float(row["anchor_drift_score"]),
                                "tool_events": json.loads(row["tool_events_json"] or "[]"),
                            }
                        )
                    rescored_list = rescore_fn(inputs)

                conn.execute(
                    "UPDATE turns SET turn_index = turn_index + 1000000 WHERE project_id = ? AND chat_id = ?",
                    (project_id, chat_id),
                )
                prev_hash = "GENESIS"
                for idx_pos, row in enumerate(surviving_rows):
                    new_idx = idx_pos + 1
                    z_ling = json.loads(row["z_ling_json"])
                    z_act = json.loads(row["z_act_json"])
                    z_prompt = json.loads(row["z_prompt_json"] or "[]") if "z_prompt_json" in row.keys() else []
                    z_align = json.loads(row["z_align_json"] or "[]") if "z_align_json" in row.keys() else []
                    m_ver = int(row["merkle_version"]) if ("merkle_version" in row.keys() and row["merkle_version"]) else (
                        3 if (z_prompt or z_align) else 2
                    )
                    upd = rescored_list[idx_pos] if (rescored_list and idx_pos < len(rescored_list)) else None
                    eff_drift = float(upd["unified_drift_score"]) if upd else float(row["unified_drift_score"])
                    eff_p_stat = float(upd.get("prompt_stat_score", row["prompt_stat_score"])) if upd else (
                        float(row["prompt_stat_score"]) if "prompt_stat_score" in row.keys() else 0.0
                    )
                    eff_a_stat = float(upd.get("align_stat_score", row["align_stat_score"])) if upd else (
                        float(row["align_stat_score"]) if "align_stat_score" in row.keys() else 0.0
                    )
                    if m_ver >= 3:
                        merkle_payload: dict[str, Any] = {
                            "merkle_version": 3,
                            "project_id": project_id,
                            "chat_id": chat_id,
                            "turn_index": new_idx,
                            "timestamp": row["timestamp"],
                            "task_prompt": row["task_prompt"],
                            "thought_text": row["thought_text"],
                            "z_ling": [round(float(x), 6) for x in z_ling],
                            "z_act": [round(float(x), 6) for x in z_act],
                            "z_prompt": [round(float(x), 6) for x in z_prompt],
                            "z_align": [round(float(x), 6) for x in z_align],
                            "unified_drift_score": round(eff_drift, 6),
                            "prompt_stat_score": round(eff_p_stat, 6),
                            "align_stat_score": round(eff_a_stat, 6),
                        }
                    else:
                        merkle_payload = {
                            "project_id": project_id,
                            "chat_id": chat_id,
                            "turn_index": new_idx,
                            "timestamp": row["timestamp"],
                            "task_prompt": row["task_prompt"],
                            "thought_text": row["thought_text"],
                            "z_ling": [round(float(x), 6) for x in z_ling],
                            "z_act": [round(float(x), 6) for x in z_act],
                            "unified_drift_score": round(eff_drift, 6),
                        }
                    new_hash = compute_turn_merkle_hash(prev_hash, merkle_payload)
                    if upd:
                        conn.execute(
                            """
                            UPDATE turns
                            SET turn_index = ?, accepted_for_baseline = 1, feedback_label = 'new_baseline',
                                unified_drift_score = ?, ema_drift_score = ?, linguistic_drift = ?,
                                structural_action_drift = ?, cross_modal_discordance = ?,
                                top_signals_json = ?, all_signals_json = ?, math_breakdown_json = ?,
                                prompt_stat_score = ?, prompt_drift_score = ?, prompt_ema_score = ?,
                                align_stat_score = ?, align_drift_score = ?, align_ema_score = ?,
                                prompt_math_json = ?, align_math_json = ?,
                                corrective_guidance = ?, merkle_version = ?, prev_hash = ?, merkle_hash = ?
                            WHERE id = ?
                            """,
                            (
                                new_idx,
                                float(upd["unified_drift_score"]),
                                float(upd["ema_drift_score"]),
                                float(upd["linguistic_drift"]),
                                float(upd["structural_action_drift"]),
                                float(upd["cross_modal_discordance"]),
                                _utf8_clean(json.dumps(upd["top_signals"], ensure_ascii=False)),
                                _utf8_clean(json.dumps(upd["all_signals"], ensure_ascii=False)),
                                _utf8_clean(json.dumps(upd["math_breakdown"], ensure_ascii=False)),
                                eff_p_stat,
                                float(upd.get("prompt_drift_score", eff_p_stat)),
                                float(upd.get("prompt_ema_score", eff_p_stat)),
                                eff_a_stat,
                                float(upd.get("align_drift_score", eff_a_stat)),
                                float(upd.get("align_ema_score", eff_a_stat)),
                                _utf8_clean(json.dumps(upd.get("prompt_math", {}), ensure_ascii=False)),
                                _utf8_clean(json.dumps(upd.get("align_math", {}), ensure_ascii=False)),
                                _utf8_clean(str(upd["corrective_guidance"])),
                                m_ver,
                                prev_hash,
                                new_hash,
                                int(row["id"]),
                            ),
                        )
                    else:
                        conn.execute(
                            """
                            UPDATE turns
                            SET turn_index = ?, accepted_for_baseline = 1, feedback_label = 'new_baseline',
                                all_signals_json = '[]', math_breakdown_json = '{}',
                                merkle_version = ?, prev_hash = ?, merkle_hash = ?
                            WHERE id = ?
                            """,
                            (new_idx, m_ver, prev_hash, new_hash, int(row["id"])),
                        )
                    prev_hash = new_hash
            conn.commit()
        return deleted, len(surviving_rows)

    def update_turn_secondary_streams(
        self,
        project_id: str,
        chat_id: str,
        turn_index: int,
        *,
        z_prompt: list[float],
        prompt_stat_score: float,
        prompt_drift_score: float,
        prompt_ema_score: float,
        prompt_shift_type: str,
        prompt_math: dict[str, Any],
        z_align: list[float],
        align_stat_score: float,
        align_drift_score: float,
        align_ema_score: float,
        align_math: dict[str, Any],
    ) -> bool:
        """Backfill v3 prompt (16D) and alignment (14D) columns on a legacy v2 turn without altering v2 Merkle fields."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE turns
                SET z_prompt_json = ?,
                    prompt_stat_score = ?,
                    prompt_drift_score = ?,
                    prompt_ema_score = ?,
                    prompt_shift_type = ?,
                    prompt_math_json = ?,
                    z_align_json = ?,
                    align_stat_score = ?,
                    align_drift_score = ?,
                    align_ema_score = ?,
                    align_math_json = ?
                WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                """,
                (
                    json.dumps([round(float(x), 6) for x in z_prompt]),
                    float(prompt_stat_score),
                    float(prompt_drift_score),
                    float(prompt_ema_score),
                    _utf8_clean(str(prompt_shift_type)),
                    _utf8_clean(json.dumps(prompt_math, ensure_ascii=False)),
                    json.dumps([round(float(x), 6) for x in z_align]),
                    float(align_stat_score),
                    float(align_drift_score),
                    float(align_ema_score),
                    _utf8_clean(json.dumps(align_math, ensure_ascii=False)),
                    project_id,
                    chat_id,
                    int(turn_index),
                ),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_project_memory_chain(
        self,
        project_id: str,
        active_chat_id: str,
        max_prior_chats: int = 8,
        max_turns_per_chat: int = 60,
    ) -> dict[str, Any]:
        """Return chronological prior-chat turns and rejected/superseded archived memory turns for Markov & causal lineage."""

        def _compact_row(r: Any, prev_tools_raw: str | None = None) -> dict[str, Any]:
            try:
                tools = json.loads(r["tool_events_json"] or "[]")
            except Exception:
                tools = []
            try:
                z_act = json.loads(r["z_act_json"] or "[]")
            except Exception:
                z_act = []
            try:
                z_prompt = json.loads(r["z_prompt_json"] or "[]")
            except Exception:
                z_prompt = []
            try:
                z_align = json.loads(r["z_align_json"] or "[]")
            except Exception:
                z_align = []
            prev_tools: list[Any] = []
            if prev_tools_raw:
                try:
                    prev_tools = json.loads(prev_tools_raw)
                except Exception:
                    prev_tools = []
            return {
                "chat_id": str(r["chat_id"]),
                "turn_index": int(r["turn_index"]),
                "timestamp": str(r["timestamp"] or ""),
                "accepted_for_baseline": bool(r["accepted_for_baseline"]),
                "feedback_label": r["feedback_label"],
                "unified_drift_score": float(r["unified_drift_score"] or 0.0),
                "linguistic_drift": float(r["linguistic_drift"] or 0.0),
                "structural_action_drift": float(r["structural_action_drift"] or 0.0),
                "prompt_drift_score": float(r["prompt_drift_score"] or 0.0),
                "prompt_shift_type": str(r["prompt_shift_type"] or "aligned_continuation"),
                "align_drift_score": float(r["align_drift_score"] or 0.0),
                "tool_events": tools,
                "prev_tool_events": prev_tools,
                "task_prompt": str(r["task_prompt"] or "")[:160],
                "z_act": z_act,
                "z_prompt": z_prompt,
                "z_align": z_align,
            }

        prior_chats: list[dict[str, Any]] = []
        archived_memory_turns: list[dict[str, Any]] = []
        cols = (
            "id, chat_id, turn_index, timestamp, accepted_for_baseline, feedback_label, "
            "unified_drift_score, linguistic_drift, structural_action_drift, "
            "prompt_drift_score, prompt_shift_type, align_drift_score, "
            "tool_events_json, task_prompt, z_act_json, z_prompt_json, z_align_json"
        )
        with self._connect() as conn:
            chat_meta = conn.execute(
                """
                SELECT chat_id, MIN(id) AS first_id, MAX(id) AS last_id
                FROM turns
                WHERE project_id = ? AND chat_id != ?
                GROUP BY chat_id
                ORDER BY last_id DESC
                LIMIT ?
                """,
                (project_id, active_chat_id, int(max_prior_chats)),
            ).fetchall()
            chat_meta_map = self.get_project_chat_metadata_map(project_id)
            ordered_chats = sorted(chat_meta, key=lambda x: int(x["first_id"]))
            for cm in ordered_chats:
                cid = str(cm["chat_id"])
                c_rows = conn.execute(
                    f"""
                    SELECT {cols}
                    FROM turns
                    WHERE project_id = ? AND chat_id = ?
                    ORDER BY turn_index ASC
                    """,
                    (project_id, cid),
                ).fetchall()
                if len(c_rows) > max_turns_per_chat:
                    c_rows = c_rows[-max_turns_per_chat:]
                c_turns: list[dict[str, Any]] = []
                for idx_r, r in enumerate(c_rows):
                    prev_raw = c_rows[idx_r - 1]["tool_events_json"] if idx_r > 0 else None
                    c_turns.append(_compact_row(r, prev_raw))
                if c_turns:
                    meta_c = chat_meta_map.get(cid, {})
                    first_p = str(c_turns[0].get("task_prompt") or "")
                    cname = str(meta_c.get("chat_name") or "").strip()
                    if not cname or is_raw_chat_id_like(cname):
                        cname = derive_contextual_chat_name(first_p, project_id)
                    prior_chats.append(
                        {
                            "chat_id": cid,
                            "chat_name": cname,
                            "chat_goal_summary": str(meta_c.get("chat_goal_summary") or "").strip(),
                            "chat_initial_goal": str(meta_c.get("chat_initial_goal") or first_p).strip(),
                            "turn_count": len(c_turns),
                            "turns": c_turns,
                        }
                    )

            arch_rows = conn.execute(
                """
                SELECT t.id, t.chat_id, t.turn_index, t.timestamp, t.accepted_for_baseline,
                       t.feedback_label, t.unified_drift_score, t.linguistic_drift,
                       t.structural_action_drift, t.prompt_drift_score, t.prompt_shift_type,
                       t.align_drift_score, t.tool_events_json, t.task_prompt,
                       t.z_act_json, t.z_prompt_json, t.z_align_json,
                       p.tool_events_json AS prev_tool_events_json
                FROM turns t
                LEFT JOIN turns p
                  ON p.project_id = t.project_id
                 AND p.chat_id = t.chat_id
                 AND p.turn_index = t.turn_index - 1
                WHERE t.project_id = ?
                  AND (t.accepted_for_baseline = 0 OR t.feedback_label IN ('rejected', 'tp', 'superseded'))
                ORDER BY t.id DESC
                LIMIT 120
                """,
                (project_id,),
            ).fetchall()
            for r in reversed(arch_rows):
                archived_memory_turns.append(_compact_row(r, r["prev_tool_events_json"]))

        return {
            "prior_chats": prior_chats,
            "archived_memory_turns": archived_memory_turns,
        }

    def list_unjudged_turns(
        self,
        project_id: str,
        chat_id: str,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Return chronological turns in `project_id`/`chat_id` still waiting for a verified Subagent Judge pass."""
        all_turns = self.get_chat_turns(project_id, chat_id)
        pending = [
            t
            for t in all_turns
            if str(t.get("extraction_source") or "ground_truth_seed") == "ground_truth_seed"
            and not (isinstance(t.get("llm_eval"), dict) and t["llm_eval"].get("scores"))
        ]
        return pending[: max(1, int(limit))]

    def apply_verified_turn_judgment(
        self,
        project_id: str,
        chat_id: str,
        turn_index: int,
        *,
        z_ling: list[float],
        z_act: list[float],
        z_prompt: list[float],
        z_align: list[float],
        persona_dims: dict[str, Any],
        unified_drift_score: float,
        ema_drift_score: float,
        linguistic_drift: float,
        structural_action_drift: float,
        cross_modal_discordance: float,
        top_signals: list[dict[str, Any]],
        all_signals: list[dict[str, Any]],
        math_breakdown: dict[str, Any],
        prompt_stat_score: float,
        prompt_drift_score: float,
        prompt_ema_score: float,
        prompt_shift_type: str,
        prompt_math: dict[str, Any],
        align_stat_score: float,
        align_drift_score: float,
        align_ema_score: float,
        align_math: dict[str, Any],
        llm_eval_dict: dict[str, Any],
        extraction_source: str,
        judge_trace: dict[str, Any],
        ground_truth_audit: dict[str, Any],
        corrective_guidance: str,
    ) -> str:
        """Persist cross-verified underlying vectors & audit trace and atomically re-link Merkle hashes from `turn_index` onward."""
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("BEGIN IMMEDIATE;")

            z_l = [round(float(x), 6) for x in z_ling]
            z_a = [round(float(x), 6) for x in z_act]
            z_p = [round(float(x), 6) for x in z_prompt]
            z_al = [round(float(x), 6) for x in z_align]

            conn.execute(
                """
                UPDATE turns
                SET z_ling_json = ?,
                    z_act_json = ?,
                    z_prompt_json = ?,
                    z_align_json = ?,
                    persona_dims_json = ?,
                    unified_drift_score = ?,
                    ema_drift_score = ?,
                    linguistic_drift = ?,
                    structural_action_drift = ?,
                    cross_modal_discordance = ?,
                    top_signals_json = ?,
                    all_signals_json = ?,
                    math_breakdown_json = ?,
                    prompt_stat_score = ?,
                    prompt_drift_score = ?,
                    prompt_ema_score = ?,
                    prompt_shift_type = ?,
                    prompt_math_json = ?,
                    align_stat_score = ?,
                    align_drift_score = ?,
                    align_ema_score = ?,
                    align_math_json = ?,
                    llm_eval_json = ?,
                    extraction_source = ?,
                    judge_trace_json = ?,
                    ground_truth_json = ?,
                    corrective_guidance = ?
                WHERE project_id = ? AND chat_id = ? AND turn_index = ?
                """,
                (
                    json.dumps(z_l),
                    json.dumps(z_a),
                    json.dumps(z_p),
                    json.dumps(z_al),
                    _utf8_clean(json.dumps(persona_dims, ensure_ascii=False)),
                    float(unified_drift_score),
                    float(ema_drift_score),
                    float(linguistic_drift),
                    float(structural_action_drift),
                    float(cross_modal_discordance),
                    _utf8_clean(json.dumps(top_signals, ensure_ascii=False)),
                    _utf8_clean(json.dumps(all_signals, ensure_ascii=False)),
                    _utf8_clean(json.dumps(math_breakdown, ensure_ascii=False)),
                    float(prompt_stat_score),
                    float(prompt_drift_score),
                    float(prompt_ema_score),
                    _utf8_clean(str(prompt_shift_type)),
                    _utf8_clean(json.dumps(prompt_math, ensure_ascii=False)),
                    float(align_stat_score),
                    float(align_drift_score),
                    float(align_ema_score),
                    _utf8_clean(json.dumps(align_math, ensure_ascii=False)),
                    _utf8_clean(json.dumps(llm_eval_dict, ensure_ascii=False)),
                    _utf8_clean(str(extraction_source)),
                    _utf8_clean(json.dumps(judge_trace, ensure_ascii=False)),
                    _utf8_clean(json.dumps(ground_truth_audit, ensure_ascii=False)),
                    _utf8_clean(str(corrective_guidance)),
                    project_id,
                    chat_id,
                    int(turn_index),
                ),
            )

            prior_row = conn.execute(
                """
                SELECT merkle_hash FROM turns
                WHERE project_id = ? AND chat_id = ? AND turn_index < ?
                ORDER BY turn_index DESC LIMIT 1
                """,
                (project_id, chat_id, int(turn_index)),
            ).fetchone()
            prev_hash = str(prior_row["merkle_hash"]) if prior_row else "GENESIS"

            tail_rows = conn.execute(
                """
                SELECT * FROM turns
                WHERE project_id = ? AND chat_id = ? AND turn_index >= ?
                ORDER BY turn_index ASC
                """,
                (project_id, chat_id, int(turn_index)),
            ).fetchall()

            updated_turn_hash = ""
            for r in tail_rows:
                t_i = int(r["turn_index"])
                m_ver = int(r["merkle_version"] or 2)
                rl = [round(float(x), 6) for x in json.loads(r["z_ling_json"])]
                ra = [round(float(x), 6) for x in json.loads(r["z_act_json"])]
                if m_ver >= 3:
                    rp = [round(float(x), 6) for x in json.loads(r["z_prompt_json"] or "[]")]
                    ral = [round(float(x), 6) for x in json.loads(r["z_align_json"] or "[]")]
                    mp: dict[str, Any] = {
                        "merkle_version": 3,
                        "project_id": r["project_id"],
                        "chat_id": r["chat_id"],
                        "turn_index": t_i,
                        "timestamp": r["timestamp"],
                        "task_prompt": r["task_prompt"],
                        "thought_text": r["thought_text"],
                        "z_ling": rl,
                        "z_act": ra,
                        "z_prompt": rp,
                        "z_align": ral,
                        "unified_drift_score": round(float(r["unified_drift_score"]), 6),
                        "prompt_stat_score": round(float(r["prompt_stat_score"] or 0.0), 6),
                        "align_stat_score": round(float(r["align_stat_score"] or 0.0), 6),
                    }
                else:
                    mp = {
                        "project_id": r["project_id"],
                        "chat_id": r["chat_id"],
                        "turn_index": t_i,
                        "timestamp": r["timestamp"],
                        "task_prompt": r["task_prompt"],
                        "thought_text": r["thought_text"],
                        "z_ling": rl,
                        "z_act": ra,
                        "unified_drift_score": round(float(r["unified_drift_score"]), 6),
                    }
                new_h = compute_turn_merkle_hash(prev_hash, mp)
                conn.execute(
                    "UPDATE turns SET prev_hash = ?, merkle_hash = ? WHERE id = ?",
                    (prev_hash, new_h, int(r["id"])),
                )
                if t_i == int(turn_index):
                    updated_turn_hash = new_h
                prev_hash = new_h

            conn.execute("COMMIT;")
            return updated_turn_hash
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def get_conversation_guardrail_context(
        self,
        project_id: str,
        chat_id: str,
    ) -> dict[str, Any]:
        """Return the original initial goal, prior prompts, and prior thoughts for guardrail comparison."""
        with self._connect() as conn:
            ingest_rows = conn.execute(
                """
                SELECT task_prompt, invocation_num, timestamp
                FROM prompt_ingests
                WHERE project_id = ? AND chat_id = ?
                ORDER BY id ASC
                """,
                (project_id, chat_id),
            ).fetchall()
            turn_rows = conn.execute(
                """
                SELECT turn_index, task_prompt, thought_text, deliverable_text
                FROM turns
                WHERE project_id = ? AND chat_id = ?
                ORDER BY turn_index ASC
                """,
                (project_id, chat_id),
            ).fetchall()

        prior_prompts: list[str] = []
        seen_prompts: set[str] = set()
        for r in turn_rows:
            p = str(r["task_prompt"] or "").strip()
            if p and p not in seen_prompts:
                seen_prompts.add(p)
                prior_prompts.append(p)
        for r in ingest_rows:
            p = str(r["task_prompt"] or "").strip()
            if p and p not in seen_prompts:
                seen_prompts.add(p)
                prior_prompts.append(p)

        prior_thoughts: list[str] = []
        for r in turn_rows:
            t = str(r["thought_text"] or "").strip()
            if t:
                prior_thoughts.append(t)

        initial_goal = prior_prompts[0] if prior_prompts else ""
        return {
            "initial_goal": initial_goal,
            "prior_prompts": prior_prompts,
            "prior_thoughts": prior_thoughts,
            "turn_count": len(turn_rows),
        }

    def get_guardrail_check_state(
        self,
        project_id: str,
        chat_id: str,
        request_key: str,
    ) -> dict[str, Any]:
        """Return recorded guardrail checks for `request_key` (enforcing max 2 checks per request)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT stage, check_number, concern_raised, result_json, created_at
                FROM guardrail_checks
                WHERE project_id = ? AND chat_id = ? AND request_key = ?
                ORDER BY check_number ASC
                """,
                (project_id, chat_id, request_key),
            ).fetchall()
        by_stage: dict[str, dict[str, Any]] = {}
        for r in rows:
            try:
                parsed = json.loads(str(r["result_json"] or "{}"))
            except Exception:
                parsed = {}
            by_stage[str(r["stage"])] = parsed
        return {
            "count": len(rows),
            "checks_remaining": max(0, 2 - len(rows)),
            "by_stage": by_stage,
        }

    def record_guardrail_check(
        self,
        *,
        project_id: str,
        chat_id: str,
        request_key: str,
        stage: str,
        check_number: int,
        score: float,
        origin_divergence: float,
        prior_divergence: float,
        concern_raised: bool,
        concern_summary: str,
        result_payload: dict[str, Any],
    ) -> None:
        """Persist a Check 1 (prompt) or Check 2 (thought) guardrail evaluation."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO guardrail_checks (
                    project_id, chat_id, request_key, stage, check_number,
                    score, origin_divergence, prior_divergence,
                    concern_raised, concern_summary, result_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, chat_id, request_key, stage) DO NOTHING
                """,
                (
                    project_id,
                    chat_id,
                    request_key,
                    stage,
                    int(check_number),
                    float(score),
                    float(origin_divergence),
                    float(prior_divergence),
                    1 if concern_raised else 0,
                    concern_summary,
                    json.dumps(result_payload, ensure_ascii=False),
                    utc_now_iso(),
                ),
            )

    def upsert_chat_metadata(
        self,
        project_id: str,
        chat_id: str,
        *,
        chat_name: str = "",
        chat_goal_summary: str = "",
        chat_initial_goal: str = "",
        name_source: str = "derived",
        force_overwrite: bool = False,
    ) -> dict[str, Any]:
        """Persist human-readable chat name & goal summary with source priority (user > subagent > host > derived)."""
        src_rank = {"derived": 1, "host": 2, "subagent": 3, "user": 4}
        clean_name = _utf8_clean(chat_name).strip()
        clean_summary = _utf8_clean(chat_goal_summary).strip()
        clean_initial = _utf8_clean(chat_initial_goal).strip()
        clean_src = (name_source or "derived").strip().lower()
        if clean_src not in src_rank:
            clean_src = "derived"
        now = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT chat_name, chat_goal_summary, chat_initial_goal, name_source
                FROM chat_metadata
                WHERE project_id = ? AND chat_id = ?
                """,
                (project_id, chat_id),
            ).fetchone()
            cur_name = str(row["chat_name"] or "").strip() if row else ""
            cur_summary = str(row["chat_goal_summary"] or "").strip() if row else ""
            cur_initial = str(row["chat_initial_goal"] or "").strip() if row else ""
            cur_src = str(row["name_source"] or "derived").strip().lower() if row else ""

            use_name = cur_name
            use_src = cur_src or clean_src
            if clean_name and not is_raw_chat_id_like(clean_name):
                if (
                    force_overwrite
                    or not cur_name
                    or is_raw_chat_id_like(cur_name)
                    or src_rank.get(clean_src, 1) >= src_rank.get(cur_src, 0)
                ):
                    use_name = clean_name
                    use_src = clean_src
            if not use_name or is_raw_chat_id_like(use_name):
                use_name = derive_contextual_chat_name(clean_initial or clean_summary, project_id)

            use_summary = clean_summary if (clean_summary and (force_overwrite or not cur_summary or src_rank.get(clean_src, 1) >= src_rank.get(cur_src, 0))) else cur_summary
            use_initial = clean_initial if (clean_initial and (force_overwrite or not cur_initial or src_rank.get(clean_src, 1) >= src_rank.get(cur_src, 0))) else cur_initial

            conn.execute(
                """
                INSERT INTO chat_metadata (
                    project_id, chat_id, chat_name, chat_goal_summary, chat_initial_goal, name_source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, chat_id) DO UPDATE SET
                    chat_name = excluded.chat_name,
                    chat_goal_summary = excluded.chat_goal_summary,
                    chat_initial_goal = excluded.chat_initial_goal,
                    name_source = excluded.name_source,
                    updated_at = excluded.updated_at
                """,
                (project_id, chat_id, use_name, use_summary, use_initial, use_src, now),
            )
        return {
            "project_id": project_id,
            "chat_id": chat_id,
            "chat_name": use_name,
            "chat_goal_summary": use_summary,
            "chat_initial_goal": use_initial,
            "name_source": use_src,
            "updated_at": now,
        }

    def get_chat_metadata(self, project_id: str, chat_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT project_id, chat_id, chat_name, chat_goal_summary, chat_initial_goal, name_source, updated_at
                FROM chat_metadata
                WHERE project_id = ? AND chat_id = ?
                """,
                (project_id, chat_id),
            ).fetchone()
        if row:
            return dict(row)
        return {
            "project_id": project_id,
            "chat_id": chat_id,
            "chat_name": "",
            "chat_goal_summary": "",
            "chat_initial_goal": "",
            "name_source": "",
            "updated_at": "",
        }

    def get_project_chat_metadata_map(self, project_id: str) -> dict[str, dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT chat_id, chat_name, chat_goal_summary, chat_initial_goal, name_source
                FROM chat_metadata
                WHERE project_id = ?
                """,
                (project_id,),
            ).fetchall()
        return {
            str(r["chat_id"]): {
                "chat_name": str(r["chat_name"] or ""),
                "chat_goal_summary": str(r["chat_goal_summary"] or ""),
                "chat_initial_goal": str(r["chat_initial_goal"] or ""),
                "name_source": str(r["name_source"] or ""),
            }
            for r in rows
        }

    def upsert_project_metadata(
        self,
        project_id: str,
        *,
        project_name: str = "",
        project_root_goal: str = "",
        root_goal_source: str = "derived",
        force_overwrite: bool = False,
    ) -> dict[str, Any]:
        src_rank = {"derived": 1, "subagent": 2, "user": 3}
        clean_pname = _utf8_clean(project_name).strip() or format_project_display_name(project_id)
        clean_goal = _utf8_clean(project_root_goal).strip()
        clean_src = (root_goal_source or "derived").strip().lower()
        if clean_src not in src_rank:
            clean_src = "derived"
        now = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT project_name, project_root_goal, root_goal_source FROM project_metadata WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            cur_goal = str(row["project_root_goal"] or "").strip() if row else ""
            cur_src = str(row["root_goal_source"] or "derived").strip().lower() if row else ""
            use_goal = cur_goal
            use_src = cur_src or clean_src
            if clean_goal and (force_overwrite or not cur_goal or src_rank.get(clean_src, 1) >= src_rank.get(cur_src, 0)):
                use_goal = clean_goal
                use_src = clean_src
            conn.execute(
                """
                INSERT INTO project_metadata (project_id, project_name, project_root_goal, root_goal_source, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(project_id) DO UPDATE SET
                    project_name = excluded.project_name,
                    project_root_goal = excluded.project_root_goal,
                    root_goal_source = excluded.root_goal_source,
                    updated_at = excluded.updated_at
                """,
                (project_id, clean_pname, use_goal, use_src, now),
            )
        return {
            "project_id": project_id,
            "project_name": clean_pname,
            "project_root_goal": use_goal,
            "root_goal_source": use_src,
            "updated_at": now,
        }

    def get_project_metadata(self, project_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT project_id, project_name, project_root_goal, root_goal_source, updated_at FROM project_metadata WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        if row:
            return dict(row)
        return {
            "project_id": project_id,
            "project_name": format_project_display_name(project_id),
            "project_root_goal": "",
            "root_goal_source": "",
            "updated_at": "",
        }

    def save_story_report(
        self,
        project_id: str,
        chat_id: str,
        *,
        analysis_fingerprint: str,
        story_payload: dict[str, Any],
        guardrail_audit: dict[str, Any],
        extractor_id: str = "subagent:drift-judge",
        schema_version: str = "4.0",
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_story_reports (
                    project_id, chat_id, analysis_fingerprint, schema_version,
                    story_json, guardrail_audit_json, extractor_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, chat_id) DO UPDATE SET
                    analysis_fingerprint = excluded.analysis_fingerprint,
                    schema_version = excluded.schema_version,
                    story_json = excluded.story_json,
                    guardrail_audit_json = excluded.guardrail_audit_json,
                    extractor_id = excluded.extractor_id,
                    created_at = excluded.created_at
                """,
                (
                    project_id,
                    chat_id,
                    _utf8_clean(analysis_fingerprint),
                    _utf8_clean(schema_version),
                    _utf8_clean(json.dumps(story_payload, ensure_ascii=False)),
                    _utf8_clean(json.dumps(guardrail_audit, ensure_ascii=False)),
                    _utf8_clean(extractor_id),
                    now,
                ),
            )

    def get_latest_story_report(self, project_id: str, chat_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT project_id, chat_id, analysis_fingerprint, schema_version,
                       story_json, guardrail_audit_json, extractor_id, created_at
                FROM chat_story_reports
                WHERE project_id = ? AND chat_id = ?
                """,
                (project_id, chat_id),
            ).fetchone()
        if not row:
            return None
        try:
            story = json.loads(row["story_json"] or "{}")
        except Exception:
            story = {}
        try:
            audit = json.loads(row["guardrail_audit_json"] or "{}")
        except Exception:
            audit = {}
        return {
            "project_id": str(row["project_id"]),
            "chat_id": str(row["chat_id"]),
            "analysis_fingerprint": str(row["analysis_fingerprint"]),
            "schema_version": str(row["schema_version"]),
            "story": story,
            "guardrail_audit": audit,
            "extractor_id": str(row["extractor_id"]),
            "created_at": str(row["created_at"]),
        }
