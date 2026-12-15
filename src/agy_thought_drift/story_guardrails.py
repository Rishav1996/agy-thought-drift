"""Four-Layer Guardrail Engine for subagent-authored StructuredStoryReport JSON.

Enforces:
- Guardrail A: Schema integrity & XSS-safe dynamic component sanitization (supports novel LLM types safely).
- Guardrail B: Ground-Truth fact & citation cross-verification (turns, files, tools, and Second-Eyes evidence).
- Guardrail C: Strictly No Generic Terms & Context-Grounding validation against real session entities.
- Guardrail D: Zero Chat-ID leakage across all user-facing narrative strings and dynamic components.
"""

from __future__ import annotations

import re
from typing import Any

from .common import derive_contextual_chat_name, is_raw_chat_id_like
from .explainer import extract_conversation_context
from .ground_truth import build_session_ground_truth_index
from .story_schema import (
    BUILTIN_DYNAMIC_COMPONENT_TYPES,
    StructuredStoryReport,
    parse_structured_story_json,
)

MAX_DYNAMIC_COMPONENTS: int = 12
MAX_COMPONENT_DEPTH: int = 4
MAX_STRING_LEN: int = 1800

_UNSAFE_HTML_RE = re.compile(
    r"<\s*(?:script|iframe|object|embed|style|svg|img|link|meta)\b|javascript\s*:|on[a-z]+\s*=",
    re.IGNORECASE,
)
_SAFE_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
_SESSION_HEX_RE = re.compile(r"\b(?:session|chat)\s+[0-9a-f]{6,16}\b", re.IGNORECASE)

# Banned generic filler phrases (case-insensitive)
BANNED_GENERIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("everything looks steady", re.compile(r"\beverything looks steady\b", re.IGNORECASE)),
    ("general engineering", re.compile(r"\bgeneral engineering\b", re.IGNORECASE)),
    ("working pattern shifted", re.compile(r"\bworking pattern shifted\b", re.IGNORECASE)),
    ("direct q&a / chat", re.compile(r"\bdirect q&a\s*/\s*chat\b", re.IGNORECASE)),
    ("this chat", re.compile(r"\bthis chat\b", re.IGNORECASE)),
    ("completed turn", re.compile(r"\bcompleted turn\b", re.IGNORECASE)),
    ("tool execution captured", re.compile(r"\btool execution captured\b", re.IGNORECASE)),
    ("stayed aligned with your initial thought", re.compile(r"\bstayed aligned with your initial thought\b", re.IGNORECASE)),
    ("drifted away from your initial thought", re.compile(r"\bdrifted away from your initial thought\b", re.IGNORECASE)),
    ("be more careful", re.compile(r"\bbe more careful\b", re.IGNORECASE)),
    ("double check your work", re.compile(r"\bdouble[- ]check your work\b", re.IGNORECASE)),
    ("improve code quality", re.compile(r"\bimprove code quality\b", re.IGNORECASE)),
    ("anxious wording", re.compile(r"\banxious\b", re.IGNORECASE)),
    ("no tool calls", re.compile(r"\bno tool calls\b", re.IGNORECASE)),
)


def _sanitize_primitive(value: Any, *, depth: int, path: str, violations: list[dict[str, Any]]) -> Any:
    """Recursively sanitize dynamic component data primitives against XSS & excessive depth."""
    if depth > MAX_COMPONENT_DEPTH:
        violations.append(
            {
                "guardrail": "A_schema_component_safety",
                "severity": "medium",
                "path": path,
                "reason": f"Exceeded maximum dynamic component nesting depth ({MAX_COMPONENT_DEPTH}).",
            }
        )
        return str(value)[:240]

    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if _UNSAFE_HTML_RE.search(value):
            violations.append(
                {
                    "guardrail": "A_schema_component_safety",
                    "severity": "critical",
                    "path": path,
                    "reason": "Blocked unsafe HTML/script markup inside dynamic component string.",
                }
            )
            cleaned = _UNSAFE_HTML_RE.sub("[blocked-markup]", value)
            cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
            return cleaned[:MAX_STRING_LEN]
        return value[:MAX_STRING_LEN]
    if isinstance(value, list):
        return [
            _sanitize_primitive(item, depth=depth + 1, path=f"{path}[{i}]", violations=violations)
            for i, item in enumerate(value[:40])
        ]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= 40:
                break
            sk = str(k)[:80]
            if _UNSAFE_HTML_RE.search(sk):
                violations.append(
                    {
                        "guardrail": "A_schema_component_safety",
                        "severity": "critical",
                        "path": f"{path}.{sk}",
                        "reason": "Blocked unsafe HTML/script markup in dynamic component key.",
                    }
                )
                continue
            out[sk] = _sanitize_primitive(v, depth=depth + 1, path=f"{path}.{sk}", violations=violations)
        return out
    return str(value)[:240]


def _sanitize_dynamic_component_list(
    components: list[dict[str, Any]],
    *,
    slot_path: str,
    counter: list[int],
    violations: list[dict[str, Any]],
    custom_types_seen: list[str],
) -> list[dict[str, Any]]:
    sanitized: list[dict[str, Any]] = []
    for idx, comp in enumerate(components or []):
        if counter[0] >= MAX_DYNAMIC_COMPONENTS:
            violations.append(
                {
                    "guardrail": "A_schema_component_safety",
                    "severity": "low",
                    "path": f"{slot_path}[{idx}]",
                    "reason": f"Truncated dynamic components above limit ({MAX_DYNAMIC_COMPONENTS}).",
                }
            )
            break
        if not isinstance(comp, dict):
            continue
        c_copy = dict(comp)
        raw_type = str(c_copy.get("component_type") or "callout_banner").strip().lower()
        norm_type = re.sub(r"[^a-z0-9_]+", "_", raw_type).strip("_") or "callout_banner"
        if not _SAFE_TYPE_RE.match(norm_type):
            norm_type = "custom_block"
        c_copy["component_type"] = norm_type
        if norm_type not in BUILTIN_DYNAMIC_COMPONENT_TYPES and norm_type not in custom_types_seen:
            custom_types_seen.append(norm_type)

        c_copy["id"] = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(c_copy.get("id") or f"comp_{counter[0] + 1}"))[:48]
        c_copy["title"] = _sanitize_primitive(str(c_copy.get("title") or ""), depth=0, path=f"{slot_path}[{idx}].title", violations=violations)
        c_copy["subtitle"] = _sanitize_primitive(str(c_copy.get("subtitle") or ""), depth=0, path=f"{slot_path}[{idx}].subtitle", violations=violations)
        c_copy["data"] = _sanitize_primitive(c_copy.get("data") or {}, depth=0, path=f"{slot_path}[{idx}].data", violations=violations)
        # Sanitize any extra top-level keys permitted by ConfigDict(extra="allow")
        for ek in list(c_copy.keys()):
            if ek not in ("id", "placement", "component_type", "title", "subtitle", "data"):
                c_copy[ek] = _sanitize_primitive(c_copy[ek], depth=0, path=f"{slot_path}[{idx}].{ek}", violations=violations)
        sanitized.append(c_copy)
        counter[0] += 1
    return sanitized


def _normalize_file_basename(raw: str) -> str:
    norm = str(raw or "").strip().lower().replace("\\", "/")
    return norm.rsplit("/", 1)[-1] if norm else ""


def _build_session_context_anchors(turns: list[dict[str, Any]], project_name: str = "") -> set[str]:
    anchors: set[str] = set()
    if project_name:
        for tok in re.findall(r"[a-z0-9_-]{3,}", project_name.lower()):
            anchors.add(tok)
    for t in turns:
        ctx = extract_conversation_context(
            task_prompt=str(t.get("task_prompt") or ""),
            thought_text=str(t.get("thought_text") or ""),
            initial_goal=str(turns[0].get("task_prompt") or "") if turns else "",
            tool_events=t.get("tool_events") or [],
            deliverable_text=str(t.get("deliverable_text") or ""),
        )
        for f in ctx.get("files") or []:
            anchors.add(str(f).lower())
            anchors.add(_normalize_file_basename(str(f)))
        for term in (ctx.get("prompt_terms") or []) + (ctx.get("thought_terms") or []) + (ctx.get("goal_terms") or []):
            tl = str(term).strip().lower()
            if len(tl) >= 3:
                anchors.add(tl)
        for tool in ctx.get("tools") or []:
            tname = str(tool).split(" ")[0].strip().lower()
            if len(tname) >= 3:
                anchors.add(tname)
    return {a for a in anchors if a}


def _collect_user_facing_strings(report_dict: dict[str, Any]) -> list[tuple[str, str]]:
    """Collect `(field_path, text)` pairs for all user-facing narrative strings (skipping internal ref keys)."""
    items: list[tuple[str, str]] = []
    skip_keys = {"chat_ref_key", "extractor_id", "schema_version", "analysis_flow_stage", "reviewer_stance", "id", "placement", "component_type", "status", "severity", "category", "mistake_type", "alignment_status", "alignment_state", "alignment_vs_root", "recommended_action_type"}

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, str):
            if obj.strip():
                items.append((path, obj))
        elif isinstance(obj, list):
            for i, el in enumerate(obj):
                _walk(el, f"{path}[{i}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if k in skip_keys or k == "turn_judgments":
                    continue
                _walk(v, f"{path}.{k}" if path else k)

    _walk(report_dict, "")
    return items


def _scrub_chat_ids_in_obj(
    obj: Any,
    *,
    id_to_name: dict[str, str],
    fallback_chat_name: str,
    path: str,
    violations: list[dict[str, Any]],
) -> Any:
    skip_keys = {"chat_ref_key", "extractor_id"}
    if isinstance(obj, str):
        updated = obj
        found_leak = False
        for cid, cname in id_to_name.items():
            if not cid or len(cid) < 6:
                continue
            if cid in updated:
                found_leak = True
                updated = updated.replace(cid, cname)
            short8 = cid[:8]
            if len(short8) >= 8 and re.search(rf"\b{re.escape(short8)}\b", updated, re.IGNORECASE):
                if any(ch.isdigit() for ch in short8):
                    found_leak = True
                    updated = re.sub(rf"\b{re.escape(short8)}\b", cname, updated, flags=re.IGNORECASE)
        if _UUID_RE.search(updated):
            found_leak = True
            updated = _UUID_RE.sub(fallback_chat_name, updated)
        if _SESSION_HEX_RE.search(updated):
            found_leak = True
            updated = _SESSION_HEX_RE.sub(fallback_chat_name, updated)
        if found_leak:
            violations.append(
                {
                    "guardrail": "D_zero_chat_id_leak",
                    "severity": "high",
                    "path": path,
                    "reason": "Raw chat_id / UUID / hex session label detected and scrubbed to Chat Name.",
                }
            )
        return updated
    if isinstance(obj, list):
        return [
            _scrub_chat_ids_in_obj(el, id_to_name=id_to_name, fallback_chat_name=fallback_chat_name, path=f"{path}[{i}]", violations=violations)
            for i, el in enumerate(obj)
        ]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in skip_keys:
                out[k] = v
            else:
                out[k] = _scrub_chat_ids_in_obj(v, id_to_name=id_to_name, fallback_chat_name=fallback_chat_name, path=f"{path}.{k}" if path else k, violations=violations)
        return out
    return obj


def validate_structured_story_with_guardrails(
    raw_json_or_dict: str | dict[str, Any],
    *,
    turns: list[dict[str, Any]],
    active_chat_id: str,
    project_name: str = "",
    chat_metadata_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Run all 4 Guardrails (A: Schema/XSS, B: Ground-Truth Citations, C: Zero Generic Terms, D: Zero Chat-ID Leaks)."""
    # Guardrail A1: Parse & Pydantic schema validation
    if isinstance(raw_json_or_dict, str):
        parsed: StructuredStoryReport = parse_structured_story_json(raw_json_or_dict)
    else:
        parsed = StructuredStoryReport.model_validate(raw_json_or_dict)

    report_dict = parsed.model_dump()
    violations_a: list[dict[str, Any]] = []
    violations_b: list[dict[str, Any]] = []
    violations_c: list[dict[str, Any]] = []
    violations_d: list[dict[str, Any]] = []
    custom_types_seen: list[str] = []

    # Guardrail A2: Sanitize all dynamic_components slots (top-level & nested)
    comp_counter = [0]
    report_dict["dynamic_components"] = _sanitize_dynamic_component_list(
        report_dict.get("dynamic_components") or [],
        slot_path="dynamic_components",
        counter=comp_counter,
        violations=violations_a,
        custom_types_seen=custom_types_seen,
    )
    for parent_key in ("chapter_context", "root_alignment", "second_eyes_review"):
        sec = report_dict.get(parent_key)
        if isinstance(sec, dict):
            sec["dynamic_components"] = _sanitize_dynamic_component_list(
                sec.get("dynamic_components") or [],
                slot_path=f"{parent_key}.dynamic_components",
                counter=comp_counter,
                violations=violations_a,
                custom_types_seen=custom_types_seen,
            )
    story_sec = report_dict.get("story") or {}
    if isinstance(story_sec, dict):
        ov = story_sec.get("overall_flow")
        if isinstance(ov, dict):
            ov["dynamic_components"] = _sanitize_dynamic_component_list(
                ov.get("dynamic_components") or [],
                slot_path="story.overall_flow.dynamic_components",
                counter=comp_counter,
                violations=violations_a,
                custom_types_seen=custom_types_seen,
            )
        for ti_pos, tf in enumerate(story_sec.get("turn_by_turn_flow") or []):
            if isinstance(tf, dict):
                tf["dynamic_components"] = _sanitize_dynamic_component_list(
                    tf.get("dynamic_components") or [],
                    slot_path=f"story.turn_by_turn_flow[{ti_pos}].dynamic_components",
                    counter=comp_counter,
                    violations=violations_a,
                    custom_types_seen=custom_types_seen,
                )

    # Guardrail B: Ground-Truth Fact & Citation Verification across story & second_eyes_review
    gt_index = build_session_ground_truth_index(turns)
    valid_turns: set[int] = set(gt_index["valid_turn_indices"])
    session_file_bases: set[str] = set(gt_index["all_file_basenames"])
    turn_gt_map: dict[int, dict[str, Any]] = gt_index["by_turn"]

    for tf_i, tf in enumerate((report_dict.get("story") or {}).get("turn_by_turn_flow") or []):
        t_idx = int(tf.get("turn_index") or 0)
        if valid_turns and t_idx not in valid_turns:
            violations_b.append(
                {
                    "guardrail": "B_ground_truth_citation",
                    "severity": "high",
                    "path": f"story.turn_by_turn_flow[{tf_i}].turn_index",
                    "reason": f"Cited Turn {t_idx} does not exist in observed turns {sorted(valid_turns)}.",
                }
            )
            continue
        t_obs = turn_gt_map.get(t_idx) or {}
        obs_tools = set(t_obs.get("tool_names") or [])
        obs_files = set(t_obs.get("file_basenames") or []) | session_file_bases
        for raw_tool in (tf.get("tools_used") or []):
            t_low = str(raw_tool or "").strip().lower()
            if t_low and obs_tools and t_low not in obs_tools:
                violations_b.append(
                    {
                        "guardrail": "B_ground_truth_citation",
                        "severity": "medium",
                        "path": f"story.turn_by_turn_flow[{tf_i}].tools_used",
                        "reason": f"Cited tool '{raw_tool}' on Turn {t_idx} was not executed (observed: {sorted(obs_tools)}).",
                    }
                )
        for raw_f in (tf.get("files_touched") or []):
            fb = _normalize_file_basename(raw_f)
            if fb and obs_files and fb not in obs_files:
                violations_b.append(
                    {
                        "guardrail": "B_ground_truth_citation",
                        "severity": "medium",
                        "path": f"story.turn_by_turn_flow[{tf_i}].files_touched",
                        "reason": f"Cited file '{raw_f}' on Turn {t_idx} does not appear in session ground truth.",
                    }
                )

    # Audit Second Set of Eyes holistic & granular citations
    ser = report_dict.get("second_eyes_review") or {}
    holistic = ser.get("holistic_assessment") or {}
    for hm_i, hm in enumerate(holistic.get("systemic_mistakes") or []):
        for at in (hm.get("affected_turns") or []):
            if valid_turns and int(at) not in valid_turns:
                violations_b.append(
                    {
                        "guardrail": "B_ground_truth_citation",
                        "severity": "high",
                        "path": f"second_eyes_review.holistic_assessment.systemic_mistakes[{hm_i}].affected_turns",
                        "reason": f"Holistic mistake '{hm.get('id')}' cited non-existent Turn {at}.",
                    }
                )
        for af in (hm.get("affected_files") or []):
            fb = _normalize_file_basename(af)
            if fb and session_file_bases and fb not in session_file_bases:
                violations_b.append(
                    {
                        "guardrail": "B_ground_truth_citation",
                        "severity": "medium",
                        "path": f"second_eyes_review.holistic_assessment.systemic_mistakes[{hm_i}].affected_files",
                        "reason": f"Holistic mistake '{hm.get('id')}' cited unobserved file '{af}'.",
                    }
                )
    for gm_i, gm in enumerate(ser.get("granular_findings") or []):
        gt_idx = int(gm.get("turn_index") or 0)
        if valid_turns and gt_idx not in valid_turns:
            violations_b.append(
                {
                    "guardrail": "B_ground_truth_citation",
                    "severity": "high",
                    "path": f"second_eyes_review.granular_findings[{gm_i}].turn_index",
                    "reason": f"Granular finding '{gm.get('id')}' cited non-existent Turn {gt_idx}.",
                }
            )

    # Guardrail D: Zero Chat-ID Leakage (scrub & record violations)
    first_prompt = str(turns[0].get("task_prompt") or "") if turns else ""
    proposed_chat_name = str(
        (report_dict.get("chapter_context") or {}).get("active_chat", {}).get("chat_name")
        or (report_dict.get("meta") or {}).get("chat_name")
        or ""
    ).strip()
    if is_raw_chat_id_like(proposed_chat_name):
        fallback_name = derive_contextual_chat_name(first_prompt, project_name)
        violations_d.append(
            {
                "guardrail": "D_zero_chat_id_leak",
                "severity": "high",
                "path": "chapter_context.active_chat.chat_name",
                "reason": f"Chat name '{proposed_chat_name}' looked generic or like a raw chat ID; replaced with '{fallback_name}'.",
            }
        )
        proposed_chat_name = fallback_name
        report_dict.setdefault("chapter_context", {}).setdefault("active_chat", {})["chat_name"] = fallback_name
        report_dict.setdefault("meta", {})["chat_name"] = fallback_name

    id_to_name: dict[str, str] = {active_chat_id: proposed_chat_name}
    for cid, cmeta in (chat_metadata_map or {}).items():
        cn = str(cmeta.get("chat_name") or "").strip()
        if cn and not is_raw_chat_id_like(cn):
            id_to_name[cid] = cn
        else:
            id_to_name[cid] = derive_contextual_chat_name(str(cmeta.get("chat_initial_goal") or ""), project_name)

    report_dict = _scrub_chat_ids_in_obj(
        report_dict,
        id_to_name=id_to_name,
        fallback_chat_name=proposed_chat_name,
        path="",
        violations=violations_d,
    )

    # Guardrail C: Strictly No Generic Terms & Context-Grounding Check
    anchors = _build_session_context_anchors(turns, project_name=project_name)
    all_strings = _collect_user_facing_strings(report_dict)
    for fpath, text in all_strings:
        for label, pat in BANNED_GENERIC_PATTERNS:
            if pat.search(text):
                violations_c.append(
                    {
                        "guardrail": "C_zero_generic_terms",
                        "severity": "high",
                        "path": fpath,
                        "reason": f"Banned generic phrase '{label}' found; rewrite using concrete files, goals, or decisions.",
                    }
                )

    key_narrative_fields = [
        ("chapter_context.active_chat.goal_summary", str(((report_dict.get("chapter_context") or {}).get("active_chat") or {}).get("goal_summary") or "")),
        ("root_alignment.chat_initial_goal", str((report_dict.get("root_alignment") or {}).get("chat_initial_goal") or "")),
        ("root_alignment.deviation_from_root.summary", str(((report_dict.get("root_alignment") or {}).get("deviation_from_root") or {}).get("summary") or "")),
        ("story.overall_flow.executive_arc", str(((report_dict.get("story") or {}).get("overall_flow") or {}).get("executive_arc") or "")),
        ("second_eyes_review.holistic_assessment.summary", str(((report_dict.get("second_eyes_review") or {}).get("holistic_assessment") or {}).get("summary") or "")),
    ]
    grounded_hits = 0
    checked_fields = 0
    if anchors:
        for fpath, text in key_narrative_fields:
            if not text.strip():
                continue
            checked_fields += 1
            low = text.lower()
            if any(a in low for a in anchors):
                grounded_hits += 1
            else:
                violations_c.append(
                    {
                        "guardrail": "C_zero_generic_terms",
                        "severity": "medium",
                        "path": fpath,
                        "reason": "Narrative lacks concrete context anchors (files, modules, or user goal terms) from this session.",
                    }
                )
    context_grounding_score = round(grounded_hits / checked_fields, 4) if checked_fields else 1.0

    all_violations = violations_a + violations_b + violations_c + violations_d
    hard_violations = [v for v in all_violations if v.get("severity") in ("critical", "high")]
    # Critical XSS or banned generic phrases / bad turn citations request a repair pass
    needs_repair = any(
        v.get("guardrail") in ("A_schema_component_safety", "B_ground_truth_citation", "C_zero_generic_terms")
        and v.get("severity") in ("critical", "high")
        for v in all_violations
    )

    repair_instructions = [
        f"[{v['guardrail']}] {v['path']}: {v['reason']}" for v in hard_violations[:8]
    ]

    guardrail_audit = {
        "passed": not needs_repair,
        "needs_repair": needs_repair,
        "context_grounding_score": context_grounding_score,
        "dynamic_component_count": comp_counter[0],
        "custom_component_types": custom_types_seen,
        "layers": {
            "A_schema_component_safety": {"passed": not any(v["severity"] in ("critical", "high") for v in violations_a), "violation_count": len(violations_a)},
            "B_ground_truth_citation": {"passed": not any(v["severity"] in ("critical", "high") for v in violations_b), "violation_count": len(violations_b)},
            "C_zero_generic_terms": {"passed": not any(v["severity"] in ("critical", "high") for v in violations_c), "violation_count": len(violations_c)},
            "D_zero_chat_id_leak": {"passed": len(violations_d) == 0, "violation_count": len(violations_d)},
        },
        "violations": all_violations[:25],
    }

    return {
        "passed": not needs_repair,
        "needs_repair": needs_repair,
        "sanitized_report": report_dict,
        "guardrail_audit": guardrail_audit,
        "repair_instructions": repair_instructions,
    }
