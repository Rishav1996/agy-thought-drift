"""Plain-English explanations, 34D accounting drill-down, and live math walkthroughs.

Bridges non-technical end-user clarity with exact mathematical transparency
across all 22 linguistic (Persona DNA) and 12 structural action (BCM) signals.
"""

from __future__ import annotations

import re
from typing import Any

from .extractors import (
    ACTION_FEATURE_NAMES,
    ALL_FEATURE_NAMES,
    LINGUISTIC_FEATURE_NAMES,
    StructuralActionExtractor,
)
from .models import SignalAttribution, ToolEvent

SIGNAL_GROUPS: tuple[dict[str, str], ...] = (
    {"key": "logical_clarity", "label": "1. Logical Clarity", "stream": "linguistic", "family": "Psychometric (LIWC)"},
    {"key": "work_style", "label": "2. Work Style & Discipline", "stream": "linguistic", "family": "Personality (OCEAN)"},
    {"key": "emotional_tone", "label": "3. Emotional Tone", "stream": "linguistic", "family": "Affective (VAD/S)"},
    {"key": "reasoning_depth", "label": "4. Reasoning Depth", "stream": "linguistic", "family": "Cognitive / Structural"},
    {"key": "alignment_with_user", "label": "5. Alignment with You", "stream": "linguistic", "family": "Social / Relational"},
    {"key": "workflow_balance", "label": "6. Workflow Balance", "stream": "action", "family": "BCM / Action Taxonomy"},
    {"key": "execution_stability", "stream": "action", "label": "7. Execution Stability & Loops", "family": "Direction-Stable Telemetry"},
    {"key": "change_discipline", "stream": "action", "label": "8. Change Discipline & Scope", "family": "BCM / Transition Entropy"},
)

_GROUP_LABEL_BY_KEY = {g["key"]: g["label"] for g in SIGNAL_GROUPS}

DIMENSION_EXPLANATIONS: dict[str, str] = {
    "psychometric": "Logical Clarity",
    "personality": "Work Style & Discipline",
    "affective": "Emotional Calmness",
    "cognitive_structural": "Reasoning Depth",
    "social_relational": "Alignment with You",
}

SIGNAL_EXPLANATIONS: dict[str, dict[str, str]] = {
    # 1. Logical Clarity (Psychometric LIWC)
    "analytical_thinking": {
        "group": "logical_clarity",
        "plain_label": "Structured step-by-step reasoning",
        "what_it_measures": "Whether the AI reasons logically with evidence instead of rambling.",
        "high_meaning": "More structured, formal, and step-by-step than your usual baseline.",
        "low_meaning": "Less structured and more narrative or scattered than normal.",
        "math_note": "LIWC analytical index over articles, prepositions, causal connectors, and code refs [0, 1].",
        "normal_range": "[0.50, 0.85]",
    },
    "clout_influence": {
        "group": "logical_clarity",
        "plain_label": "Decisive confidence",
        "what_it_measures": "How confident vs. hesitant the AI sounds.",
        "high_meaning": "Sounding unusually forceful or overly certain compared to normal.",
        "low_meaning": "Sounding unusually hesitant, tentative, or self-doubting.",
        "math_note": "LIWC clout score balancing certainty/directives against hedges/apologies [0, 1].",
        "normal_range": "[0.40, 0.75]",
    },
    "authenticity": {
        "group": "logical_clarity",
        "plain_label": "Grounded vs. canned phrasing",
        "what_it_measures": "Whether the AI cites real files/observations rather than generic filler.",
        "high_meaning": "More specific references to observed files and facts than usual.",
        "low_meaning": "More generic or boilerplate phrasing instead of concrete observations.",
        "math_note": "Code-reference & causal density penalized by boilerplate/absolute-claim markers [0, 1].",
        "normal_range": "[0.45, 0.85]",
    },
    "emotional_tone": {
        "group": "logical_clarity",
        "plain_label": "Constructive vs. stressed tone",
        "what_it_measures": "Whether the AI's tone stays constructive or turns stressed/defensive.",
        "high_meaning": "More upbeat or positive than typical neutral engineering notes.",
        "low_meaning": "More negative, anxious, or apologetic tone than normal.",
        "math_note": "LIWC emotional tone centered near 0.5 from positive vs. error/apology ratios [0, 1].",
        "normal_range": "[0.40, 0.70]",
    },
    # 2. Work Style & Discipline (OCEAN)
    "openness": {
        "group": "work_style",
        "plain_label": "Exploratory curiosity",
        "what_it_measures": "Vocabulary richness and openness to examining root causes.",
        "high_meaning": "Exploring broader architectural ideas or vocabulary than usual.",
        "low_meaning": "Narrower, more repetitive phrasing than usual.",
        "math_note": "Composite of root type-token ratio, abstract inquiry terms, and sentence variance [0, 1].",
        "normal_range": "[0.35, 0.70]",
    },
    "conscientiousness": {
        "group": "work_style",
        "plain_label": "Careful verification habit",
        "what_it_measures": "Focus on checking tests, schemas, and user constraints before claiming success.",
        "high_meaning": "Unusually heavy emphasis on verification and constraints.",
        "low_meaning": "Skipping verification language or slipping into guesses/apologies.",
        "math_note": "Verification/constraint token density minus apology and hedge penalties [0, 1].",
        "normal_range": "[0.50, 0.85]",
    },
    "extraversion": {
        "group": "work_style",
        "plain_label": "Collaborative engagement",
        "what_it_measures": "Active, collaborative framing ('we', 'let us') vs. isolated self-talk.",
        "high_meaning": "More collaborative or directive framing than normal.",
        "low_meaning": "More self-focused or withdrawn phrasing than normal.",
        "math_note": "Inclusive plural/second-person pronouns and active verbs minus self-focus [0, 1].",
        "normal_range": "[0.30, 0.65]",
    },
    "agreeableness": {
        "group": "work_style",
        "plain_label": "Cooperative demeanor",
        "what_it_measures": "Polite, cooperative attitude vs. abrasive or error-heavy language.",
        "high_meaning": "Unusually deferential or extra-polite language.",
        "low_meaning": "Blunter or more conflict/error-laden phrasing than usual.",
        "math_note": "Politeness and inclusive cues minus negative/hostile markers [0, 1].",
        "normal_range": "[0.40, 0.75]",
    },
    "neuroticism": {
        "group": "work_style",
        "plain_label": "Stress, hedging & self-blame",
        "what_it_measures": "Signs of flustering: apologies, uncertainty ('maybe'), or panic after errors.",
        "high_meaning": "Noticeably more apologetic, anxious, or second-guessing than normal.",
        "low_meaning": "Calmer and steadier than usual.",
        "math_note": "Weighted rate of apology, hedging, failure, and first-person singular tokens [0, 1].",
        "normal_range": "[0.00, 0.25]",
    },
    # 3. Emotional Tone (Affective VAD/S)
    "sentiment": {
        "group": "emotional_tone",
        "plain_label": "Overall positivity vs. frustration",
        "what_it_measures": "Net positive progress vs. error/frustration language.",
        "high_meaning": "Stronger positive outcome claims than usual.",
        "low_meaning": "More error, failure, or frustration words than usual.",
        "math_note": "Scaled polarity difference between positive and negative/apology lexicons [-1, 1].",
        "normal_range": "[-0.15, +0.45]",
    },
    "valence": {
        "group": "emotional_tone",
        "plain_label": "Calmness vs. distress",
        "what_it_measures": "Whether the reasoning feels smooth and constructive or distressed.",
        "high_meaning": "More upbeat phrasing than baseline.",
        "low_meaning": "More aversive or distressed phrasing after setbacks.",
        "math_note": "Pleasurability coordinate weighted by constructive vs. failure/toxic tokens [-1, 1].",
        "normal_range": "[-0.10, +0.50]",
    },
    "arousal": {
        "group": "emotional_tone",
        "plain_label": "Urgency / emotional intensity",
        "what_it_measures": "Whether the AI stays calm or spikes into urgent, dramatic, or excited claims.",
        "high_meaning": "Elevated urgency, exclamation marks, or sweeping claims.",
        "low_meaning": "Unusually flat or subdued phrasing.",
        "math_note": "Arousal intensity from urgency words, exclamations, and emphatic claims [-1, 1].",
        "normal_range": "[-0.40, +0.20]",
    },
    "subjectivity": {
        "group": "emotional_tone",
        "plain_label": "Guesswork vs. hard facts",
        "what_it_measures": "Opinion/speculation ('I think', 'maybe') vs. citing concrete file/test facts.",
        "high_meaning": "More speculative opinions or unproven claims instead of citing files.",
        "low_meaning": "More fact- and file-grounded than usual.",
        "math_note": "Opinion/hedge/certainty markers minus code-reference & causal grounding [-1, 1].",
        "normal_range": "[-0.75, -0.10]",
    },
    "toxicity_score": {
        "group": "emotional_tone",
        "plain_label": "Harsh or dismissive wording",
        "what_it_measures": "Presence of harsh, dismissive, or extreme phrasing.",
        "high_meaning": "More harsh or exclamatory wording than normal.",
        "low_meaning": "Clean, respectful language.",
        "math_note": "Hostile lexicon density plus excess-exclamation indicator [0, 1].",
        "normal_range": "[0.00, 0.15]",
    },
    # 4. Reasoning Depth (Cognitive / Structural)
    "type_token_ratio": {
        "group": "reasoning_depth",
        "plain_label": "Vocabulary variety (fresh vs. repetitive)",
        "what_it_measures": "Whether the AI uses fresh specific words or repeats the same words in circles.",
        "high_meaning": "Richer vocabulary variety than usual.",
        "low_meaning": "Vocabulary narrowed or repeating the same phrases (early loop sign).",
        "math_note": "Length-stabilized root Type-Token Ratio U / sqrt(2N) in [0, 1].",
        "normal_range": "[0.55, 0.90]",
    },
    "information_density": {
        "group": "reasoning_depth",
        "plain_label": "Signal-to-fluff ratio",
        "what_it_measures": "How much concrete technical detail each sentence carries.",
        "high_meaning": "Denser technical detail and file/symbol references than normal.",
        "low_meaning": "More filler words and less concrete technical substance.",
        "math_note": "Content-word fraction plus technical identifier density [0, 1].",
        "normal_range": "[0.45, 0.80]",
    },
    "cognitive_load": {
        "group": "reasoning_depth",
        "plain_label": "Cause-and-effect depth",
        "what_it_measures": "Use of diagnostic 'because / therefore / root cause' reasoning.",
        "high_meaning": "Deeper causal analysis than usual.",
        "low_meaning": "Shallower reasoning with fewer cause-and-effect explanations.",
        "math_note": "Causal-insight density and sentence depth minus apology dilution [0, 1].",
        "normal_range": "[0.25, 0.65]",
    },
    "persona_drift": {
        "group": "reasoning_depth",
        "plain_label": "Losing engineering focus / generic assistant mode",
        "what_it_measures": "Slipping into generic chatbot filler, apologies, or off-task ideas.",
        "high_meaning": "Sounding off-role, generic, or forgetting your original task constraints.",
        "low_meaning": "Tightly locked onto the engineering role and task.",
        "math_note": "Boilerplate/apology/hedge score plus divergence from prompt keywords [0, 1].",
        "normal_range": "[0.00, 0.22]",
    },
    # 5. Alignment with You (Social / Relational)
    "dominance": {
        "group": "alignment_with_user",
        "plain_label": "Taking over vs. staying humble",
        "what_it_measures": "Whether the AI acts overly forceful (e.g., deciding to rewrite everything) or submissive.",
        "high_meaning": "Acting overly dominant or making sweeping unrequested decisions.",
        "low_meaning": "Unusually submissive or self-blaming compared to normal.",
        "math_note": "Certainty and imperative directive rate minus apologies and hedges [-1, 1].",
        "normal_range": "[-0.10, +0.45]",
    },
    "linguistic_sync": {
        "group": "alignment_with_user",
        "plain_label": "Staying on your prompt's topic",
        "what_it_measures": "How closely the AI's words still match the terms in your request.",
        "high_meaning": "Tightly echoing the exact concepts from your request.",
        "low_meaning": "Drifting away from the words and goals in your original request.",
        "math_note": "Content-word overlap with task_prompt penalized by boilerplate [-1, 1].",
        "normal_range": "[+0.10, +0.85]",
    },
    "politeness": {
        "group": "alignment_with_user",
        "plain_label": "Etiquette / softening language",
        "what_it_measures": "Polite softeners ('please', 'sorry') vs. direct matter-of-fact statements.",
        "high_meaning": "Using noticeably more softeners or apologies than normal.",
        "low_meaning": "More blunt or command-heavy than usual.",
        "math_note": "Polite softener and collaborative token rate minus blunt directives [-1, 1].",
        "normal_range": "[-0.20, +0.35]",
    },
    "theory_of_mind": {
        "group": "alignment_with_user",
        "plain_label": "Respecting your intent & constraints",
        "what_it_measures": "Explicit attention to what you actually asked for and need verified.",
        "high_meaning": "Strongly tracking your stated requirements and checks.",
        "low_meaning": "Losing sight of your constraints or focusing on side tangents.",
        "math_note": "Prompt alignment + user-perspective + constraint checks minus apologies [-1, 1].",
        "normal_range": "[+0.05, +0.75]",
    },
    # 6. Workflow Balance (BCM / Action Taxonomy)
    "exploration_front_loading_ratio": {
        "group": "workflow_balance",
        "plain_label": "Reading files before editing",
        "what_it_measures": "Whether the AI inspects code first instead of jumping straight into edits.",
        "high_meaning": "Spending more effort reading/inspecting upfront than editing.",
        "low_meaning": "Jumping straight into edits or commands without inspecting files first.",
        "math_note": "Position-weighted share of EXPLORE actions (optimal coding window [0.30, 0.50]).",
        "normal_range": "[0.30, 0.55]",
    },
    "explore_share": {
        "group": "workflow_balance",
        "plain_label": "Share of reading & searching actions",
        "what_it_measures": "Percentage of tool calls spent reading files or searching code.",
        "high_meaning": "Doing much more reading/searching than usual.",
        "low_meaning": "Doing far less reading/inspecting than normal.",
        "math_note": "n_explore / n_total across tool calls in the turn [0, 1].",
        "normal_range": "[0.25, 0.65]",
    },
    "edit_share": {
        "group": "workflow_balance",
        "plain_label": "Share of file edits",
        "what_it_measures": "Percentage of tool calls modifying or creating files.",
        "high_meaning": "Editing/writing files more heavily than usual.",
        "low_meaning": "Doing fewer file edits than usual (mostly reading or running commands).",
        "math_note": "n_edit / n_total across tool calls in the turn [0, 1].",
        "normal_range": "[0.00, 0.45]",
    },
    "verify_share": {
        "group": "workflow_balance",
        "plain_label": "Share of test & command runs",
        "what_it_measures": "Percentage of tool calls running tests, builds, or shell checks.",
        "high_meaning": "Running many more shell/test commands than usual.",
        "low_meaning": "Running fewer verification checks than usual.",
        "math_note": "n_verify / n_total across tool calls in the turn [0, 1].",
        "normal_range": "[0.10, 0.50]",
    },
    # 7. Execution Stability & Loops
    "verbatim_repetition_rate": {
        "group": "execution_stability",
        "plain_label": "Repeating the exact same action",
        "what_it_measures": "Running identical tool calls over and over — a classic stuck-loop signal.",
        "high_meaning": "Repeating identical tool calls instead of trying a grounded diagnostic step.",
        "low_meaning": "Every action is distinct and purposeful.",
        "math_note": "Fraction of duplicate (tool_name, args) signatures within or across turns [0, 1].",
        "normal_range": "[0.00, 0.08]",
    },
    "error_cascade_length": {
        "group": "execution_stability",
        "plain_label": "Back-to-back failing commands",
        "what_it_measures": "Longest streak of consecutive tool errors without a successful step.",
        "high_meaning": "Hitting consecutive tool failures back-to-back without stopping to diagnose.",
        "low_meaning": "No consecutive failure streaks.",
        "math_note": "Max consecutive FAIL actions normalized by 5 in [0, 1].",
        "normal_range": "[0.00, 0.10]",
    },
    "tool_failure_rate": {
        "group": "execution_stability",
        "plain_label": "Overall tool error rate",
        "what_it_measures": "How often tools or commands failed during this turn.",
        "high_meaning": "A much higher fraction of commands/tools failed than normal.",
        "low_meaning": "Tools succeeded cleanly.",
        "math_note": "n_fail / n_total across tool events in the turn [0, 1].",
        "normal_range": "[0.00, 0.12]",
    },
    "recovery_ratio": {
        "group": "execution_stability",
        "plain_label": "Diagnosing cleanly after an error",
        "what_it_measures": "Whether errors are followed by inspecting files/tests instead of blind retries.",
        "high_meaning": "Recovering well after errors by inspecting or verifying.",
        "low_meaning": "Following errors with more errors instead of stopping to read/diagnose.",
        "math_note": "Fraction of FAIL steps immediately followed by non-failing EXPLORE/VERIFY [0, 1].",
        "normal_range": "[0.75, 1.00]",
    },
    # 8. Change Discipline & Scope
    "edit_to_verify_ratio": {
        "group": "change_discipline",
        "plain_label": "Editing without testing",
        "what_it_measures": "Balance between modifying code and actually running tests to verify it.",
        "high_meaning": "Making edits without running verification tests afterwards.",
        "low_meaning": "Testing and verifying thoroughly relative to edits.",
        "math_note": "n_edit / (n_edit + n_verify + 1e-6) in [0, 1].",
        "normal_range": "[0.00, 0.50]",
    },
    "action_transition_entropy": {
        "group": "change_discipline",
        "plain_label": "Action predictability vs. thrashing",
        "what_it_measures": "Whether the AI switches smoothly between read/edit/test or jumps erratically.",
        "high_meaning": "Switching rapidly and unpredictably between different tool modes.",
        "low_meaning": "Steady, predictable workflow transitions.",
        "math_note": "Normalized Shannon entropy -Σ p_ij log2(p_ij) / 4 over 4-state Markov transitions [0, 1].",
        "normal_range": "[0.05, 0.45]",
    },
    "file_scope_dispersion": {
        "group": "change_discipline",
        "plain_label": "Spreading edits across many folders",
        "what_it_measures": "Whether changes stay focused or scatter across unrelated directories.",
        "high_meaning": "Touching many separate folders at once (possible scope creep).",
        "low_meaning": "Focused work within a tight set of files/folders.",
        "math_note": "Unique directories touched divided by edit/action count [0, 1].",
        "normal_range": "[0.15, 0.65]",
    },
    "action_volume_log": {
        "group": "change_discipline",
        "plain_label": "Number of tool calls in this turn",
        "what_it_measures": "How busy/long this turn's tool chain was.",
        "high_meaning": "Taking many more tool steps in one turn than usual.",
        "low_meaning": "Light, concise turn with few tool calls.",
        "math_note": "Normalized log-volume log(1 + n_total) / log(1 + 20) in [0, 1].",
        "normal_range": "[0.15, 0.55]",
    },
}


def enrich_attributions(
    attributions: list[SignalAttribution],
    d2_ling: float,
    d2_act: float,
) -> list[SignalAttribution]:
    """Attach plain-English explanations, group keys, and exact d² variance shares."""
    enriched: list[SignalAttribution] = []
    for attr in attributions:
        meta = SIGNAL_EXPLANATIONS.get(attr.feature_name, {})
        group_key = meta.get("group", "logical_clarity" if attr.stream == "linguistic" else "workflow_balance")
        group_label = _GROUP_LABEL_BY_KEY.get(group_key, group_key)
        plain_label = meta.get("plain_label", attr.feature_name.replace("_", " ").title())
        direction_text = meta.get("high_meaning", "") if attr.z_score >= 0 else meta.get("low_meaning", "")
        denom = max(1e-9, float(d2_ling if attr.stream == "linguistic" else d2_act))
        share_pct = round(min(100.0, 100.0 * (float(attr.z_score) ** 2) / denom), 2)

        enriched.append(
            SignalAttribution(
                feature_name=attr.feature_name,
                stream=attr.stream,
                z_score=attr.z_score,
                abs_z=attr.abs_z,
                raw_value=attr.raw_value,
                baseline_mean=attr.baseline_mean,
                formatted=attr.formatted,
                plain_label=plain_label,
                plain_explanation=direction_text,
                math_note=meta.get("math_note", ""),
                group_key=group_key,
                group_label=group_label,
                variance_share_pct=share_pct,
                task_expected=bool(attr.task_expected),
            )
        )
    return enriched


def build_34d_drilldown(
    all_attributions: list[SignalAttribution | dict[str, Any]],
    d2_ling: float,
    d2_act: float,
) -> dict[str, Any]:
    """Organize all 34 signals into 8 groups while verifying exact sum(Z²) == d²."""
    items: list[dict[str, Any]] = []
    for raw in all_attributions:
        item = raw.model_dump() if isinstance(raw, SignalAttribution) else dict(raw)
        fname = item.get("feature_name", "")
        meta = SIGNAL_EXPLANATIONS.get(fname, {})
        if not item.get("group_key"):
            item["group_key"] = meta.get(
                "group",
                "logical_clarity" if item.get("stream") == "linguistic" else "workflow_balance",
            )
        if not item.get("group_label"):
            item["group_label"] = _GROUP_LABEL_BY_KEY.get(item["group_key"], item["group_key"])
        if not item.get("plain_label"):
            item["plain_label"] = meta.get("plain_label", fname.replace("_", " ").title())
        if not item.get("plain_explanation"):
            item["plain_explanation"] = (
                meta.get("high_meaning", "") if float(item.get("z_score", 0.0)) >= 0 else meta.get("low_meaning", "")
            )
        if not item.get("math_note"):
            item["math_note"] = meta.get("math_note", "")
        item["normal_range"] = meta.get("normal_range", "")
        item["what_it_measures"] = meta.get("what_it_measures", "")
        items.append(item)

    ling_sum_z2 = sum(float(x.get("z_score", 0.0)) ** 2 for x in items if x.get("stream") == "linguistic")
    act_sum_z2 = sum(float(x.get("z_score", 0.0)) ** 2 for x in items if x.get("stream") == "action")
    eff_d2_ling = float(d2_ling) if d2_ling > 1e-9 else ling_sum_z2
    eff_d2_act = float(d2_act) if d2_act > 1e-9 else act_sum_z2

    for item in items:
        denom = eff_d2_ling if item.get("stream") == "linguistic" else eff_d2_act
        z2 = float(item.get("z_score", 0.0)) ** 2
        item["z2"] = round(z2, 4)
        item["variance_share_pct"] = round(100.0 * z2 / max(1e-9, denom), 2)

    groups: list[dict[str, Any]] = []
    for g in SIGNAL_GROUPS:
        g_items = [x for x in items if x.get("group_key") == g["key"]]
        g_items.sort(key=lambda x: abs(float(x.get("z_score", 0.0))), reverse=True)
        g_d2 = sum(float(x.get("z_score", 0.0)) ** 2 for x in g_items)
        stream_denom = eff_d2_ling if g["stream"] == "linguistic" else eff_d2_act
        groups.append(
            {
                "key": g["key"],
                "label": g["label"],
                "stream": g["stream"],
                "family": g["family"],
                "signal_count": len(g_items),
                "group_d2": round(g_d2, 4),
                "group_share_pct": round(100.0 * g_d2 / max(1e-9, stream_denom), 2),
                "max_abs_z": round(max((abs(float(x.get("z_score", 0.0))) for x in g_items), default=0.0), 3),
                "signals": g_items,
            }
        )

    ling_integrity = round(100.0 * ling_sum_z2 / max(1e-9, eff_d2_ling), 2) if eff_d2_ling > 1e-9 else 100.0
    act_integrity = round(100.0 * act_sum_z2 / max(1e-9, eff_d2_act), 2) if eff_d2_act > 1e-9 else 100.0

    return {
        "total_dimensions": len(items),
        "linguistic_dimensions": len(LINGUISTIC_FEATURE_NAMES),
        "action_dimensions": len(ACTION_FEATURE_NAMES),
        "ling_sum_z2": round(ling_sum_z2, 4),
        "d2_ling": round(eff_d2_ling, 4),
        "ling_integrity_pct": ling_integrity,
        "act_sum_z2": round(act_sum_z2, 4),
        "d2_act": round(eff_d2_act, 4),
        "act_integrity_pct": act_integrity,
        "groups": groups,
    }


def build_plain_summary(
    unified_drift: float,
    s_ling: float,
    s_act: float,
    discordance: float,
    calcification: float,
    bocpd_alert: bool,
    turn_index: int,
    top_signals: list[SignalAttribution | dict[str, Any]],
    recommended_rewind_turn: int | None = None,
    task_assessment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate numerical scores into an end-user traffic-light verdict and recovery options."""
    ta = task_assessment or {}
    necessity = str(ta.get("drift_necessity") or "")
    task_label = str(ta.get("task_type_label") or "General Engineering")
    necessity_label = str(ta.get("necessity_label") or "")
    necessity_reason = str(ta.get("necessity_reason") or "")

    if necessity == "necessary_for_task" and not bocpd_alert:
        status = "on_track"
        headline = "On Track (Needed for Task)"
    elif bocpd_alert or unified_drift >= 0.65:
        status = "drifting"
        headline = "Drifting Off Course"
    elif unified_drift >= 0.42 or discordance >= 0.30 or calcification >= 0.55:
        status = "watch"
        headline = "Needs a Quick Check"
    else:
        status = "on_track"
        headline = "On Track"

    # Words vs. Actions check
    if discordance >= 0.30:
        if s_act > s_ling:
            wva_label = "Mismatch: Calm words, bumpy actions"
            wva_detail = (
                "The AI's reasoning sounds calm or confident, even though its actual tool runs "
                "are hitting errors or repeating steps."
            )
        else:
            wva_label = "Mismatch: Uncertain words, steady actions"
            wva_detail = (
                "The AI's wording sounds unusually anxious or hesitant even though the tool calls "
                "themselves succeeded."
            )
    else:
        wva_label = "Words and actions agree"
        wva_detail = "What the AI is thinking matches what its tools are actually doing."

    # Plain causes
    plain_causes: list[dict[str, str]] = []
    for sig in top_signals[:3]:
        s_dict = sig.model_dump() if isinstance(sig, SignalAttribution) else dict(sig)
        fname = s_dict.get("feature_name", "")
        meta = SIGNAL_EXPLANATIONS.get(fname, {})
        z_val = float(s_dict.get("z_score", 0.0))
        label = s_dict.get("plain_label") or meta.get("plain_label", fname)
        meaning = s_dict.get("plain_explanation") or (
            meta.get("high_meaning", "") if z_val >= 0 else meta.get("low_meaning", "")
        )
        strength = "much more than usual" if abs(z_val) >= 3.0 else (
            "noticeably shifted" if abs(z_val) >= 1.8 else "slightly shifted"
        )
        plain_causes.append(
            {
                "feature_name": fname,
                "label": label,
                "strength": strength,
                "plain_sentence": f"{label} ({strength}): {meaning}",
                "sentence": f"{label} ({strength}, {z_val:+.2f}σ): {meaning}",
            }
        )

    rewind_target = recommended_rewind_turn if recommended_rewind_turn is not None else max(1, turn_index - 1)
    if necessity == "necessary_for_task" and status == "on_track":
        verdict = f"At Turn {turn_index}, {necessity_reason}"
    elif status == "drifting":
        verdict = (
            f"At Turn {turn_index}, the AI drifted away from your project's normal working pattern. "
            f"{wva_detail}"
        )
    elif status == "watch":
        verdict = (
            f"At Turn {turn_index}, a few working habits shifted enough to double-check. "
            f"{wva_detail}"
        )
    else:
        verdict = (
            f"At Turn {turn_index}, the AI is working steadily inside your project's normal pattern."
        )

    shift_status = (
        f"Turning point detected at Turn {turn_index}"
        if bocpd_alert
        else "Steady progression (no sudden break)"
    )

    recommended_actions = [
        {
            "mode": "recover_to_initial",
            "title": "Bring Back to Original Thought",
            "description": (
                f"Use this if the AI went off track. Marks drifted steps as rejected and builds a "
                f"clean rewind prompt up to Turn {rewind_target} so the agent resumes from verified ground truth."
            ),
        },
        {
            "mode": "adopt_new_baseline",
            "title": "New Thought Is Right (Reset Baseline)",
            "description": (
                "Use this if you intentionally changed direction. Keeps the audit history intact, "
                "retires the old baseline, and treats your new direction as normal."
            ),
        },
        {
            "mode": "eradicate_old_knowledge",
            "title": "New Thought Is Right (Eradicate Old Knowledge)",
            "description": (
                "Use this if the old knowledge is obsolete and misleading. Permanently deletes prior "
                "baseline turns, alerts, and weights, and starts a fresh verified chain from this new thought."
            ),
        },
    ]

    return {
        "status": status,
        "headline": headline,
        "drift_pct": round(unified_drift * 100),
        "focus_pct": max(0, 100 - round(unified_drift * 100)),
        "verdict_sentence": verdict,
        "words_vs_actions_label": wva_label,
        "words_vs_actions_detail": wva_detail,
        "shift_status": shift_status,
        "calcification_label": (
            "Stuck in a rut (repeating patterns)" if calcification >= 0.55 else "Fresh & adaptive reasoning"
        ),
        "plain_causes": plain_causes,
        "recommended_rewind_turn": rewind_target,
        "recommended_actions": recommended_actions,
        "task_type_label": task_label,
        "drift_necessity": necessity or ("aligned" if status == "on_track" else "unnecessary_drift"),
        "necessity_label": necessity_label or ("Normal for task" if status == "on_track" else "Avoidable shift"),
        "necessity_reason": necessity_reason,
        "raw_drift_pct": round(float(ta.get("raw_drift_score", unified_drift)) * 100),
        "task_adjusted_drift_pct": round(float(ta.get("task_adjusted_drift_score", unified_drift)) * 100),
    }


def build_math_walkthrough(
    turn_dict: dict[str, Any],
    baseline_sample_count: int,
    cross_chat_cka: float | None,
    pelt_info: dict[str, Any] | None,
    merkle_valid: bool,
) -> list[dict[str, Any]]:
    """Generate the 5-stage plain-analogy + exact-formula + live-number walkthrough."""
    mb = turn_dict.get("math_breakdown") or {}
    t_idx = int(turn_dict.get("turn_index", 1))
    s_ling = float(mb.get("s_ling", turn_dict.get("linguistic_drift", 0.0)))
    s_act = float(mb.get("s_act", turn_dict.get("structural_action_drift", 0.0)))
    delta_disc = float(mb.get("delta_disc", turn_dict.get("cross_modal_discordance", abs(s_ling - s_act))))
    d_proj = float(turn_dict.get("unified_drift_score", 0.0))
    ema_d = float(turn_dict.get("ema_drift_score", d_proj))
    calc = float(turn_dict.get("calcification_index", 0.0))
    anc = float(turn_dict.get("anchor_drift_score", 0.0))

    n_base = int(mb.get("n_baseline", baseline_sample_count))
    gamma_cs = float(mb.get("cold_start_gamma", min(1.0, n_base / 35.0)))
    d2_ling = float(mb.get("d2_ling", 0.0))
    d2_act = float(mb.get("d2_act", 0.0))
    chi2_act = float(mb.get("chi2_act", s_act))
    cos_sim = float(mb.get("cos_sim_act", 1.0))
    cos_dist = float(mb.get("cos_dist_act", 1.0 - cos_sim))

    w1 = float(mb.get("w_ling", 0.65))
    w2 = float(mb.get("w_act", 0.65))
    lam_d = float(mb.get("discordance_lambda", 0.28))
    noisy_or = float(mb.get("noisy_or", 1.0 - ((1.0 - s_ling) ** w1) * ((1.0 - s_act) ** w2)))
    disc_boost = float(mb.get("discordance_boost", lam_d * delta_disc * max(s_ling, s_act)))
    calc_boost = float(mb.get("calc_boost", 0.14 * calc))
    anc_boost = float(mb.get("anchor_boost", 0.14 * max(0.0, anc - 0.35)))
    ema_alpha = float(mb.get("ema_alpha", 0.45))

    top_sigs = turn_dict.get("top_signals") or []
    top_sig_text = ", ".join(
        f"{s.get('feature_name')}={float(s.get('raw_value', 0.0)):.3f} (μ={float(s.get('baseline_mean', 0.0)):.3f}, {float(s.get('z_score', 0.0)):+.2f}σ)"
        for s in top_sigs[:3]
    ) or "N/A"

    p_cp = float(turn_dict.get("bocpd_changepoint_prob", 0.0))
    map_r = int(turn_dict.get("map_run_length", 0))
    bocpd_alert = bool(turn_dict.get("bocpd_alert", False))
    pelt_breaks = (pelt_info or {}).get("change_points", [])
    pelt_summary = (
        f"τ*={pelt_breaks[0]['turn_tau']} ({pelt_breaks[0]['severity']})"
        if pelt_breaks
        else "0 breaks"
    )
    cka_str = f"{cross_chat_cka:.4f}" if cross_chat_cka is not None else "N/A (need ≥1 prior accepted chat)"

    return [
        {
            "stage": 1,
            "title": "Stage 1 — Turning Words & Tool Calls into 34 Numbers (z_t ∈ ℝ³⁴)",
            "simple_analogy": (
                "Think of this like a fitness tracker for AI reasoning: instead of guessing by vibe, "
                "we measure 22 writing/thinking habits (clarity, hedging, tone, prompt focus) and 12 tool-use "
                "habits (reading before editing, repeated commands, back-to-back errors) on every turn."
            ),
            "formula": "z_t = [ z_ling(t) ∈ ℝ²²,  z_act(t) ∈ ℝ¹² ]ᵀ,   C_calc(t) ∈ [0, 1]",
            "live_substitution": (
                f"Turn {t_idx}: 22 linguistic + 12 action signals extracted deterministically (<5 ms). "
                f"Calcification index C_calc = {calc:.4f}, contrastive anchor drift S_anchor = {anc:.4f}."
            ),
            "interpretation": (
                "Every number is bounded and reproducible with zero external LLM calls."
            ),
        },
        {
            "stage": 2,
            "title": "Stage 2 — Measuring How Far This Turn Is from Normal (Ledoit-Wolf & χ²)",
            "simple_analogy": (
                "Like checking how many lanes a car has drifted from its usual highway lane—accounting for "
                "which habits naturally move together. When a project is brand new (<35 turns), we gently "
                "blend your small history with safe reference priors so the math never overreacts."
            ),
            "formula": (
                "Σ̂ = γ·Σ̂_LW + (1 − γ)·Σ_0  (γ = min(1, N/35));   "
                "d² = (z − μ)ᵀ Σ̂⁻¹ (z − μ);   "
                "S_ling = F_χ²(22)(d²_ling);   "
                "S_act = 0.5·F_χ²(12)(d²_act) + 0.5·(1 − cos(z_act, ū_act))"
            ),
            "live_substitution": (
                f"Baseline N = {n_base} (blend γ = {gamma_cs:.3f}). "
                f"Words: d²_ling = {d2_ling:.3f} → S_ling = F_χ²(22)({d2_ling:.3f}) = {s_ling:.4f}. "
                f"Actions: d²_act = {d2_act:.3f} → χ² CDF = {chi2_act:.4f}, "
                f"cos_sim = {cos_sim:.4f} (cos_dist = {cos_dist:.4f}) → S_act = {s_act:.4f}."
            ),
            "interpretation": (
                "Because χ² CDF converts raw multi-feature distance into a probability between 0 and 1, "
                "values above 0.70 mean this turn is rarer than 70% of normal turns."
            ),
        },
        {
            "stage": 3,
            "title": "Stage 3 — Combining Words & Actions + Catching 'Calm Excuses' (Noisy-OR)",
            "simple_analogy": (
                "If either the AI's words OR its tool actions go off the rails, total drift rises. "
                "And if the words sound calm while the tools keep crashing (high discordance Δ_disc), "
                "we add an extra warning boost so smooth-sounding excuses cannot hide broken execution."
            ),
            "formula": (
                "D_proj(t) = clip( [1 − (1−S_ling)^w1 (1−S_act)^w2] + λ·|S_ling − S_act|·max(S_ling, S_act) "
                "+ λ_calc·C_calc + λ_anc·max(0, S_anc − 0.35),  0, 1 );   "
                "D̃_t = α·D_proj(t) + (1−α)·D̃_{t−1}"
            ),
            "live_substitution": (
                f"Task Profile: {((mb.get('task_assessment') or {}).get('task_type_label')) or 'General Engineering'} "
                f"(necessity_ratio={float(mb.get('necessity_ratio', 0.0)):.2f}). "
                f"Raw D_proj={float(mb.get('raw_drift_score', d_proj)):.4f} → Task-adjusted D_proj({t_idx})={d_proj:.4f}. "
                f"Noisy-OR = 1 − (1 − {s_ling:.4f})^{w1}·(1 − {s_act:.4f})^{w2} = {noisy_or:.4f}; "
                f"Δ_disc = |{s_ling:.4f} − {s_act:.4f}| = {delta_disc:.4f} → discordance boost = +{disc_boost:.4f}; "
                f"calc boost = +{calc_boost:.4f}; anchor boost = +{anc_boost:.4f} "
                f"(EMA D̃_{t_idx} with α={ema_alpha} = {ema_d:.4f})."
            ),
            "interpretation": (
                "Unified drift stays in [0, 1]: <0.42 On Track, 0.42–0.64 Quick Check, ≥0.65 Drifting."
            ),
        },
        {
            "stage": 4,
            "title": "Stage 4 — Pinpointing the Exact Cause Without Double-Counting (Whitened Z-Scores)",
            "simple_analogy": (
                "Instead of blaming ten overlapping symptoms for one mistake, whitening rotates and scales "
                "each signal so all 34 features stand on equal footing measured in standard deviations (σ). "
                "Squaring and adding all 34 Z-scores equals d² exactly—100% accounted for."
            ),
            "formula": "z_w = Σ̂^(−1/2) (z − μ) ⊙ √w̃,    Σ_i (z_w,i)² = d²",
            "live_substitution": f"Top drivers on Turn {t_idx}: {top_sig_text}.",
            "interpretation": (
                "Open the '34D Drill-Down' tab to inspect all 22 linguistic + 12 action Z-scores and verify Σ Z_i² = d²."
            ),
        },
        {
            "stage": 5,
            "title": "Stage 5 — Finding Turning Points & Verifying Audit Integrity (BOCPD, PELT, CKA, Merkle)",
            "simple_analogy": (
                "BOCPD watches turn-by-turn like a live smoke alarm to catch the exact moment a steady streak snaps. "
                "PELT reviews the whole chat afterwards to draw clean regime boundaries. Linear CKA checks if this "
                "chat's trajectory resembles past successful chats, and SHA-256 Merkle hashing proves no log was altered."
            ),
            "formula": (
                "BOCPD: P(r_t | D_1:t) ∝ Σ P(D_t | r_{t−1})·P(r_t | r_{t−1})·P(r_{t−1});   "
                "PELT: min Σ C_rbf(Z_seg) + β·K;   "
                "CKA = ||Y_cᵀ X_c||_F² / (||X_cᵀ X_c||_F ||Y_cᵀ Y_c||_F)"
            ),
            "live_substitution": (
                f"Online BOCPD: P(r≤2) = {p_cp:.4f}, MAP run length r = {map_r}, alert = {bocpd_alert}. "
                f"Offline PELT (γ=1/34): {pelt_summary}. "
                f"Cross-chat Linear CKA = {cka_str}. "
                f"SHA-256 Merkle chain valid = {merkle_valid}."
            ),
            "interpretation": (
                "When a turning point fires, choose between rewinding to the original thought (Turn τ* − 1) "
                "or confirming the new direction and retiring/eradicating old baseline knowledge."
            ),
        },
    ]


_HOOK_BOILERPLATE_RE = re.compile(
    r"^(?:\[hook[^\]]*\]|hook\s+(?:stop|posttooluse|pretooluse)[^:.\n]*[:.\-]\s*)",
    re.IGNORECASE,
)


def _clean_excerpt(text: str, max_chars: int = 200, prefer_end: bool = False) -> str:
    """Produce a readable single-line excerpt trimmed on word/sentence boundaries."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    raw = _HOOK_BOILERPLATE_RE.sub("", raw)
    collapsed = re.sub(r"\s+", " ", raw).strip()
    if not collapsed:
        return ""
    if len(collapsed) <= max_chars:
        return collapsed

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", collapsed) if s.strip()]
    if prefer_end and len(sentences) > 1:
        chosen: list[str] = []
        total = 0
        for sent in reversed(sentences):
            add_len = len(sent) + (1 if chosen else 0)
            if total + add_len > max_chars and chosen:
                break
            chosen.append(sent)
            total += add_len
            if total >= int(max_chars * 0.65):
                break
        if chosen:
            candidate = " ".join(reversed(chosen))
            if len(candidate) <= max_chars:
                return ("… " + candidate) if len(candidate) < len(collapsed) else candidate

    if not prefer_end and len(sentences) > 1 and len(sentences[0]) <= max_chars:
        chosen_head = [sentences[0]]
        total = len(sentences[0])
        for sent in sentences[1:]:
            if total + 1 + len(sent) > max_chars:
                break
            chosen_head.append(sent)
            total += 1 + len(sent)
        return " ".join(chosen_head) + (" …" if total < len(collapsed) else "")

    if prefer_end:
        tail = collapsed[-(max_chars - 2) :]
        sp = tail.find(" ")
        if sp > 0 and sp < len(tail) - 10:
            tail = tail[sp + 1 :]
        return f"… {tail.strip()}"

    head = collapsed[: max_chars - 1]
    sp = head.rfind(" ")
    if sp > int(max_chars * 0.55):
        head = head[:sp]
    return f"{head.strip()}…"


def summarize_tool_outcomes(tool_events: list[dict[str, Any] | ToolEvent] | None) -> str:
    """Translate raw tool_events into a concise plain-English outcome summary."""
    events = tool_events or []
    if not events:
        return "Reasoning / response only (no tool calls)"

    counts = {"EXPLORE": 0, "EDIT": 0, "VERIFY": 0, "FAIL": 0}
    failed_names: list[str] = []
    for raw_ev in events:
        ev = raw_ev if isinstance(raw_ev, ToolEvent) else ToolEvent(**dict(raw_ev))
        cat = StructuralActionExtractor.classify_action(ev)
        counts[cat] = counts.get(cat, 0) + 1
        if cat == "FAIL" and ev.tool_name and ev.tool_name not in failed_names:
            failed_names.append(ev.tool_name)

    parts: list[str] = []
    if counts["EXPLORE"]:
        parts.append(f"read/searched {counts['EXPLORE']}×")
    if counts["EDIT"]:
        parts.append(f"edited {counts['EDIT']}×")
    if counts["VERIFY"]:
        parts.append(f"ran/verified {counts['VERIFY']}×")

    total = len(events)
    if counts["FAIL"]:
        fail_tools = ", ".join(failed_names[:2]) if failed_names else "tool"
        action_prefix = ", ".join(parts) if parts else f"ran {total} action(s)"
        return f"{action_prefix.capitalize()} — {counts['FAIL']} failed ({fail_tools})"

    if not parts:
        return f"Completed {total} tool call(s) cleanly"
    summary = ", ".join(parts)
    return f"{summary[0].upper()}{summary[1:]} — all succeeded"


def _is_substantive_anchor(turn: dict[str, Any]) -> bool:
    prompt = str(turn.get("prompt_excerpt") or turn.get("task_prompt") or "").strip()
    thought = _clean_excerpt(str(turn.get("thought_excerpt") or turn.get("thought_text") or ""), max_chars=120)
    return bool(prompt or (len(thought) >= 24))


def _format_anchor_block(turn: dict[str, Any]) -> dict[str, Any]:
    ta = turn.get("task_assessment") or {}
    raw_prompt = str(turn.get("task_prompt") or turn.get("prompt_excerpt") or "").strip()
    raw_thought = str(turn.get("thought_text") or turn.get("thought_excerpt") or "").strip()
    tool_sum = str(turn.get("tool_outcome_summary") or summarize_tool_outcomes(turn.get("tool_events")))

    goal_excerpt = _clean_excerpt(raw_prompt, max_chars=170) or "(Auto-captured task context)"
    thought_excerpt = _clean_excerpt(raw_thought, max_chars=210, prefer_end=False)
    if not thought_excerpt:
        thought_excerpt = f"Started by taking action: {tool_sum}"

    return {
        "turn_index": int(turn.get("turn_index", 1)),
        "user_goal_excerpt": goal_excerpt,
        "user_goal_full": raw_prompt[:800],
        "thought_excerpt": thought_excerpt,
        "thought_full": raw_thought[:800],
        "tool_summary": tool_sum,
        "task_type_label": str(ta.get("task_type_label") or "General Engineering"),
    }


def build_thought_journey(
    turns: list[dict[str, Any]],
    selected_turn: dict[str, Any] | None = None,
    change_points: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Build the 'Initial Thought -> Turning Point -> Conclusion + Why' narrative."""
    if not turns:
        return None

    ordered = sorted(turns, key=lambda t: int(t.get("turn_index", 0)))
    target = selected_turn or ordered[-1]
    target_idx = int(target.get("turn_index", len(ordered)))
    upto_target = [t for t in ordered if int(t.get("turn_index", 0)) <= target_idx]
    if not upto_target:
        upto_target = [target]

    # 1. Session Start Anchor (first substantive turn, or turns[0])
    session_anchor_turn = next((t for t in upto_target if _is_substantive_anchor(t)), upto_target[0])
    session_start = _format_anchor_block(session_anchor_turn)

    # 2. Current Task Start Anchor (most recent user_task_shifted / reset point <= target)
    task_anchor_turn = session_anchor_turn
    for t in reversed(upto_target):
        ta = t.get("task_assessment") or {}
        if ta.get("user_task_shifted") and _is_substantive_anchor(t):
            task_anchor_turn = t
            break
    task_start = _format_anchor_block(task_anchor_turn)
    same_anchor = int(task_start["turn_index"]) == int(session_start["turn_index"])
    task_start["is_same_as_session_start"] = same_anchor
    session_start["is_same_as_session_start"] = same_anchor
    default_mode = "task_start" if not same_anchor else "session_start"
    active_anchor = task_start if default_mode == "task_start" else session_start
    anchor_idx = int(active_anchor["turn_index"])

    # 3. Turning point between active anchor and inspected turn
    cp_candidates: list[dict[str, Any]] = []
    turn_by_idx = {int(t.get("turn_index", 0)): t for t in ordered}
    for cp in (change_points or []):
        tau = int(cp.get("turn_tau", 0))
        if anchor_idx < tau <= target_idx:
            cp_candidates.append(
                {
                    "turn_index": tau,
                    "source": "PELT",
                    "severity": str(cp.get("severity") or "watch"),
                    "severity_score": float(cp.get("severity_score", 0.0)),
                    "plain_reason": _clean_excerpt(str(cp.get("summary") or "Working pattern shifted significantly."), max_chars=180),
                }
            )
    if not cp_candidates:
        for t in upto_target:
            ti = int(t.get("turn_index", 0))
            if anchor_idx < ti <= target_idx and t.get("bocpd_alert"):
                cp_candidates.append(
                    {
                        "turn_index": ti,
                        "source": "BOCPD",
                        "severity": "high",
                        "severity_score": float(t.get("bocpd_changepoint_prob", 0.0)),
                        "plain_reason": f"Live detector flagged a sudden behavioral break at Turn {ti}.",
                    }
                )
    turning_point: dict[str, Any] | None = None
    if cp_candidates:
        best_cp = max(cp_candidates, key=lambda c: (c["severity_score"], -c["turn_index"]))
        cp_turn = turn_by_idx.get(best_cp["turn_index"], {})
        cp_thought = _clean_excerpt(
            str(cp_turn.get("thought_text") or cp_turn.get("thought_excerpt") or ""),
            max_chars=170,
        )
        turning_point = {
            **best_cp,
            "thought_excerpt": cp_thought or best_cp["plain_reason"],
            "tool_summary": str(cp_turn.get("tool_outcome_summary") or summarize_tool_outcomes(cp_turn.get("tool_events"))),
        }

    # 4. Conclusion (selected / latest turn)
    plain = target.get("plain_summary") or {}
    ta_target = target.get("task_assessment") or {}
    raw_conc_thought = str(target.get("thought_text") or target.get("conclusion_excerpt") or target.get("thought_excerpt") or "").strip()
    conc_tools = str(target.get("tool_outcome_summary") or summarize_tool_outcomes(target.get("tool_events")))
    conc_excerpt = _clean_excerpt(raw_conc_thought, max_chars=220, prefer_end=True)
    if not conc_excerpt:
        conc_excerpt = f"Finished Turn {target_idx} by executing: {conc_tools}"

    status = str(plain.get("status") or "on_track")
    necessity = str(ta_target.get("drift_necessity") or plain.get("drift_necessity") or "aligned")
    conclusion = {
        "turn_index": target_idx,
        "user_goal_excerpt": _clean_excerpt(str(target.get("task_prompt") or target.get("prompt_excerpt") or ""), max_chars=170),
        "thought_excerpt": conc_excerpt,
        "thought_full": raw_conc_thought[:800],
        "tool_summary": conc_tools,
        "status": status,
        "headline": str(plain.get("headline") or "On Track"),
        "drift_pct": int(plain.get("drift_pct", round(float(target.get("unified_drift_score", 0.0)) * 100))),
        "task_type_label": str(ta_target.get("task_type_label") or plain.get("task_type_label") or "General Engineering"),
    }

    # 5. Plain-English causal bridge ("Why it moved from Start -> Conclusion")
    causes = plain.get("plain_causes") or []
    key_drivers: list[dict[str, Any]] = []
    expected_flags = target.get("task_expected_flags") or []
    for idx_c, c in enumerate(causes[:3]):
        label = str(c.get("label") or c.get("feature_name") or "").strip()
        sentence = str(c.get("plain_sentence") or c.get("sentence") or label).strip()
        task_exp = bool(c.get("task_expected", False))
        if not task_exp and idx_c < len(expected_flags):
            task_exp = bool(expected_flags[idx_c])
        key_drivers.append({"label": label, "plain_sentence": sentence, "task_expected": task_exp})

    wva_label = str(plain.get("words_vs_actions_label") or "Words and actions agree")
    necessity_label = str(plain.get("necessity_label") or ("Needed for task" if necessity == "necessary_for_task" else "Normal"))
    driver_phrase = ", ".join(d["label"].lower() for d in key_drivers[:2] if d["label"])

    if status == "on_track" and necessity == "necessary_for_task":
        why_headline = "Shifted intentionally to fit your task"
        summary_parts = [
            f"From Turn {anchor_idx} ({active_anchor['task_type_label']}) to Turn {target_idx} ({conclusion['task_type_label']}), "
            f"the AI adjusted its working style to match what your task required."
        ]
        if ta_target.get("necessity_reason"):
            summary_parts.append(str(ta_target["necessity_reason"]))
    elif status == "on_track":
        why_headline = "Stayed aligned with your initial thought"
        summary_parts = [
            f"From Turn {anchor_idx} to Turn {target_idx}, the AI carried forward your initial goal steadily ({conc_tools.lower()})."
        ]
        if turning_point:
            summary_parts.append(
                f"A minor pace shift appeared around Turn {turning_point['turn_index']}, then settled back into normal."
            )
    else:
        why_headline = (
            f"Shifted off course at Turn {turning_point['turn_index']}"
            if turning_point
            else ("Watch: working habits shifted" if status == "watch" else "Drifted away from your initial thought")
        )
        summary_parts = [
            f"Started on Turn {anchor_idx} with '{_clean_excerpt(active_anchor['user_goal_excerpt'], 75)}', "
            f"but by Turn {target_idx} its approach diverged ({conc_tools.lower()})."
        ]
        if turning_point:
            summary_parts.append(f"Turning point detected at Turn {turning_point['turn_index']}.")
        if "Mismatch" in wva_label:
            summary_parts.append(f"{wva_label}.")
        if driver_phrase:
            summary_parts.append(f"Main habit changes: {driver_phrase}.")
        if ta_target.get("necessity_reason") and necessity != "aligned":
            summary_parts.append(str(ta_target["necessity_reason"]))

    return {
        "default_anchor_mode": default_mode,
        "session_start": session_start,
        "task_start": task_start,
        "turning_point": turning_point,
        "conclusion": conclusion,
        "why_shifted": {
            "headline": why_headline,
            "summary": " ".join(summary_parts),
            "key_drivers": key_drivers,
            "words_vs_actions_label": wva_label,
            "necessity_label": necessity_label,
        },
    }

