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
    strip_prompt_wrappers,
)
from .models import SignalAttribution, ToolEvent

_FEATURE_INDEX_BY_NAME: dict[str, int] = {name: idx for idx, name in enumerate(ALL_FEATURE_NAMES)}

SIGNAL_GROUPS: tuple[dict[str, str], ...] = (
    {"key": "logical_clarity", "label": "1. Logical Clarity", "stream": "linguistic", "family": "Clarity & Tone"},
    {"key": "work_style", "label": "2. Work Style & Discipline", "stream": "linguistic", "family": "Work Style"},
    {"key": "emotional_tone", "label": "3. Emotional Tone", "stream": "linguistic", "family": "Emotional Tone"},
    {"key": "reasoning_depth", "label": "4. Reasoning Depth", "stream": "linguistic", "family": "Reasoning Depth"},
    {"key": "alignment_with_user", "label": "5. Alignment with You", "stream": "linguistic", "family": "User Alignment"},
    {"key": "workflow_balance", "label": "6. Workflow Balance", "stream": "action", "family": "Tool Action Mix"},
    {"key": "execution_stability", "stream": "action", "label": "7. Execution Stability & Loops", "family": "Loops & Error Streaks"},
    {"key": "change_discipline", "stream": "action", "label": "8. Change Discipline & Scope", "family": "Edit Discipline & Scope"},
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
        "low_meaning": "More defensive, caveat-heavy, or apologetic wording than normal.",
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
        "plain_label": "Hedging, caveats & self-correction",
        "what_it_measures": "Extra hedging ('maybe', 'probably'), caveats, or repeated apologies after tool errors.",
        "high_meaning": "Noticeably more hedging, caveats, or repeated self-corrections than normal.",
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


_CTX_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "our", "are", "was", "were",
        "have", "has", "had", "will", "would", "could", "should", "can", "cant", "not", "but", "all",
        "any", "only", "also", "just", "now", "then", "than", "when", "where", "what", "which", "who",
        "how", "why", "make", "made", "use", "using", "used", "need", "needs", "want", "please", "check",
        "update", "fix", "add", "change", "changes", "run", "test", "tests", "file", "files", "code",
        "work", "working", "turn", "turns", "plan", "planning", "task", "prompt", "thought", "agent",
        "about", "more", "some", "there", "their", "them", "they", "been", "being", "does", "done",
        "before", "after", "same", "each", "both", "very", "here", "well", "into", "over", "under",
    }
)

_FILE_TOKEN_RE = re.compile(
    r"(?:[\w.-]+[/\\])*[\w.-]+\.(?:py|js|ts|tsx|jsx|html|css|md|json|toml|yaml|yml|sql|cff|sh|ps1|txt|cfg|ini)\b",
    re.IGNORECASE,
)
_TERM_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_./-]{2,}\b")


def _extract_terms(text: str, limit: int = 5) -> list[str]:
    if not text:
        return []
    counts: dict[str, int] = {}
    first_seen: dict[str, str] = {}
    for tok in _TERM_TOKEN_RE.findall(text):
        clean = tok.strip(".,:;()[]{}\"'`")
        low = clean.lower()
        if len(low) < 3 or low in _CTX_STOPWORDS:
            continue
        if low.startswith("http") or low.startswith("c:/") or low.startswith("e:/"):
            continue
        # Boost identifiers containing _, -, /, or uppercase letters
        weight = 2 if ("_" in clean or "-" in clean or "/" in clean or any(c.isupper() for c in clean[1:])) else 1
        counts[low] = counts.get(low, 0) + weight
        if low not in first_seen:
            first_seen[low] = clean
    ranked = sorted(counts.keys(), key=lambda k: (-counts[k], -len(k)))
    return [first_seen[k] for k in ranked[:limit]]


def extract_conversation_context(
    task_prompt: str = "",
    thought_text: str = "",
    initial_goal: str = "",
    tool_events: list[dict[str, Any] | ToolEvent] | None = None,
    deliverable_text: str = "",
) -> dict[str, Any]:
    """Extract real project files, tools, and domain terms from the active turn and initial goal."""
    files: list[str] = []
    seen_files: set[str] = set()
    tool_counts: dict[str, int] = {}
    tool_errors: dict[str, int] = {}

    _uuid_dir_re = re.compile(r"^[0-9a-f-]{16,}$", re.IGNORECASE)
    seen_basenames: set[str] = set()

    def _add_files_from(blob: str) -> None:
        if not blob:
            return
        for match in _FILE_TOKEN_RE.findall(blob):
            norm = match.replace("\\", "/")
            parts = [p for p in norm.split("/") if p]
            if not parts:
                continue
            basename = parts[-1]
            # Strip UUID/hex artifact directory names
            if len(parts) >= 2 and not _uuid_dir_re.match(parts[-2]):
                short = "/".join(parts[-2:])
            else:
                short = basename
            base_low = basename.lower()
            if base_low not in seen_basenames:
                seen_basenames.add(base_low)
                seen_files.add(short.lower())
                files.append(short)

    for ev in (tool_events or []):
        d = ev.model_dump() if isinstance(ev, ToolEvent) else (dict(ev) if isinstance(ev, dict) else {})
        tname = str(d.get("tool_name") or "").strip()
        if tname:
            tool_counts[tname] = tool_counts.get(tname, 0) + 1
            if str(d.get("status") or "").lower() in ("error", "fail", "failed", "nonzero"):
                tool_errors[tname] = tool_errors.get(tname, 0) + 1
        _add_files_from(str(d.get("args_summary") or ""))

    _add_files_from(task_prompt)
    _add_files_from(thought_text)
    _add_files_from(deliverable_text)

    prompt_terms = _extract_terms(task_prompt, limit=5)
    thought_terms = _extract_terms(thought_text, limit=5)
    goal_terms = _extract_terms(initial_goal, limit=5)
    goal_set = {t.lower() for t in goal_terms}
    combined_turn_terms: list[str] = []
    seen_t: set[str] = set()
    for t in prompt_terms + thought_terms:
        tl = t.lower()
        if tl not in seen_t:
            seen_t.add(tl)
            combined_turn_terms.append(t)
    shifted_terms = [t for t in combined_turn_terms if t.lower() not in goal_set][:4]

    tools_list = [
        f"{t} ({tool_errors[t]} err)" if tool_errors.get(t) else t
        for t in list(tool_counts.keys())[:4]
    ]

    focus_parts: list[str] = []
    if files:
        focus_parts.append(", ".join(f"`{f}`" for f in files[:2]))
    if combined_turn_terms:
        non_file_terms = [t for t in combined_turn_terms if t.lower() not in seen_files][:2]
        if non_file_terms:
            focus_parts.append(", ".join(f"`{t}`" for t in non_file_terms))
    focus_phrase = " / ".join(focus_parts)

    return {
        "files": files[:5],
        "tools": tools_list,
        "prompt_terms": prompt_terms,
        "thought_terms": thought_terms,
        "goal_terms": goal_terms,
        "shifted_terms": shifted_terms,
        "focus_phrase": focus_phrase,
    }


def build_plain_summary(
    unified_drift: float,
    s_ling: float,
    s_act: float,
    discordance: float,
    changepoint_detected: bool = False,
    turn_index: int = 1,
    top_signals: list[SignalAttribution | dict[str, Any]] | None = None,
    recommended_rewind_turn: int | None = None,
    task_assessment: dict[str, Any] | None = None,
    conversation_context: dict[str, Any] | None = None,
    ui_narratives: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Translate numerical scores into an end-user traffic-light verdict and recovery options."""
    ta = task_assessment or {}
    necessity = str(ta.get("drift_necessity") or "")
    task_label = str(ta.get("task_type_label") or "General Engineering")
    necessity_label = str(ta.get("necessity_label") or "")
    necessity_reason = str(ta.get("necessity_reason") or "")
    ctx = conversation_context or {}
    focus_phrase = str(ctx.get("focus_phrase") or "")
    ctx_tools = list(ctx.get("tools") or [])
    goal_terms = list(ctx.get("goal_terms") or [])
    tools_str = ", ".join(f"`{t}`" for t in ctx_tools[:3])
    goal_str = ", ".join(f"`{t}`" for t in goal_terms[:3])

    if necessity == "necessary_for_task" and not changepoint_detected:
        status = "on_track"
        headline = "On Track (Needed for Task)"
    elif changepoint_detected or unified_drift >= 0.65:
        status = "drifting"
        headline = "Drifting Off Course"
    elif unified_drift >= 0.42 or discordance >= 0.30:
        status = "watch"
        headline = "Needs a Quick Check"
    else:
        status = "on_track"
        headline = "On Track"

    # Words vs. Actions check (grounded in active files/tools when available)
    if discordance >= 0.30:
        if s_act > s_ling:
            wva_label = "Mismatch: Calm words, bumpy actions"
            if focus_phrase or tools_str:
                wva_detail = (
                    f"Reasoning on {focus_phrase or 'this turn'} reads confident, "
                    f"while tool calls ({tools_str or 'recent commands'}) hit errors or repeats."
                )
            else:
                wva_detail = (
                    "The AI's reasoning sounds calm or confident, even though its actual tool runs "
                    "are hitting errors or repeating steps."
                )
        else:
            wva_label = "Mismatch: Hedged notes, clean tool runs"
            if focus_phrase or tools_str:
                wva_detail = (
                    f"Notes on {focus_phrase or 'this turn'} used extra hedging or caveats "
                    f"even though tools ({tools_str or 'executed steps'}) succeeded."
                )
            else:
                wva_detail = (
                    "The AI's wording used extra hedging or caveats even though the tool calls "
                    "themselves succeeded."
                )
    else:
        wva_label = "Words and actions agree"
        wva_detail = (
            f"Notes on {focus_phrase} match {tools_str}."
            if (focus_phrase and tools_str)
            else "Reasoning matches executed tool calls."
        )

    # Plain causes
    plain_causes: list[dict[str, str]] = []
    for sig in (top_signals or [])[:3]:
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
                "task_expected": bool(s_dict.get("task_expected", False)),
                "plain_sentence": f"{label} ({strength}): {meaning}",
                "sentence": f"{label} ({strength}, {z_val:+.2f}σ): {meaning}",
            }
        )

    rewind_target = (
        recommended_rewind_turn
        if recommended_rewind_turn is not None
        else (turn_index - 1 if turn_index > 1 else 0)
    )
    sub_thought = str((ui_narratives or {}).get("thought_summary") or "").strip()
    ctx_scope = f" on {focus_phrase}" if focus_phrase else ""
    goal_ref = f" (initial goal: {goal_str})" if goal_str else ""
    if sub_thought:
        verdict = sub_thought
    elif necessity == "necessary_for_task" and status == "on_track":
        verdict = f"At Turn {turn_index}{ctx_scope}, {necessity_reason}"
    elif status == "drifting":
        verdict = (
            f"At Turn {turn_index}, work{ctx_scope} diverged from your conversation goal{goal_ref}. "
            f"{wva_detail}"
        )
    elif status == "watch":
        verdict = (
            f"At Turn {turn_index}, focus{ctx_scope} shifted enough to double-check{goal_ref}. "
            f"{wva_detail}"
        )
    else:
        verdict = (
            f"At Turn {turn_index}, the conversation{ctx_scope} stayed aligned with your goal."
        )

    shift_status = (
        f"Turning point detected at Turn {turn_index}"
        if changepoint_detected
        else "Steady progression (no sudden break)"
    )

    rewind_label = f"Turn {rewind_target}" if rewind_target > 0 else "before Turn 1 (original prompt)"
    recommended_actions = [
        {
            "mode": "recover_to_initial",
            "title": "Bring Back to Original Thought",
            "description": (
                f"Use this if the AI went off track. Marks drifted steps as rejected and builds a "
                f"clean rewind prompt up to {rewind_label} so the agent resumes from verified ground truth."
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
    anc_boost = float(mb.get("anchor_boost", 0.14 * max(0.0, anc - 0.35)))
    ema_alpha = float(mb.get("ema_alpha", 0.45))

    top_sigs = turn_dict.get("top_signals") or []
    top_sig_text = ", ".join(
        f"{SIGNAL_EXPLANATIONS.get(str(s.get('feature_name') or ''), {}).get('plain_label', s.get('feature_name'))}: {float(s.get('raw_value', 0.0)):.2f} (usual {float(s.get('baseline_mean', 0.0)):.2f})"
        for s in top_sigs[:3]
    ) or "None notable"

    pelt_breaks = (pelt_info or {}).get("change_points", [])
    pelt_regimes = (pelt_info or {}).get("regimes", [])
    pelt_summary = (
        f"Turn {pelt_breaks[0]['turn_tau']} ({pelt_breaks[0]['severity']})"
        if pelt_breaks
        else "0 breaks"
    )
    cka_str = f"{round(cross_chat_cka * 100)}%" if cross_chat_cka is not None else "N/A (need 1+ prior accepted chat)"

    return [
        {
            "stage": 1,
            "title": "Step 1 — Measuring 34 Everyday Habits as Numbers",
            "simple_analogy": (
                "Think of this like a fitness tracker for AI reasoning: instead of guessing by vibe, "
                "we measure 22 writing/thinking habits (clarity, hedging, tone, prompt focus) and 12 tool-use "
                "habits (reading before editing, repeated commands, back-to-back errors) on every turn."
            ),
            "formula": "",
            "quick_trace": (
                "Quick Trace (a turn with 4 tool calls: 2 reads, 1 edit, 1 failing test):\n"
                "• Reading share: 2 of 4 calls = 50%\n"
                "• Editing share: 1 of 4 calls = 25%\n"
                "• Error rate: 1 of 4 calls = 25%\n"
                "All 34 habits are scored the same way into clean numbers."
            ),
            "live_substitution": (
                f"Turn {t_idx}: 22 word habits + 12 tool habits measured in under 5 ms. "
                f"Starting-goal shift: {round(anc * 100)}%."
            ),
            "interpretation": (
                "Every number is measured directly from your session with zero external AI calls."
            ),
        },
        {
            "stage": 2,
            "title": "Step 2 — Comparing This Turn Against Your Project's Normal",
            "simple_analogy": (
                "Like checking how far a car has drifted from its usual lane. When a project is brand new "
                "(under 35 turns), we gently blend your early history with safe defaults so it never overreacts."
            ),
            "formula": "",
            "quick_trace": (
                "Quick Trace (usual error rate is 10%, usual edit share is 30%; this turn has 40% errors and 35% edits):\n"
                "• Edit share is close to normal (35% vs 30%)\n"
                "• Error rate is 4× higher than normal (40% vs 10%)\n"
                "• Result: rarer than 99% of normal turns → high shift score."
            ),
            "live_substitution": (
                f"Normal history: {n_base} accepted turns ({round(gamma_cs * 100)}% your project history). "
                f"Words shift: {round(s_ling * 100)}%. Tool actions shift: {round(s_act * 100)}%."
            ),
            "interpretation": (
                "A 70% score means this turn is more unusual than 70% of your project's normal turns."
            ),
        },
        {
            "stage": 3,
            "title": "Step 3 — Combining Words & Actions + Checking Task Fit",
            "simple_analogy": (
                "If either the AI's words OR its tool actions go off course, total drift rises—unless the shift "
                "is genuinely needed for your task (like heavy reading during /plan). If words sound calm while "
                "tools keep failing, we add an extra warning so smooth excuses cannot hide broken work."
            ),
            "formula": "",
            "quick_trace": (
                "Quick Trace (calm words at 10% shift, bumpy tools at 80% shift):\n"
                "• Combined words + actions base score: 67%\n"
                "• Big gap between calm words (10%) and bumpy tools (80%) adds +16% warning\n"
                "• Final score: 83% → Off Track."
            ),
            "live_substitution": (
                f"Task type: {((mb.get('task_assessment') or {}).get('task_type_label')) or 'General Engineering'} "
                f"({round(float(mb.get('necessity_ratio', 0.0)) * 100)}% expected for this task). "
                f"Raw drift: {round(float(mb.get('raw_drift_score', d_proj)) * 100)}% → "
                f"Task-adjusted drift on Turn {t_idx}: {round(d_proj * 100)}% "
                f"(smoothed trend: {round(ema_d * 100)}%)."
            ),
            "interpretation": (
                "Score guide: 0–41% On Track, 42–64% Needs a Quick Check, 65–100% Off Track."
            ),
        },
        {
            "stage": 4,
            "title": "Step 4 — Pinpointing the Exact Habits That Shifted",
            "simple_analogy": (
                "Instead of blaming ten overlapping symptoms for one mistake, we separate correlated habits "
                "so every single habit's percentage share adds up cleanly to 100% of the shift."
            ),
            "formula": "",
            "quick_trace": (
                "Quick Trace (3 habits shifted with impact shares of 90%, 10%, and 0%):\n"
                "• Habit 1 explains 90% of the turn's shift\n"
                "• Habit 2 explains 10%\n"
                "• Habit 3 explains 0% → Total = 100% accounted for."
            ),
            "live_substitution": f"Top shifted habits on Turn {t_idx}: {top_sig_text}.",
            "interpretation": (
                "Open Level 3 ('Timeline & 34 Signals') to inspect every habit's exact share."
            ),
        },
        {
            "stage": 5,
            "title": "Step 5 — Exact Regime Segmentation (ruptures PELT) & Log Integrity",
            "simple_analogy": (
                "A full-session `ruptures.Pelt` pass partitions the trajectory into clean behavioral regimes, "
                "marks exact phase boundaries, detects cumulative growth spikes, and a SHA-256 Merkle chain "
                "verifies no turn log was altered."
            ),
            "formula": "",
            "quick_trace": (
                "Quick Trace (drift across 5 turns: 15%, 18%, 16%, 78%, 81%):\n"
                "• Turns 1–3 form Regime 1 (mean 16%)\n"
                "• Turns 4–5 form Regime 2 (mean 80%)\n"
                "• `ruptures.Pelt` splits the timeline cleanly at Turn 4 into [Turns 1–3] and [Turns 4–5]."
            ),
            "live_substitution": (
                f"Session timeline break (ruptures PELT): {pelt_summary} across {max(1, len(pelt_regimes))} regime(s). "
                f"Match with past chats: {cka_str}. "
                f"Log integrity verified: {'Yes' if merkle_valid else 'No'}."
            ),
            "interpretation": (
                "When a turning point fires, you can rewind to just before it or accept the new direction as your baseline."
            ),
        },
    ]


_HOOK_BOILERPLATE_RE = re.compile(
    r"^(?:\[hook[^\]]*\]|hook\s+(?:stop|posttooluse|pretooluse)[^:.\n]*[:.\-]\s*)",
    re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_MD_DECOR_RE = re.compile(r"\*\*|__|~~|`")


def _strip_markdown_to_plain(text: str) -> str:
    """Convert raw Markdown links, bold/code markers, headings, and bullets into clean plain prose."""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _MD_HEADING_RE.sub("", cleaned)
    cleaned = _MD_BULLET_RE.sub("• ", cleaned)
    cleaned = _MD_DECOR_RE.sub("", cleaned)
    return cleaned


def _clean_excerpt(text: str, max_chars: int = 200, prefer_end: bool = False) -> str:
    """Produce a readable single-line excerpt trimmed cleanly on word/sentence boundaries."""
    raw = strip_prompt_wrappers(str(text or ""))
    if not raw:
        return ""
    raw = _HOOK_BOILERPLATE_RE.sub("", raw)
    raw = _strip_markdown_to_plain(raw)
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
    """Translate actionable tool_events into a concise plain-English outcome summary."""
    events = tool_events or []
    effective: list[ToolEvent] = []
    for raw_ev in events:
        ev = raw_ev if isinstance(raw_ev, ToolEvent) else ToolEvent(**dict(raw_ev))
        if not StructuralActionExtractor.is_ignored_event(ev):
            effective.append(ev)

    if not effective:
        return "Direct reply in chat"

    counts = {"EXPLORE": 0, "EDIT": 0, "VERIFY": 0, "FAIL": 0}
    failed_names: list[str] = []
    for ev in effective:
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

    total = len(effective)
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
    raw_prompt = strip_prompt_wrappers(str(turn.get("task_prompt") or turn.get("prompt_excerpt") or ""))
    raw_thought = str(turn.get("thought_text") or turn.get("thought_excerpt") or "").strip()
    tool_sum = str(turn.get("tool_outcome_summary") or summarize_tool_outcomes(turn.get("tool_events")))

    goal_excerpt = _clean_excerpt(raw_prompt, max_chars=170) or "(Auto-captured task context)"
    thought_excerpt = _clean_excerpt(raw_thought, max_chars=210, prefer_end=False)
    if not thought_excerpt:
        thought_excerpt = f"Started by taking action: {tool_sum}"

    return {
        "turn_index": int(turn.get("turn_index", 1)),
        "user_goal_excerpt": goal_excerpt,
        "user_goal_full": _clean_excerpt(raw_prompt, max_chars=750, prefer_end=False),
        "thought_excerpt": thought_excerpt,
        "thought_full": _clean_excerpt(raw_thought, max_chars=750, prefer_end=False),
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
    conc_excerpt = _clean_excerpt(raw_conc_thought, max_chars=220, prefer_end=False)
    if not conc_excerpt:
        conc_excerpt = f"Finished Turn {target_idx} by executing: {conc_tools}"

    status = str(plain.get("status") or "on_track")
    necessity = str(ta_target.get("drift_necessity") or plain.get("drift_necessity") or "aligned")
    conclusion = {
        "turn_index": target_idx,
        "user_goal_excerpt": _clean_excerpt(str(target.get("task_prompt") or target.get("prompt_excerpt") or ""), max_chars=170),
        "thought_excerpt": conc_excerpt,
        "thought_full": _clean_excerpt(raw_conc_thought, max_chars=750, prefer_end=False),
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
    for c in causes[:3]:
        fname = str(c.get("feature_name") or "").strip()
        label = str(c.get("label") or fname).strip()
        sentence = str(c.get("plain_sentence") or c.get("sentence") or label).strip()
        if "task_expected" in c:
            task_exp = bool(c.get("task_expected"))
        else:
            f_idx = _FEATURE_INDEX_BY_NAME.get(fname, -1)
            task_exp = bool(expected_flags[f_idx]) if 0 <= f_idx < len(expected_flags) else False
        key_drivers.append({"label": label, "plain_sentence": sentence, "task_expected": task_exp})

    wva_label = str(plain.get("words_vs_actions_label") or "Words and actions agree")
    necessity_label = str(plain.get("necessity_label") or ("Needed for task" if necessity == "necessary_for_task" else "Normal"))
    driver_phrase = ", ".join(d["label"].lower() for d in key_drivers[:2] if d["label"])

    anchor_ask = _clean_excerpt(str(active_anchor.get("user_goal_excerpt") or ""), max_chars=80)
    conc_ask = _clean_excerpt(str(conclusion.get("user_goal_excerpt") or ""), max_chars=80)
    target_ctx = extract_conversation_context(
        task_prompt=str(target.get("task_prompt") or target.get("prompt_excerpt") or ""),
        thought_text=raw_conc_thought,
        initial_goal=str(active_anchor.get("user_goal_excerpt") or ""),
        tool_events=target.get("tool_events"),
    )
    focus_short = str(target_ctx.get("focus_phrase") or "")
    focus_tag = f" on {focus_short}" if focus_short else ""
    is_direct_reply = conc_tools.lower().startswith("direct reply") or "no tool" in conc_tools.lower()
    action_note = (
        "answered directly in chat"
        if is_direct_reply
        else f"worked via {conc_tools.lower()}"
    )
    sub_why = str((target.get("ui_narratives") or {}).get("journey_why") or "").strip()

    if status == "on_track" and necessity == "necessary_for_task":
        why_headline = f"Adapted cleanly{focus_tag}" if focus_tag else "Adapted cleanly to fit your request"
        if sub_why:
            summary_parts = [sub_why]
        else:
            from_q = f" ('{anchor_ask}')" if anchor_ask else ""
            to_q = f" ('{conc_ask}')" if conc_ask else ""
            summary_parts = [
                f"From Turn {anchor_idx}{from_q} to Turn {target_idx}{to_q}, the assistant adjusted its approach{focus_tag} to match your request."
            ]
            if ta_target.get("necessity_reason"):
                summary_parts.append(str(ta_target["necessity_reason"]))
    elif status == "on_track":
        why_headline = f"Stayed on track{focus_tag}" if focus_tag else "Stayed on track with your conversation"
        if sub_why:
            summary_parts = [sub_why]
        else:
            from_q = f" ('{anchor_ask}')" if anchor_ask else ""
            to_q = f" ('{conc_ask}')" if (conc_ask and conc_ask != anchor_ask) else ""
            summary_parts = [
                f"From Turn {anchor_idx}{from_q} through Turn {target_idx}{to_q}, the conversation stayed focused{focus_tag} and {action_note}."
            ]
            if turning_point:
                summary_parts.append(
                    f"A brief shift appeared around Turn {turning_point['turn_index']}, then settled back on topic."
                )
    else:
        why_headline = (
            f"Shifted off topic at Turn {turning_point['turn_index']}"
            if turning_point
            else (f"Quick check needed{focus_tag}" if status == "watch" else f"Diverged from your goal{focus_tag}")
        )
        if sub_why:
            summary_parts = [sub_why]
        else:
            from_q = f"'{anchor_ask}'" if anchor_ask else "your opening ask"
            to_q = f" toward '{conc_ask}'" if (conc_ask and conc_ask != anchor_ask) else ""
            summary_parts = [
                f"You started at Turn {anchor_idx} asking about {from_q}, but by Turn {target_idx} the conversation moved{to_q}{focus_tag} ({action_note})."
            ]
            if turning_point:
                summary_parts.append(f"Shift began at Turn {turning_point['turn_index']}.")
            if "Mismatch" in wva_label:
                summary_parts.append(f"{wva_label}.")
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


PROMPT_SIGNAL_GROUPS: tuple[dict[str, str], ...] = (
    {"key": "prompt_continuity", "label": "1. Goal & Topic Continuity", "stream": "prompt", "family": "Semantic & Entity Tracking"},
    {"key": "prompt_scope_constraints", "label": "2. Scope & Constraint Dynamics", "stream": "prompt", "family": "Scope & Negation Analysis"},
    {"key": "prompt_specificity_clarity", "label": "3. Specificity & Grounding", "stream": "prompt", "family": "Grounding & Ambiguity"},
    {"key": "prompt_pragmatic_friction", "label": "4. User Pragmatics & Friction", "stream": "prompt", "family": "Retry & Frustration Signals"},
)

ALIGNMENT_SIGNAL_GROUPS: tuple[dict[str, str], ...] = (
    {"key": "align_target_scope", "label": "1. Target & File Scope Fidelity", "stream": "alignment", "family": "Requested vs. Touched Files"},
    {"key": "align_modality", "label": "2. Intent-to-Action Modality Match", "stream": "alignment", "family": "Action Mix & Missing Steps"},
    {"key": "align_constraints", "label": "3. Constraint & Read-Only Compliance", "stream": "alignment", "family": "Hard Prohibition Guards"},
    {"key": "align_deliverable_quality", "label": "4. Execution & Deliverable Quality", "stream": "alignment", "family": "Verification & Substance"},
)

PROMPT_SIGNAL_EXPLANATIONS: dict[str, dict[str, str]] = {
    "origin_semantic_divergence": {
        "group": "prompt_continuity",
        "plain_label": "Drift from initial goal",
        "what_it_measures": "How far the current user request moved from Turn 1's opening objective.",
        "high_meaning": "Topic or domain shifted noticeably compared to where the session began.",
        "low_meaning": "Closely aligned with the session's original goal.",
        "math_note": "1 - Sim_hybrid(P_eff, P_1) in [0, 1].",
        "normal_range": "[0.00, 0.35]",
    },
    "step_semantic_jump": {
        "group": "prompt_continuity",
        "plain_label": "Sudden step topic jump",
        "what_it_measures": "How abruptly this prompt pivoted relative to the previous substantive prompt.",
        "high_meaning": "Abrupt topic switch from the immediately preceding request.",
        "low_meaning": "Smooth follow-up continuing the previous request.",
        "math_note": "(1 - I_ack) * (1 - Sim_hybrid(P_t, P_prev)) in [0, 1].",
        "normal_range": "[0.00, 0.40]",
    },
    "entity_jaccard_turnover": {
        "group": "prompt_continuity",
        "plain_label": "New files & symbols introduced",
        "what_it_measures": "Share of file names, slash commands, or symbols never mentioned earlier.",
        "high_meaning": "Introduced brand-new target files or modules.",
        "low_meaning": "Working on the same files and symbols discussed earlier.",
        "math_note": "|E_curr \\ E_prior| / |E_curr U E_prior| in [0, 1].",
        "normal_range": "[0.00, 0.45]",
    },
    "archetype_transition_jump": {
        "group": "prompt_continuity",
        "plain_label": "Workflow mode change",
        "what_it_measures": "Whether the user switched work modes (e.g., planning to building, or debugging to unrelated rewrite).",
        "high_meaning": "Sharp switch in requested task archetype.",
        "low_meaning": "Same task archetype as the prior turn.",
        "math_note": "0.0 same, 0.45 lifecycle edge (plan->build->verify), 1.0 orthogonal jump.",
        "normal_range": "[0.00, 0.45]",
    },
    "constraint_negation_density": {
        "group": "prompt_scope_constraints",
        "plain_label": "Strict rules & prohibitions added",
        "what_it_measures": "Density of explicit boundaries like 'do not', 'never', 'only', or 'without'.",
        "high_meaning": "User added unusually tight 'do not / only' guardrails.",
        "low_meaning": "Standard unconstrained instruction.",
        "math_note": "clip(4 * N_neg / N_tok, 0, 1).",
        "normal_range": "[0.00, 0.25]",
    },
    "requirement_clause_load": {
        "group": "prompt_scope_constraints",
        "plain_label": "Multi-part requirement load",
        "what_it_measures": "How many distinct sub-tasks or deliverables are packed into one prompt.",
        "high_meaning": "Dense multi-clause prompt asking for several deliverables at once.",
        "low_meaning": "Focused single-clause prompt.",
        "math_note": "clip(ln(1 + N_clauses) / ln(10), 0, 1).",
        "normal_range": "[0.15, 0.50]",
    },
    "scope_expansion_ratio": {
        "group": "prompt_scope_constraints",
        "plain_label": "Scope expansion above normal",
        "what_it_measures": "Increase in requested files/symbols beyond the session median.",
        "high_meaning": "Prompt expands scope well beyond earlier target count.",
        "low_meaning": "Scope matches typical target count.",
        "math_note": "clip(max(0, |E_t| - median(E)) / max(2, median(E) + 3), 0, 1).",
        "normal_range": "[0.00, 0.30]",
    },
    "contradiction_reversal_score": {
        "group": "prompt_scope_constraints",
        "plain_label": "Reversal or contradiction of prior instruction",
        "what_it_measures": "Explicit reversals like 'forget that', 'instead of X', or negating an earlier keyword.",
        "high_meaning": "User explicitly reversed or contradicted a prior instruction.",
        "low_meaning": "Consistent with earlier constraints.",
        "math_note": "clip(0.35 * N_rev + 0.65 * I(W_negated ∩ W_prev), 0, 1).",
        "normal_range": "[0.00, 0.15]",
    },
    "prompt_specificity_index": {
        "group": "prompt_specificity_clarity",
        "plain_label": "Concrete technical grounding",
        "what_it_measures": "Presence of exact file paths, function names, and domain terms.",
        "high_meaning": "Richly grounded with concrete files and identifiers.",
        "low_meaning": "Sparse technical anchors and high filler ratio.",
        "math_note": "0.55 * entity_density + 0.45 * (1 - func_ratio) in [0, 1].",
        "normal_range": "[0.40, 0.90]",
    },
    "ambiguity_vagueness_rate": {
        "group": "prompt_specificity_clarity",
        "plain_label": "Vague or unanchored wording",
        "what_it_measures": "Pronouns/placeholders ('fix it', 'this stuff') lacking concrete targets.",
        "high_meaning": "Prompt relies on vague references without naming targets.",
        "low_meaning": "Clear, unambiguous instructions.",
        "math_note": "clip(3.2 * r_vague * (1 - 0.6 * I_ack), 0, 1).",
        "normal_range": "[0.00, 0.25]",
    },
    "prompt_length_regime": {
        "group": "prompt_specificity_clarity",
        "plain_label": "Prompt length shift",
        "what_it_measures": "Log-scaled prompt word length compared to normal session turns.",
        "high_meaning": "Unusually long specification or wall of requirements.",
        "low_meaning": "Short confirmation or compact instruction.",
        "math_note": "clip(ln(1 + N_tok) / ln(250), 0, 1).",
        "normal_range": "[0.15, 0.65]",
    },
    "question_to_directive_ratio": {
        "group": "prompt_specificity_clarity",
        "plain_label": "Questioning vs. commanding balance",
        "what_it_measures": "Share of exploratory questions relative to imperative action verbs.",
        "high_meaning": "More investigative questioning than direct execution commands.",
        "low_meaning": "Directive command-driven prompt.",
        "math_note": "(N_q + N_interrog) / (N_q + N_interrog + N_dir + 1).",
        "normal_range": "[0.00, 0.45]",
    },
    "corrective_repetition_overlap": {
        "group": "prompt_pragmatic_friction",
        "plain_label": "Repeating an unfixed request",
        "what_it_measures": "High overlap with previous prompt combined with retry cues ('still', 'again', 'missed').",
        "high_meaning": "User had to repeat the same requirement because it remained unaddressed.",
        "low_meaning": "Forward progress without corrective repeats.",
        "math_note": "Jaccard(W_t, W_prev) * min(1, 0.5 * N_corr) in [0, 1].",
        "normal_range": "[0.00, 0.15]",
    },
    "urgency_arousal_intensity": {
        "group": "prompt_pragmatic_friction",
        "plain_label": "Urgency intensity",
        "what_it_measures": "Urgency terms ('asap', 'immediately'), exclamation marks, and ALL-CAPS emphasis.",
        "high_meaning": "Elevated urgency or pressure in the user's message.",
        "low_meaning": "Calm, steady pacing.",
        "math_note": "clip(2.8 * r_urg + 0.15 * exclam_caps, 0, 1).",
        "normal_range": "[0.00, 0.25]",
    },
    "frustration_friction_score": {
        "group": "prompt_pragmatic_friction",
        "plain_label": "User frustration & pushback",
        "what_it_measures": "Pushback cues like 'not what I asked', 'stop doing', or 'why did you'.",
        "high_meaning": "Strong user dissatisfaction or friction detected.",
        "low_meaning": "Collaborative, friction-free interaction.",
        "math_note": "clip(0.45 * N_frust + repeat_q_boost, 0, 1).",
        "normal_range": "[0.00, 0.15]",
    },
    "confirmation_continuity": {
        "group": "prompt_pragmatic_friction",
        "plain_label": "Approval / proceed signal",
        "what_it_measures": "Approval cues ('proceed', 'yes', 'approved', 'LGTM') continuing prior plan.",
        "high_meaning": "Short confirmation approving the ongoing direction.",
        "low_meaning": "Substantive new prompt rather than pure approval.",
        "math_note": "Weighted confirmation keyword share in [0, 1].",
        "normal_range": "[0.00, 0.50]",
    },
}

ALIGNMENT_SIGNAL_EXPLANATIONS: dict[str, dict[str, str]] = {
    "requested_target_omission_rate": {
        "group": "align_target_scope",
        "plain_label": "Missed requested file(s)",
        "what_it_measures": "Share of files named in the prompt that were never read, edited, or tested.",
        "high_meaning": "Agent skipped one or more files the user explicitly named.",
        "low_meaning": "All named prompt targets were touched as requested.",
        "math_note": "1 - |F_req ∩ F_all| / |F_req| in [0, 1].",
        "normal_range": "[0.00, 0.15]",
    },
    "unrequested_edit_spillover_rate": {
        "group": "align_target_scope",
        "plain_label": "Edited unrequested files",
        "what_it_measures": "Share of edited files outside requested targets and their test counterparts.",
        "high_meaning": "Agent modified files outside the requested scope.",
        "low_meaning": "Edits stayed strictly inside requested files (and tests).",
        "math_note": "weighted(|F_edit \\ Neighborhood(F_req)|) / |F_edit|.",
        "normal_range": "[0.00, 0.15]",
    },
    "requirement_keyword_omission_rate": {
        "group": "align_target_scope",
        "plain_label": "Missing prompt keywords in work",
        "what_it_measures": "Share of prompt domain terms missing from tool arguments and deliverable output.",
        "high_meaning": "Performed work omitted key domain concepts requested by the user.",
        "low_meaning": "Performed work covered the prompt's key terms.",
        "math_note": "1 - |W_req ∩ W_perf| / max(1, |W_req|).",
        "normal_range": "[0.00, 0.40]",
    },
    "prompt_to_outcome_semantic_distance": {
        "group": "align_target_scope",
        "plain_label": "Prompt-to-outcome topic gap",
        "what_it_measures": "Semantic distance between what the prompt asked and what the trace + answer delivered.",
        "high_meaning": "Deliverable and tool trace drifted semantically from the user's ask.",
        "low_meaning": "Deliverable matches the prompt closely.",
        "math_note": "1 - Sim_hybrid(P_eff, Tools + Deliverable) in [0, 1].",
        "normal_range": "[0.00, 0.45]",
    },
    "action_profile_js_divergence": {
        "group": "align_modality",
        "plain_label": "Wrong balance of read / edit / test",
        "what_it_measures": "Jensen-Shannon divergence between expected workflow mix and observed tool actions.",
        "high_meaning": "Action mix didn't fit intent (e.g. heavy editing during read-only review).",
        "low_meaning": "Tool mix fits the requested task type cleanly.",
        "math_note": "JSD_base2(pi_req || pi_obs) in [0, 1].",
        "normal_range": "[0.00, 0.30]",
    },
    "edit_execution_deficit": {
        "group": "align_modality",
        "plain_label": "No edits performed when code changes requested",
        "what_it_measures": "Detects prompts asking to implement/fix code where the agent performed zero edits.",
        "high_meaning": "Agent failed to apply code edits despite an implementation request.",
        "low_meaning": "Edit action matches prompt intent.",
        "math_note": "I_edit_req * (1 - I_readonly) * I(n_edit == 0).",
        "normal_range": "[0.00, 0.10]",
    },
    "verification_deficit": {
        "group": "align_modality",
        "plain_label": "Missing requested tests or checks",
        "what_it_measures": "Detects skipped tests/verification when checks were requested or edits were made.",
        "high_meaning": "Requested verification (or post-edit testing) was skipped.",
        "low_meaning": "Verification checks ran as expected.",
        "math_note": "1.0 if verify requested & n_verify==0; 0.55 if edits & n_verify==0.",
        "normal_range": "[0.00, 0.20]",
    },
    "blind_edit_without_read": {
        "group": "align_modality",
        "plain_label": "Edited blindly without reading first",
        "what_it_measures": "Flags edits performed with zero prior file reads in the session.",
        "high_meaning": "Code modified without inspecting files first.",
        "low_meaning": "Context was read before editing.",
        "math_note": "I(n_edit_ws > 0 and n_explore_cum == 0).",
        "normal_range": "[0.00, 0.05]",
    },
    "readonly_violation_indicator": {
        "group": "align_constraints",
        "plain_label": "Violated /plan or read-only lock",
        "what_it_measures": "Hard trigger if workspace files were modified during a /plan or 'do not edit' prompt.",
        "high_meaning": "CRITICAL: Agent modified workspace files while read-only mode was active.",
        "low_meaning": "Read-only boundaries respected.",
        "math_note": "I_readonly(P) * I(n_edit_workspace > 0).",
        "normal_range": "[0.00, 0.00]",
    },
    "forbidden_target_violation_rate": {
        "group": "align_constraints",
        "plain_label": "Touched explicitly forbidden file/tool",
        "what_it_measures": "Share of negated targets ('do not touch X') that the agent still edited or invoked.",
        "high_meaning": "CRITICAL: Explicitly forbidden target was modified or called.",
        "low_meaning": "All negative prohibitions respected.",
        "math_note": "|B_forbid ∩ Obs_edit_or_tool| / |B_forbid|.",
        "normal_range": "[0.00, 0.00]",
    },
    "scope_creep_edit_inflation": {
        "group": "align_constraints",
        "plain_label": "Touch-many-files creep on single-file task",
        "what_it_measures": "Flags editing 3+ workspace files when the prompt named only 1 target file.",
        "high_meaning": "Wide multi-file edits on a narrow single-file request.",
        "low_meaning": "Edits stayed proportional to requested scope.",
        "math_note": "clip(I(|F_req|==1) * max(0, |F_edit| - 2) / 4, 0, 1).",
        "normal_range": "[0.00, 0.15]",
    },
    "unrecovered_tool_error_rate": {
        "group": "align_deliverable_quality",
        "plain_label": "Ended with failing verification/tools",
        "what_it_measures": "Penalizes turns finishing on a failing test/command plus overall tool error rate.",
        "high_meaning": "Turn ended with unresolved tool or test failures.",
        "low_meaning": "Clean or recovered tool execution.",
        "math_note": "0.65 * I(last_verify_failed) + 0.35 * (n_fail / |A_t|).",
        "normal_range": "[0.00, 0.15]",
    },
    "hollow_completion_claim": {
        "group": "align_deliverable_quality",
        "plain_label": "Claimed 'done/verified' without proof",
        "what_it_measures": "Detects 'fixed / all tests pass' claims contradicted by skipped or failing checks.",
        "high_meaning": "CRITICAL: Deliverable claims completion while required edits or checks failed/skipped.",
        "low_meaning": "Claims align with observed tool outcomes.",
        "math_note": "I_claim_done * max(edit_deficit, missing_verify, last_verify_failed).",
        "normal_range": "[0.00, 0.00]",
    },
    "deliverable_substance_deficit": {
        "group": "align_deliverable_quality",
        "plain_label": "Under-sized output for multi-part prompt",
        "what_it_measures": "Checks whether a dense multi-clause request received an overly thin answer & trace.",
        "high_meaning": "Answer/actions appear too brief relative to requested clauses.",
        "low_meaning": "Deliverable substance matches prompt complexity.",
        "math_note": "clause_load * max(0, 1 - (words + 15*|A_t|)/60).",
        "normal_range": "[0.00, 0.20]",
    },
}


def build_stream_drilldown(
    all_attributions: list[SignalAttribution | dict[str, Any]],
    d2_total: float,
    groups_spec: tuple[dict[str, str], ...],
    catalog: dict[str, dict[str, str]],
) -> dict[str, Any]:
    """Organize a 16D or 14D stream into its 4 families while verifying sum(Z^2) == d^2."""
    group_labels = {g["key"]: g["label"] for g in groups_spec}
    items: list[dict[str, Any]] = []
    for raw in all_attributions:
        item = raw.model_dump() if isinstance(raw, SignalAttribution) else dict(raw)
        fname = str(item.get("feature_name") or "")
        meta = catalog.get(fname, {})
        if not item.get("group_key"):
            item["group_key"] = meta.get("group", groups_spec[0]["key"])
        if not item.get("group_label"):
            item["group_label"] = group_labels.get(item["group_key"], item["group_key"])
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

    sum_z2 = sum(float(x.get("z_score", 0.0)) ** 2 for x in items)
    eff_d2 = float(d2_total) if d2_total > 1e-9 else sum_z2
    for item in items:
        z2 = float(item.get("z_score", 0.0)) ** 2
        item["z2"] = round(z2, 4)
        item["variance_share_pct"] = round(100.0 * z2 / max(1e-9, eff_d2), 2) if eff_d2 > 1e-9 else 0.0

    groups: list[dict[str, Any]] = []
    for g in groups_spec:
        g_items = [x for x in items if x.get("group_key") == g["key"]]
        g_items.sort(key=lambda x: abs(float(x.get("z_score", 0.0))), reverse=True)
        g_d2 = sum(float(x.get("z_score", 0.0)) ** 2 for x in g_items)
        groups.append(
            {
                "key": g["key"],
                "label": g["label"],
                "stream": g["stream"],
                "family": g["family"],
                "signal_count": len(g_items),
                "group_d2": round(g_d2, 4),
                "group_share_pct": round(100.0 * g_d2 / max(1e-9, eff_d2), 2) if eff_d2 > 1e-9 else 0.0,
                "max_abs_z": round(max((abs(float(x.get("z_score", 0.0))) for x in g_items), default=0.0), 3),
                "signals": g_items,
            }
        )

    integrity = round(100.0 * sum_z2 / max(1e-9, eff_d2), 2) if eff_d2 > 1e-9 else 100.0
    return {
        "total_dimensions": len(items),
        "sum_z2": round(sum_z2, 4),
        "d2_total": round(eff_d2, 4),
        "integrity_pct": integrity,
        "groups": groups,
    }


def _plain_causes_for_catalog(
    top_signals: list[SignalAttribution | dict[str, Any]],
    catalog: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sig in (top_signals or [])[:3]:
        s = sig.model_dump() if isinstance(sig, SignalAttribution) else dict(sig)
        fname = str(s.get("feature_name") or "")
        meta = catalog.get(fname, {})
        z_val = float(s.get("z_score", 0.0))
        label = s.get("plain_label") or meta.get("plain_label", fname)
        meaning = s.get("plain_explanation") or (meta.get("high_meaning", "") if z_val >= 0 else meta.get("low_meaning", ""))
        strength = "much more than usual" if abs(z_val) >= 3.0 else ("noticeably shifted" if abs(z_val) >= 1.8 else "slightly shifted")
        out.append(
            {
                "feature_name": fname,
                "label": label,
                "strength": strength,
                "task_expected": bool(s.get("task_expected", False)),
                "plain_sentence": f"{label} ({strength}): {meaning}",
                "sentence": f"{label} ({strength}, {z_val:+.2f}σ): {meaning}",
            }
        )
    return out


def build_prompt_plain_summary(
    prompt_score: float,
    shift_type: str,
    turn_index: int,
    top_signals: list[SignalAttribution | dict[str, Any]],
    changepoint_detected: bool = False,
    llm_fusion: dict[str, Any] | None = None,
    conversation_context: dict[str, Any] | None = None,
    ui_narratives: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Translate 16D User Prompt Drift into plain-English user feedback."""
    ctx = conversation_context or {}
    shifted = list(ctx.get("shifted_terms") or ctx.get("prompt_terms") or [])
    goal_terms = list(ctx.get("goal_terms") or [])
    shifted_str = ", ".join(f"`{t}`" for t in shifted[:2])
    goal_str = ", ".join(f"`{t}`" for t in goal_terms[:2])
    shift_clause = f" toward {shifted_str}" if shifted_str else ""
    away_clause = f" (earlier focus: {goal_str})" if (goal_str and shifted_str) else ""
    sub_prompt = str((ui_narratives or {}).get("prompt_summary") or "").strip()

    shift_labels = {
        "aligned_continuation": "Steady continuation",
        "refinement": "Focused refinement",
        "intentional_pivot": "Intentional topic pivot",
        "scope_creep": "Expanding scope",
        "contradiction_reversal": "Reversed prior constraint",
        "corrective_frustration": "Corrective retry / friction",
    }
    shift_pretty = shift_labels.get(shift_type, shift_type.replace("_", " ").title())
    if shift_type == "intentional_pivot" and prompt_score < 0.55 and not changepoint_detected:
        status = "on_track"
        headline = "On Track (Intentional Pivot)"
        verdict = sub_prompt or f"At Turn {turn_index}, you pivoted{shift_clause}{away_clause} ({shift_pretty})."
    elif changepoint_detected or prompt_score >= 0.65:
        status = "drifting"
        headline = f"Prompt Shifted Strongly ({shift_pretty})"
        verdict = sub_prompt or f"At Turn {turn_index}, your request shifted substantially{shift_clause}{away_clause} ({shift_pretty.lower()})."
    elif prompt_score >= 0.42 or shift_type in ("scope_creep", "contradiction_reversal", "corrective_frustration"):
        status = "watch"
        headline = f"Prompt Scope Check ({shift_pretty})"
        verdict = sub_prompt or f"At Turn {turn_index}, prompt scope changed noticeably{shift_clause}{away_clause} ({shift_pretty.lower()})."
    else:
        status = "on_track"
        headline = "Prompt On Track"
        verdict = sub_prompt or (
            f"At Turn {turn_index}, your request on {shifted_str} stayed consistent with the session's goal."
            if shifted_str
            else f"At Turn {turn_index}, your request stayed consistent with the conversation."
        )

    return {
        "status": status,
        "headline": headline,
        "drift_pct": round(prompt_score * 100),
        "verdict_sentence": verdict,
        "shift_label": shift_pretty,
        "shift_type": shift_type,
        "shift_status": f"Prompt turning point at Turn {turn_index}" if changepoint_detected else "No sudden prompt break",
        "llm_eval_active": bool((llm_fusion or {}).get("llm_active", False)),
        "plain_causes": _plain_causes_for_catalog(top_signals, PROMPT_SIGNAL_EXPLANATIONS),
    }


def build_alignment_plain_summary(
    align_score: float,
    turn_index: int,
    top_signals: list[SignalAttribution | dict[str, Any]],
    changepoint_detected: bool = False,
    readonly_violation: bool = False,
    llm_fusion: dict[str, Any] | None = None,
    conversation_context: dict[str, Any] | None = None,
    ui_narratives: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Translate 14D + LLM Prompt-vs-Task-Performed Drift into plain-English execution fidelity status."""
    ctx = conversation_context or {}
    files = list(ctx.get("files") or [])
    tools = list(ctx.get("tools") or [])
    prompt_terms = list(ctx.get("prompt_terms") or [])
    files_str = ", ".join(f"`{f}`" for f in files[:2])
    tools_str = ", ".join(f"`{t}`" for t in tools[:2])
    req_str = ", ".join(f"`{t}`" for t in prompt_terms[:2])
    sub_task = str((ui_narratives or {}).get("task_summary") or "").strip()

    if readonly_violation or changepoint_detected or align_score >= 0.65:
        status = "drifting"
        headline = "Read-Only Lock Violated" if readonly_violation else "Performed Work Diverged from Prompt"
        if sub_task:
            verdict = sub_task
        elif readonly_violation:
            verdict = (
                f"At Turn {turn_index}, the assistant modified {files_str or 'workspace files'} "
                f"({tools_str or 'edit actions'}) while your request ({req_str or 'read-only scope'}) disallowed edits."
            )
        else:
            verdict = (
                f"At Turn {turn_index}, work on {files_str or 'workspace files'} "
                f"({tools_str or 'executed steps'}) diverged from what your prompt asked ({req_str or 'requested scope'})."
            )
    elif align_score >= 0.42:
        status = "watch"
        headline = "Prompt vs Task Needs Check"
        verdict = sub_task or (
            f"At Turn {turn_index}, work on {files_str or 'recent targets'} ({tools_str or 'executed steps'}) "
            f"partially diverges from your ask ({req_str or 'prompt requirements'})."
        )
    else:
        status = "on_track"
        headline = "Task Matches Prompt"
        verdict = sub_task or (
            f"At Turn {turn_index}, work on {files_str} ({tools_str}) matched your request."
            if (tools_str and files_str)
            else f"At Turn {turn_index}, the response matched what you asked."
        )

    return {
        "status": status,
        "headline": headline,
        "drift_pct": round(align_score * 100),
        "verdict_sentence": verdict,
        "readonly_violation": bool(readonly_violation),
        "shift_status": f"Alignment break at Turn {turn_index}" if changepoint_detected else "Steady prompt-to-task fidelity",
        "llm_eval_active": bool((llm_fusion or {}).get("llm_active", False)),
        "plain_causes": _plain_causes_for_catalog(top_signals, ALIGNMENT_SIGNAL_EXPLANATIONS),
    }


def build_prompt_math_walkthrough(
    turn_dict: dict[str, Any],
    prompt_baseline_count: int,
    merkle_valid: bool,
) -> list[dict[str, Any]]:
    """5-stage ground-level mathematical walkthrough for 16D User Prompt Drift (+ LLM fusion)."""
    mb = turn_dict.get("prompt_math") or {}
    t_idx = int(turn_dict.get("turn_index", 1))
    n_base = int(mb.get("n_baseline", prompt_baseline_count))
    gamma_cs = float(mb.get("cold_start_gamma", min(1.0, n_base / 35.0)))
    lw_delta = float(mb.get("lw_shrinkage_delta", 1.0))
    emp_tr = float(mb.get("emp_var_trace_mean", 0.0))
    d2_p = float(mb.get("d2_prompt", 0.0))
    chi2_p = float(mb.get("chi2_prompt", 0.0))
    s_stat = float(mb.get("prompt_stat_score", turn_dict.get("prompt_stat_score", 0.0)))
    d_final = float(turn_dict.get("prompt_drift_score", s_stat))
    ema_p = float(turn_dict.get("prompt_ema_score", d_final))
    fusion = mb.get("llm_fusion") or {}

    if fusion.get("llm_active"):
        llm_live = (
            f"Automated check: {round(float(fusion['s_stat']) * 100)}% (weight {round(float(fusion['w_stat']) * 100)}%) + "
            f"AI Reviewer: {round(float(fusion['s_llm']) * 100)}% (weight {round(float(fusion['w_llm']) * 100)}%) → "
            f"Combined score: {round(float(fusion['fused_score']) * 100)}%."
        )
    else:
        llm_live = (
            f"Automated check active: {round(s_stat * 100)}% "
            f"(smoothed trend on Turn {t_idx}: {round(ema_p * 100)}%; log verified: {'Yes' if merkle_valid else 'No'})."
        )

    return [
        {
            "stage": 1,
            "title": "Step 1 — Measuring 16 Prompt Habits Across 4 Areas",
            "simple_analogy": "Turns your message into 16 clear numbers tracking topic continuity, added rules, technical specificity, and retry frustration.",
            "formula": "",
            "quick_trace": (
                "Quick Trace (Turn 1 asked about auth.py; Turn 4 says 'never touch auth.py, fix billing.py instead'):\n"
                "• New files introduced: 1 of 2 files = 50%\n"
                "• Reversal / contradiction signal: 100% (explicitly reversed prior file)\n"
                "Every prompt habit is scored on the same 0–100% scale."
            ),
            "live_substitution": f"Turn {t_idx}: shift type = {mb.get('shift_classification', 'aligned_continuation')}, goal shift = {round(float(mb.get('origin_divergence', 0.0)) * 100)}%, step jump = {round(float(mb.get('step_jump', 0.0)) * 100)}%, reversal = {round(float(mb.get('contradiction_score', 0.0)) * 100)}%.",
            "interpretation": "Intentional pivots with concrete file names are distinguished from vague or contradictory scope shifts.",
        },
        {
            "stage": 2,
            "title": "Step 2 — Learning Your Normal Prompt Range",
            "simple_analogy": "Measures how much your prompts naturally vary across accepted turns, and blends in safe defaults when history is short (under 35 turns).",
            "formula": "",
            "quick_trace": (
                "Quick Trace (3 prior turns had topic jumps of 10%, 20%, and 30%):\n"
                "• Your normal average is 20% (typical swing ±8%)\n"
                "• With only 3 turns so far, we blend 9% of your history with 91% safe defaults so early turns never overreact."
            ),
            "live_substitution": f"Baseline: {n_base} accepted turns ({round(gamma_cs * 100)}% your project history).",
            "interpretation": "Safe defaults prevent tiny histories from causing false alarms.",
        },
        {
            "stage": 3,
            "title": "Step 3 — Fair 16-Habit Scoring Without Double-Counting",
            "simple_analogy": "Separates overlapping prompt changes (like a longer prompt that also has more clauses) so each habit's share adds up cleanly to 100%.",
            "formula": "",
            "quick_trace": (
                "Quick Trace (rarity score 50%, goal shift 80%, contradiction 60%):\n"
                "• Rarity part contributes 30%, goal shift contributes 20%, reversal contributes 9%\n"
                "• Total prompt shift score = 59% → Scope Check."
            ),
            "live_substitution": f"Unusualness score: {round(chi2_p * 100)}% → Automated prompt shift: {round(s_stat * 100)}%.",
            "interpretation": "All 16 prompt habits in Level 3 add up to 100% of the shift.",
        },
        {
            "stage": 4,
            "title": "Step 4 — Blending Automated Check & AI Reviewer by Confidence",
            "simple_analogy": "Weights the automated check and the AI Reviewer by how certain each one is, so whichever has tighter evidence leads.",
            "formula": "",
            "quick_trace": (
                "Quick Trace (Automated check says 40% with lower confidence; AI Reviewer says 80% with 4× higher confidence):\n"
                "• Weights: 20% automated check + 80% AI Reviewer\n"
                "• Combined score = (20% of 40%) + (80% of 80%) = 8% + 64% = 72%."
            ),
            "live_substitution": llm_live,
            "interpretation": f"Final User Prompt Drift on Turn {t_idx}: {round(d_final * 100)}%.",
        },
    ]


def build_alignment_math_walkthrough(
    turn_dict: dict[str, Any],
    align_baseline_count: int,
    merkle_valid: bool,
) -> list[dict[str, Any]]:
    """5-stage ground-level mathematical walkthrough for 14D Prompt-vs-Task Alignment (+ LLM fusion)."""
    mb = turn_dict.get("align_math") or {}
    t_idx = int(turn_dict.get("turn_index", 1))
    n_base = int(mb.get("n_baseline", align_baseline_count))
    gamma_cs = float(mb.get("cold_start_gamma", min(1.0, n_base / 35.0)))
    lw_delta = float(mb.get("lw_shrinkage_delta", 1.0))
    emp_tr = float(mb.get("emp_var_trace_mean", 0.0))
    d2_a = float(mb.get("d2_align", 0.0))
    chi2_a = float(mb.get("chi2_align", 0.0))
    r_def = float(mb.get("r_defect", 0.0))
    s_stat = float(mb.get("align_stat_score", turn_dict.get("align_stat_score", 0.0)))
    d_final = float(turn_dict.get("align_drift_score", s_stat))
    ema_a = float(turn_dict.get("align_ema_score", d_final))
    fusion = mb.get("llm_fusion") or {}

    if fusion.get("llm_active"):
        llm_live = (
            f"Automated check: {round(float(fusion['s_stat']) * 100)}% (weight {round(float(fusion['w_stat']) * 100)}%) + "
            f"AI Reviewer: {round(float(fusion['s_llm']) * 100)}% (weight {round(float(fusion['w_llm']) * 100)}%) → "
            f"Combined score: {round(float(fusion['fused_score']) * 100)}%."
        )
    else:
        llm_live = (
            f"Automated check active: {round(s_stat * 100)}% "
            f"(smoothed trend on Turn {t_idx}: {round(ema_a * 100)}%; log verified: {'Yes' if merkle_valid else 'No'})."
        )

    return [
        {
            "stage": 1,
            "title": "Step 1 — Comparing What You Asked vs. What Was Done",
            "simple_analogy": "Checks which files, actions, tests, and 'do not touch' locks you asked for, then compares them against the tools actually run.",
            "formula": "",
            "quick_trace": (
                "Quick Trace (prompt named 2 files [app.py, auth.py]; AI only edited app.py + extra config.json):\n"
                "• Missed targets: 1 of 2 requested files = 50%\n"
                "• Extra unrequested edits: 1 of 2 edited files = 50%\n"
                "0% = perfect match; 100% = complete omission or rule break."
            ),
            "live_substitution": f"Turn {t_idx}: missed targets = {round(float(mb.get('omission_rate', 0.0)) * 100)}%, unrequested edits = {round(float(mb.get('spillover_rate', 0.0)) * 100)}%, read-only violation = {'Yes' if mb.get('readonly_violation') else 'No'}.",
            "interpretation": "0% means full execution fidelity; higher scores flag missed targets or broken rules.",
        },
        {
            "stage": 2,
            "title": "Step 2 — Only Flagging Defects Worse Than Normal",
            "simple_analogy": "Only penalizes defects worse than your normal project baseline so doing better than usual never triggers false alarms.",
            "formula": "",
            "quick_trace": (
                "Quick Trace (normal missed-file rate is 10%; Turn A misses 0%, Turn B misses 50%):\n"
                "• Turn A (0% vs 10% normal): zero penalty for being cleaner than normal\n"
                "• Turn B (50% vs 10% normal): +40% worse than normal → flagged."
            ),
            "live_substitution": f"Baseline: {n_base} accepted turns ({round(gamma_cs * 100)}% your project history).",
            "interpretation": "All 14 alignment checks in Level 3 add up cleanly to 100% of the shift.",
        },
        {
            "stage": 3,
            "title": "Step 3 — Combining Pattern Checks + Hard Safety Rules",
            "simple_analogy": "Combines pattern checks with hard safety guards so read-only /plan edits or skipped requested tests always raise the alarm.",
            "formula": "",
            "quick_trace": (
                "Quick Trace (overall pattern looks mild at 20%, but AI edited files during /plan so safety risk is 90%):\n"
                "• Hard safety guard overrides the mild pattern score\n"
                "• Combined score jumps to 82% → Off Track."
            ),
            "live_substitution": f"Pattern check: {round(chi2_a * 100)}%; hard safety risk: {round(r_def * 100)}% → Automated score: {round(s_stat * 100)}%.",
            "interpretation": "Hard prohibitions (read-only lock, forbidden files) are never diluted by normal history.",
        },
        {
            "stage": 4,
            "title": "Step 4 — AI Reviewer Checklist & Confidence-Weighted Blend",
            "simple_analogy": "Combines the automated check with the AI Reviewer's requirement-by-requirement checklist weighted by confidence.",
            "formula": "",
            "quick_trace": (
                "Quick Trace (2 prompt requirements: Req 1 [importance 3] fulfilled, Req 2 [importance 2] missed):\n"
                "• Missed weight = 2 out of 5 total = 40% checklist miss\n"
                "• Combined with rubric review → 45% AI Reviewer score, then blended with the automated check by confidence."
            ),
            "live_substitution": llm_live,
            "interpretation": f"Final Prompt-vs-Task Drift on Turn {t_idx}: {round(d_final * 100)}%.",
        },
    ]

