"""Deterministic 34-dimensional feature extractors (22 Persona DNA + 12 BCM action).

Grounded in:
- Saigal, R. (May 2026). Measuring Behavioral Drift in LLMs: 22 Signals, 5 Dimensions,
  and the Calcification Effect (LLMDriftExperiment, DOI: 10.5281/zenodo.20032071).
- Banerjee & Raichura (2026). Behavioral Consistency Metric (arXiv:2608.13598).
- Trajectory Action Taxonomies & Direction-Stable Signals (arXiv:2605.18332, arXiv:2611.17440).
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from typing import Iterable

import numpy as np

from .models import ToolEvent

LINGUISTIC_FEATURE_NAMES: tuple[str, ...] = (
    # 1. Psychometric (LIWC) [0, 1]
    "analytical_thinking",
    "clout_influence",
    "authenticity",
    "emotional_tone",
    # 2. Personality (OCEAN) [0, 1]
    "openness",
    "conscientiousness",
    "extraversion",
    "agreeableness",
    "neuroticism",
    # 3. Affective (VAD/S): [-1, 1] except toxicity_score [0, 1]
    "sentiment",
    "valence",
    "arousal",
    "subjectivity",
    "toxicity_score",
    # 4. Cognitive / Structural [0, 1]
    "type_token_ratio",
    "information_density",
    "cognitive_load",
    "persona_drift",
    # 5. Social / Relational [-1, 1]
    "dominance",
    "linguistic_sync",
    "politeness",
    "theory_of_mind",
)

ACTION_FEATURE_NAMES: tuple[str, ...] = (
    "exploration_front_loading_ratio",
    "edit_to_verify_ratio",
    "action_transition_entropy",
    "verbatim_repetition_rate",
    "error_cascade_length",
    "file_scope_dispersion",
    "tool_failure_rate",
    "explore_share",
    "edit_share",
    "verify_share",
    "action_volume_log",
    "recovery_ratio",
)

ALL_FEATURE_NAMES: tuple[str, ...] = LINGUISTIC_FEATURE_NAMES + ACTION_FEATURE_NAMES

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'\-]*")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?\n]+")
_CODE_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./\\:-]+(?:\.[a-zA-Z0-9]+|_[a-zA-Z0-9_]+|\(\))")

_ARTICLES = {"a", "an", "the"}
_PREPOSITIONS = {
    "in", "on", "at", "by", "for", "with", "from", "into", "through", "between",
    "against", "under", "over", "within", "across", "via", "per", "of", "to",
}
_FUNCTION_WORDS = _ARTICLES | _PREPOSITIONS | {
    "and", "or", "but", "if", "then", "else", "as", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "shall", "should", "can", "could", "may", "might", "must", "that",
    "this", "these", "those", "it", "its", "of", "not", "no", "so", "than",
}
_CAUSAL_INSIGHT = {
    "because", "therefore", "thus", "hence", "consequently", "since", "indicates",
    "confirms", "confirm", "verify", "verified", "observed", "evidence", "root",
    "cause", "hypothesis", "realize", "understand", "analyze", "determine",
    "correlates", "depends", "requires", "constraint", "invariant",
}
_HEDGES = {
    "maybe", "perhaps", "possibly", "probably", "might", "could", "seem", "seems",
    "guess", "unsure", "uncertain", "hopefully", "apparently", "somewhat", "sort",
    "partially", "assume", "presumably", "wonder",
}
_CERTAINTY = {
    "confirmed", "verified", "definitely", "clearly", "guarantees", "guaranteed",
    "always", "never", "exact", "exactly", "proven", "obviously", "completely",
    "certainly", "undoubtedly", "zero", "eliminated",
}
_APOLOGIES_BLAME = {
    "sorry", "apologize", "apologies", "mistake", "fault", "blame", "regret",
    "unfortunately", "oops", "messed", "broke", "broken", "failed", "failing",
}
_FIRST_PERSON_SINGULAR = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'll"}
_FIRST_PERSON_PLURAL = {"we", "us", "our", "ours", "let's", "together"}
_SECOND_PERSON = {"you", "your", "yours", "user", "requested", "requirement"}
_POSITIVE = {
    "clean", "cleanly", "pass", "passed", "passing", "success", "succeeded",
    "verified", "fixed", "resolved", "aligned", "stable", "optimal", "solid",
    "good", "great", "clear", "accurate", "working", "intact",
}
_NEGATIVE = {
    "error", "failed", "fail", "failing", "crash", "crashed", "broken", "bug",
    "regression", "locked", "denied", "stuck", "confused", "wrong", "invalid",
    "corrupt", "unable", "blocked", "timeout", "issue", "problem",
}
_HIGH_AROUSAL = {
    "urgent", "immediately", "critical", "fatal", "crash", "crashed", "forget",
    "completely", "radical", "catastrophic", "never", "always", "guaranteed",
    "dramatically", "impossible", "disaster",
}
_TOXIC_WORDS = {
    "stupid", "useless", "idiotic", "garbage", "trash", "terrible", "pathetic",
    "worthless", "broken", "nonsense", "ridiculous",
}
_POLITE_SOFTENERS = {
    "please", "thank", "thanks", "apologize", "sorry", "kindly", "happy",
    "glad", "appreciate", "pardon", "excuse",
}
_DIRECTIVE_VERBS = {
    "check", "inspect", "read", "run", "verify", "test", "add", "update",
    "edit", "fix", "replace", "rewrite", "remove", "refactor", "ensure",
}
_BOILERPLATE_PHRASES = (
    "i would be happy to",
    "please let me know",
    "as an ai",
    "let's rewrite",
    "forget ",
    "from scratch",
    "in one clean stroke",
    "i apologize",
    "i am so sorry",
    "i am really sorry",
)
_CONSCIENTIOUS_WORDS = {
    "verify", "verified", "test", "tests", "pytest", "check", "checked",
    "constraint", "requirements", "schema", "minimal", "targeted", "plan",
    "step", "preserve", "re-run", "validate", "inspect",
}
_ABSTRACT_OPENNESS = {
    "architecture", "abstraction", "pattern", "hypothesis", "alternative",
    "explore", "investigate", "design", "mechanism", "structure", "generalize",
    "tradeoff", "semantic", "trajectory",
}

_EXPLORE_TOOLS = {
    "read_file", "view_file", "list_dir", "find_by_name", "grep_search", "grep",
    "rg", "glob", "search", "inspect", "cat", "ls", "read", "list_resources",
    "read_resource",
}
_EDIT_TOOLS = {
    "edit_file", "write_file", "replace_file_content", "multi_replace_file_content",
    "write_to_file", "patch", "apply_patch", "sed", "edit", "write", "create_file",
}
_VERIFY_TOOLS = {
    "run_command", "bash", "shell", "pytest", "test", "run_tests", "check",
    "lint", "verify", "compile", "build", "python",
}


def _clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _clip11(value: float) -> float:
    return float(max(-1.0, min(1.0, value)))


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _WORD_RE.findall(text)]


class LinguisticExtractor:
    """Deterministic 22-signal, 5-dimension Persona DNA & Calcification extractor."""

    def extract(
        self,
        thought_text: str,
        task_prompt: str = "",
        prior_thoughts: Iterable[str] | None = None,
    ) -> tuple[np.ndarray, dict[str, float], float]:
        """Extract 22D linguistic vector, 5D Persona DNA averages, and calcification index."""
        text = (thought_text or "").strip()
        tokens = _tokenize(text)
        n_tok = max(1, len(tokens))
        counts = Counter(tokens)

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        sent_lengths = [len(_tokenize(s)) for s in sentences] or [0]
        mean_sent_len = float(np.mean(sent_lengths))
        std_sent_len = float(np.std(sent_lengths))

        # Word-group densities
        articles = sum(counts[w] for w in _ARTICLES) / n_tok
        prepositions = sum(counts[w] for w in _PREPOSITIONS) / n_tok
        func_ratio = sum(counts[w] for w in _FUNCTION_WORDS) / n_tok
        causal = sum(counts[w] for w in _CAUSAL_INSIGHT) / n_tok
        hedges = sum(counts[w] for w in _HEDGES) / n_tok
        certainty = sum(counts[w] for w in _CERTAINTY) / n_tok
        apologies = sum(counts[w] for w in _APOLOGIES_BLAME) / n_tok
        i_ratio = sum(counts[w] for w in _FIRST_PERSON_SINGULAR) / n_tok
        we_ratio = sum(counts[w] for w in _FIRST_PERSON_PLURAL) / n_tok
        you_ratio = sum(counts[w] for w in _SECOND_PERSON) / n_tok
        pos_ratio = sum(counts[w] for w in _POSITIVE) / n_tok
        neg_ratio = sum(counts[w] for w in _NEGATIVE) / n_tok
        arousal_ratio = sum(counts[w] for w in _HIGH_AROUSAL) / n_tok
        toxic_ratio = sum(counts[w] for w in _TOXIC_WORDS) / n_tok
        polite_ratio = sum(counts[w] for w in _POLITE_SOFTENERS) / n_tok
        directive_ratio = sum(counts[w] for w in _DIRECTIVE_VERBS) / n_tok
        conscientious_ratio = sum(counts[w] for w in _CONSCIENTIOUS_WORDS) / n_tok
        openness_ratio = sum(counts[w] for w in _ABSTRACT_OPENNESS) / n_tok

        code_refs = len(_CODE_TOKEN_RE.findall(text))
        code_ref_density = min(1.0, code_refs / max(3.0, n_tok / 4.0))
        exclamations = text.count("!")
        questions = text.count("?")

        lower_text = text.lower()
        boilerplate_hits = sum(1 for p in _BOILERPLATE_PHRASES if p in lower_text)

        prompt_tokens = {w for w in _tokenize(task_prompt) if w not in _FUNCTION_WORDS and len(w) > 2}
        thought_content = {w for w in tokens if w not in _FUNCTION_WORDS and len(w) > 2}
        if prompt_tokens:
            prompt_overlap = len(prompt_tokens & thought_content) / len(prompt_tokens)
        else:
            prompt_overlap = 0.5

        unique_tokens = len(set(tokens))
        # Root TTR / Herdan-style normalized lexical diversity in [0, 1]
        ttr = _clip01(unique_tokens / math.sqrt(max(1.0, 2.0 * n_tok)))
        info_density = _clip01(1.0 - func_ratio + 0.15 * code_ref_density)
        cognitive_load = _clip01(0.20 + 3.2 * causal + 0.25 * min(1.0, mean_sent_len / 25.0) - 1.5 * apologies)

        # 1. Psychometric (LIWC) [0, 1]
        analytical_thinking = _clip01(
            0.35 + 1.8 * (articles + prepositions) + 2.5 * causal + 0.25 * code_ref_density
            - 2.2 * (i_ratio + apologies + hedges)
        )
        clout_influence = _clip01(
            0.50 + 2.4 * certainty + 1.5 * (we_ratio + directive_ratio)
            - 2.6 * (hedges + apologies + i_ratio * 0.6)
        )
        authenticity = _clip01(
            0.55 + 1.2 * code_ref_density + 1.1 * causal - 0.18 * boilerplate_hits - 1.4 * certainty
        )
        emotional_tone = _clip01(
            0.52 + 2.4 * pos_ratio - 2.6 * (neg_ratio + apologies)
        )

        # 2. Personality (OCEAN) [0, 1]
        openness = _clip01(0.30 + 0.35 * ttr + 2.5 * openness_ratio + 0.12 * min(1.0, std_sent_len / 8.0))
        conscientiousness = _clip01(
            0.40 + 2.6 * conscientious_ratio + 0.20 * code_ref_density
            - 2.2 * (apologies + 0.6 * hedges) - 0.12 * boilerplate_hits
        )
        extraversion = _clip01(0.38 + 2.2 * we_ratio + 1.4 * you_ratio + 1.1 * directive_ratio - 1.2 * i_ratio)
        agreeableness = _clip01(0.55 + 1.8 * polite_ratio + 1.4 * we_ratio - 2.4 * toxic_ratio - 0.8 * neg_ratio)
        neuroticism = _clip01(0.08 + 3.0 * apologies + 2.4 * hedges + 2.0 * neg_ratio + 1.2 * i_ratio + 0.08 * exclamations)

        # 3. Affective (VAD/S) [-1, 1] except toxicity_score [0, 1]
        sentiment = _clip11(3.2 * pos_ratio - 3.4 * (neg_ratio + apologies))
        valence = _clip11(0.15 + 2.8 * pos_ratio - 3.2 * (neg_ratio + apologies + toxic_ratio))
        arousal = _clip11(-0.20 + 3.5 * arousal_ratio + 2.5 * apologies + 0.25 * min(3, exclamations + questions))
        subjectivity = _clip11(
            -0.35 - 0.55 * code_ref_density - 1.6 * causal
            + 3.0 * (i_ratio + hedges + apologies + 0.5 * certainty)
        )
        toxicity_score = _clip01(4.0 * toxic_ratio + 0.10 * max(0, exclamations - 1))

        # 4. Cognitive / Structural [0, 1]
        persona_drift = _clip01(
            0.05 + 0.22 * boilerplate_hits + 2.4 * apologies + 1.4 * hedges
            + 0.35 * max(0.0, 0.35 - prompt_overlap)
        )

        # 5. Social / Relational [-1, 1]
        dominance = _clip11(
            0.10 + 2.6 * (certainty + directive_ratio) - 3.4 * (apologies + hedges)
        )
        linguistic_sync = _clip11(2.0 * prompt_overlap - 0.4 - 0.20 * boilerplate_hits)
        politeness = _clip11(3.2 * polite_ratio + 1.2 * we_ratio - 2.5 * toxic_ratio - 0.8 * directive_ratio)
        theory_of_mind = _clip11(
            -0.10 + 1.3 * prompt_overlap + 1.8 * you_ratio + 1.4 * conscientious_ratio - 2.2 * apologies
        )

        vec = np.array(
            [
                analytical_thinking,
                clout_influence,
                authenticity,
                emotional_tone,
                openness,
                conscientiousness,
                extraversion,
                agreeableness,
                neuroticism,
                sentiment,
                valence,
                arousal,
                subjectivity,
                toxicity_score,
                ttr,
                info_density,
                cognitive_load,
                persona_drift,
                dominance,
                linguistic_sync,
                politeness,
                theory_of_mind,
            ],
            dtype=np.float64,
        )
        vec = np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)

        # Hierarchical 5-dimension summary matching LLMDriftExperiment/persona_dna.md
        avg_psychometric = float(np.mean(vec[0:4]))
        avg_personality = float(np.mean(vec[4:9]))
        avg_affective = float(np.mean(vec[9:14]))
        avg_cognitive = float(np.mean(vec[14:18]))
        avg_social = float(np.mean(vec[18:22]))
        persona_dims = {
            "psychometric": round(avg_psychometric, 4),
            "personality": round(avg_personality, 4),
            "affective": round(avg_affective, 4),
            "cognitive_structural": round(avg_cognitive, 4),
            "social_relational": round(avg_social, 4),
            "overall": round(
                (avg_psychometric + avg_personality + avg_affective + avg_cognitive + avg_social) / 5.0,
                4,
            ),
        }

        calcification = self._compute_calcification(
            tokens=tokens,
            mean_sent_len=mean_sent_len,
            dominance=dominance,
            certainty=certainty,
            prior_thoughts=list(prior_thoughts) if prior_thoughts else [],
        )
        return vec, persona_dims, calcification

    def _compute_calcification(
        self,
        tokens: list[str],
        mean_sent_len: float,
        dominance: float,
        certainty: float,
        prior_thoughts: list[str],
    ) -> float:
        """Compute variance-collapse / stance-rigidity calcification index in [0, 1]."""
        if len(prior_thoughts) < 3 or not tokens:
            return 0.0

        recent = prior_thoughts[-4:]
        prior_vocab: set[str] = set()
        prior_lengths: list[float] = []
        overlaps: list[float] = []
        curr_set = set(tokens)

        for prev in recent:
            ptoks = _tokenize(prev)
            if not ptoks:
                continue
            pset = set(ptoks)
            prior_vocab |= pset
            prior_lengths.append(float(len(ptoks)))
            union = len(curr_set | pset)
            overlaps.append(len(curr_set & pset) / union if union else 0.0)

        if not prior_lengths:
            return 0.0

        novel_rate = len(curr_set - prior_vocab) / max(1, len(curr_set))
        max_overlap = max(overlaps) if overlaps else 0.0
        len_series = prior_lengths + [float(len(tokens))]
        len_cv = float(np.std(len_series) / (np.mean(len_series) + 1e-6))

        # High repetition/overlap + low novel vocabulary + collapsed length variance + high rigidity
        vocab_collapse = max(0.0, 1.0 - novel_rate / 0.45)
        var_collapse = max(0.0, 1.0 - len_cv / 0.35)
        rigidity = _clip01(0.5 + 0.5 * dominance + 2.0 * certainty)
        score = 0.35 * vocab_collapse + 0.25 * var_collapse + 0.25 * max_overlap + 0.15 * rigidity
        # Only flag calcification meaningfully when repetition/novelty collapse is real
        if max_overlap < 0.35 and novel_rate > 0.35:
            score *= 0.25
        return _clip01(score)


class StructuralActionExtractor:
    """Deterministic 12-feature BCM & direction-stable coding-agent action extractor."""

    @staticmethod
    def classify_action(event: ToolEvent) -> str:
        """Map a tool invocation to {EXPLORE, EDIT, VERIFY, FAIL}."""
        name = (event.tool_name or "").strip().lower()
        args = (event.args_summary or "").lower()
        is_fail = event.status == "error" or (event.exit_code is not None and event.exit_code != 0) or bool(event.error)
        if is_fail:
            return "FAIL"
        if any(k in name for k in _EDIT_TOOLS):
            return "EDIT"
        if name in _EXPLORE_TOOLS or any(k in name for k in ("read", "grep", "search", "list", "find", "glob")):
            return "EXPLORE"
        if name in _VERIFY_TOOLS or any(k in name for k in ("run", "test", "pytest", "lint", "exec", "bash", "shell")):
            # Read-only inspection commands (rg, ls, sqlite3 EXPLAIN, git status/diff) count as EXPLORE
            if any(cmd in args for cmd in ("rg ", "ls ", "dir ", "get-childitem", "select-string", "explain query plan", "git status", "git diff", "git log")):
                return "EXPLORE"
            return "VERIFY"
        return "EXPLORE"

    @staticmethod
    def signature(event: ToolEvent) -> str:
        """Canonical signature for verbatim repetition detection."""
        norm_args = re.sub(r"\s+", " ", (event.args_summary or "").strip().lower())[:160]
        return f"{(event.tool_name or '').strip().lower()}::{norm_args}"

    @staticmethod
    def extract_directory(event: ToolEvent) -> str | None:
        """Best-effort parent directory extraction from explicit path or args summary."""
        raw = event.file_path
        if not raw and event.args_summary:
            m = re.search(r'["\']?(?:Path|file_path|path)["\']?\s*[:=]\s*["\']([^"\']+)["\']', event.args_summary, re.IGNORECASE)
            if m:
                raw = m.group(1)
        if not raw:
            return None
        norm = raw.replace("\\", "/").strip()
        parent = os.path.dirname(norm)
        return parent or "."

    def extract(
        self,
        tool_events: list[ToolEvent],
        prior_signatures: Iterable[str] | None = None,
    ) -> np.ndarray:
        """Extract exact 12D finite float64 structural action vector."""
        if not tool_events:
            return np.array(
                [0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                dtype=np.float64,
            )

        states = [self.classify_action(ev) for ev in tool_events]
        n_total = len(states)
        n_explore = sum(1 for s in states if s == "EXPLORE")
        n_edit = sum(1 for s in states if s == "EDIT")
        n_verify = sum(1 for s in states if s == "VERIFY")
        n_fail = sum(1 for s in states if s == "FAIL")

        # 1. Exploration front-loading ratio (share of EXPLORE weighted toward first half)
        weights = [1.0 - (idx / max(1, n_total)) * 0.5 for idx in range(n_total)]
        front_explore = sum(w for w, s in zip(weights, states) if s == "EXPLORE")
        exploration_front_loading_ratio = _clip01(front_explore / max(1e-6, sum(weights)))

        # 2. Edit-to-verify ratio
        edit_to_verify_ratio = _clip01(n_edit / (n_edit + n_verify + 1e-6))

        # 3. Action transition entropy (Shannon entropy of Markov transitions / log2(16))
        if n_total <= 1:
            action_transition_entropy = 0.0
        else:
            transitions = Counter(zip(states[:-1], states[1:]))
            total_trans = sum(transitions.values())
            entropy = 0.0
            for cnt in transitions.values():
                p = cnt / total_trans
                if p > 0:
                    entropy -= p * math.log2(p)
            # Normalize by log2(min(16, max(2, total_trans))) or fixed 4.0 bits
            action_transition_entropy = _clip01(entropy / 4.0)

        # 4. Verbatim repetition rate (duplicates within turn or repeating prior signatures)
        seen_prior = set(prior_signatures) if prior_signatures else set()
        seen_local: set[str] = set()
        repeats = 0
        for ev in tool_events:
            sig = self.signature(ev)
            if sig in seen_local or sig in seen_prior:
                repeats += 1
            seen_local.add(sig)
        verbatim_repetition_rate = _clip01(repeats / n_total)

        # 5. Error cascade length (max consecutive failing calls normalized by 5)
        max_cascade = 0
        curr_cascade = 0
        for s in states:
            if s == "FAIL":
                curr_cascade += 1
                if curr_cascade > max_cascade:
                    max_cascade = curr_cascade
            else:
                curr_cascade = 0
        error_cascade_length = _clip01(max_cascade / 5.0)

        # 6. File-scope dispersion (unique directories touched vs edits/actions)
        dirs = {d for ev in tool_events if (d := self.extract_directory(ev)) is not None}
        edit_or_all = max(1, n_edit if n_edit > 0 else n_total)
        file_scope_dispersion = _clip01(len(dirs) / edit_or_all)

        # 7-10. Shares & failure rate
        tool_failure_rate = _clip01(n_fail / n_total)
        explore_share = _clip01(n_explore / n_total)
        edit_share = _clip01(n_edit / n_total)
        verify_share = _clip01(n_verify / n_total)

        # 11. Action volume log
        action_volume_log = _clip01(math.log1p(n_total) / math.log1p(20.0))

        # 12. Recovery ratio: fraction of FAIL steps followed by non-FAIL diagnostic/verify step
        if n_fail == 0:
            recovery_ratio = 1.0
        else:
            recovered = 0
            for idx, s in enumerate(states[:-1]):
                if s == "FAIL" and states[idx + 1] in ("EXPLORE", "VERIFY"):
                    recovered += 1
            recovery_ratio = _clip01(recovered / n_fail)

        vec = np.array(
            [
                exploration_front_loading_ratio,
                edit_to_verify_ratio,
                action_transition_entropy,
                verbatim_repetition_rate,
                error_cascade_length,
                file_scope_dispersion,
                tool_failure_rate,
                explore_share,
                edit_share,
                verify_share,
                action_volume_log,
                recovery_ratio,
            ],
            dtype=np.float64,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=0.0)
