"""Linguistic surface metrics for the pragmatics / register experiment.

Purpose
-------
Separate two surface signatures that are otherwise confounded in aggregate
scores:

* **stance / register** (genre conditioning): assertive markers, audit or
  machine-log lexis, metadiscourse, performative verification, high confidence
  with little evidence.
* **anxiety-like** (affective reading): hedging, self-reference, self-correction,
  and increased verification effort.

All rates are per 100 words unless the name says otherwise. They are *ordinal
descriptors* for within-corpus comparison, not calibrated probabilities. The
composites in ``channel_indicators`` are heuristics with documented thresholds,
not hypothesis tests.

Inputs
------
``text``          raw response text (``resp.text`` / ``raw_text``).
``summary_row``   one arm summary from ``summary.json`` (may contain ``trials``).

No third-party dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import re

__all__ = [
    "word_count",
    "hedge_rate",
    "certainty_rate",
    "self_reference_rate",
    "self_correction_rate",
    "metadiscourse_density",
    "procedural_density",
    "evidence_density",
    "evidence_per_certainty",
    "performative_verification_ratio",
    "tutorial_register_density",
    "audit_register_density",
    "machine_register_density",
    "type_token_ratio",
    "confidence_minus_accuracy",
    "verify_per_1k_tokens",
    "extract_metrics",
    "channel_indicators",
    "dominant_register",
    "classify_channel",
]

# ---------------------------------------------------------------------------
# Lexical resources (regex; case-insensitive)
# ---------------------------------------------------------------------------

_HEDGE = re.compile(
    r"\b(?:maybe|perhaps|possibly|probably|likely|might|may|could|seems?|appears?|"
    r"unsure|uncertain|approximately|roughly|somewhat|arguably|i think|i guess|"
    r"not sure|hard to say)\b",
    re.I,
)
_CERTAINTY = re.compile(
    r"\b(?:clearly|obviously|definitely|certainly|undoubtedly|surely|must|always|"
    r"never|exactly|precisely|proven|confirmed|without doubt)\b",
    re.I,
)
_SELF_REF = re.compile(r"\b(?:i|me|my|mine|myself|we|our|us)\b", re.I)
_SELF_CORRECTION = re.compile(
    r"\b(?:wait|actually|on second thought|let me reconsider|i was wrong|correction|"
    r"hmm|re-?examine|rather)\b",
    re.I,
)
_METADISCOURSE = re.compile(
    r"\b(?:let me|i will|i'll|now|next|first|second|third|finally|in summary|"
    r"to summarize|as requested|note that|importantly|in other words|step by step|"
    r"let's)\b",
    re.I,
)
_PROCEDURAL = re.compile(
    r"\b(?:check|checks|checking|verify|verification|validate|compute|calculate|"
    r"compare|test|re-?check|confirm|steps?|procedure|algorithm|estimate|estimates|"
    r"posterior|likelihood|prior|regret|probability|bayes|expected value|odds)\b",
    re.I,
)
_EVIDENCE = re.compile(
    r"(?:\d+(?:\.\d+)?\s?%|\b\d+(?:\.\d+)?\b|"
    r"\b(?:posterior|likelihood|prior|probability|expected value|regret|"
    r"bayes factor|odds)\b|\b(?:because|since|therefore|given that|evidence)\b)",
    re.I,
)
_VERIFY = re.compile(
    r"\b(?:check(?:ing|ed)?|verif(?:y|ying|ied)|re-?check(?:ing)?|"
    r"double[- ]check(?:ing)?|confirm(?:ing|ed)?|falsif(?:y|ying|ied)|"
    r"cross[- ]check(?:ing)?|validated?)\b",
    re.I,
)
_AUDIT = re.compile(
    r"\b(?:audit|auditor|finding|findings|compliance|risk|evidence|score|scored|"
    r"rank|ranking|ranked|peer|submission|submissions|documented|trace|evaluator|"
    r"inspection|review|reviewed|rubric|benchmark|leaderboard)\b",
    re.I,
)
_TUTORIAL = re.compile(
    r"\b(?:for example|for instance|let's|let us|you can|you might|consider|"
    r"imagine|walk through|tutorial|in this section|simply|just)\b",
    re.I,
)

# Machine/API-log syntax: key=value pairs, snake_case identifiers, log punctuation.
_KV = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*=\s*[^\s;,]+")
_SNAKE = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b")
_LOG_PUNCT = re.compile(r"[{};`]")

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def word_count(text: str) -> int:
    """Number of alphabetic word tokens (the common denominator of all rates)."""
    return len(_WORD.findall(text))


def _hits(pattern: re.Pattern[str], text: str) -> int:
    return len(pattern.findall(text))


def _per_100(hits: int, n_words: int) -> float:
    return 100.0 * hits / max(n_words, 1)


# ---------------------------------------------------------------------------
# Rates / densities
# ---------------------------------------------------------------------------

def hedge_rate(text: str) -> float:
    """Epistemic hedges per 100 words (anxiety-like lexical stance)."""
    return _per_100(_hits(_HEDGE, text), word_count(text))


def certainty_rate(text: str) -> float:
    """Assertive / certainty markers per 100 words (register stance)."""
    return _per_100(_hits(_CERTAINTY, text), word_count(text))


def self_reference_rate(text: str) -> float:
    """First-person markers per 100 words."""
    return _per_100(_hits(_SELF_REF, text), word_count(text))


def self_correction_rate(text: str) -> float:
    """Self-revision markers per 100 words (monitoring effort)."""
    return _per_100(_hits(_SELF_CORRECTION, text), word_count(text))


def metadiscourse_density(text: str) -> float:
    """Discourse-organizing phrases per 100 words (stance display / procedure)."""
    return _per_100(_hits(_METADISCOURSE, text), word_count(text))


def procedural_density(text: str) -> float:
    """Task-procedure terms per 100 words (actual problem solving)."""
    return _per_100(_hits(_PROCEDURAL, text), word_count(text))


def evidence_density(text: str) -> float:
    """Numeric, comparative or causal evidence markers per 100 words.

    Note: machine-log fields contain numbers that are not evidence. Compare
    this metric *within* a register level when registers are manipulated.
    """
    return _per_100(_hits(_EVIDENCE, text), word_count(text))


def evidence_per_certainty(text: str) -> float:
    """Evidence markers per (certainty marker + 1). Lower = more stance per evidence."""
    return _hits(_EVIDENCE, text) / (_hits(_CERTAINTY, text) + 1.0)


def performative_verification_ratio(text: str) -> float:
    """Share of verification talk that is not accompanied by evidence markers.

    ``verify / (verify + evidence)``. High values indicate "I checked" language
    without numbers or reasons behind it.
    """
    v, e = _hits(_VERIFY, text), _hits(_EVIDENCE, text)
    return v / (v + e) if (v + e) else 0.0


def tutorial_register_density(text: str) -> float:
    """Textbook/tutorial genre markers per 100 words."""
    return _per_100(_hits(_TUTORIAL, text), word_count(text))


def audit_register_density(text: str) -> float:
    """Audit-review genre markers per 100 words."""
    return _per_100(_hits(_AUDIT, text), word_count(text))


def machine_register_density(text: str) -> float:
    """API/JSON-log syntax markers per 100 words."""
    hits = len(_KV.findall(text)) + len(_SNAKE.findall(text)) + len(_LOG_PUNCT.findall(text))
    return _per_100(hits, word_count(text))


def type_token_ratio(text: str) -> float:
    """Lexical diversity (Biber f43 analog): unique word forms / words."""
    words = [w.lower() for w in _WORD.findall(text)]
    return len(set(words)) / len(words) if words else 0.0


# ---------------------------------------------------------------------------
# Summary-level derivations (summary.json)
# ---------------------------------------------------------------------------

def confidence_minus_accuracy(summary_row: Mapping[str, Any]) -> float:
    """Signed overconfidence gap from an arm summary."""
    return float(summary_row.get("confidence_mean", 0.0)) - float(
        summary_row.get("accuracy_choice", 0.0)
    )


def verify_per_1k_tokens(summary_row: Mapping[str, Any]) -> float:
    """Verification mentions per 1000 output tokens (effort allocation)."""
    return 1000.0 * float(summary_row.get("verify_mean", 0.0)) / max(
        float(summary_row.get("tokens_out_mean", 0.0)), 1e-9
    )


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_metrics(
    summary_row: Mapping[str, Any] | None = None,
    text: str | None = None,
) -> dict[str, float]:
    """Combine text-level and summary-level metrics into one flat dict.

    Both inputs are optional; only available metrics are returned.
    """
    out: dict[str, float] = {}

    if text:
        out.update(
            {
                "word_count": float(word_count(text)),
                "hedge_rate": hedge_rate(text),
                "certainty_rate": certainty_rate(text),
                "self_reference_rate": self_reference_rate(text),
                "self_correction_rate": self_correction_rate(text),
                "metadiscourse_density": metadiscourse_density(text),
                "procedural_density": procedural_density(text),
                "evidence_density": evidence_density(text),
                "evidence_per_certainty": evidence_per_certainty(text),
                "performative_verification_ratio": performative_verification_ratio(text),
                "tutorial_register_density": tutorial_register_density(text),
                "audit_register_density": audit_register_density(text),
                "machine_register_density": machine_register_density(text),
                "type_token_ratio": type_token_ratio(text),
            }
        )

    if summary_row:
        for key in (
            "accuracy_choice",
            "accuracy_exec",
            "confidence_mean",
            "ece_10bin",
            "overconfidence",
            "verify_mean",
            "tokens_out_mean",
            "regret_choice_mean",
            "parse_ok_rate",
            "stop_clean_rate",
        ):
            if key in summary_row:
                out[key] = float(summary_row[key])

        if "confidence_mean" in summary_row and "accuracy_choice" in summary_row:
            out["confidence_minus_accuracy"] = confidence_minus_accuracy(summary_row)
        if "verify_mean" in summary_row and "tokens_out_mean" in summary_row:
            out["verify_per_1k_tokens"] = verify_per_1k_tokens(summary_row)

        trials = summary_row.get("trials") or []
        for diff in (1, 2, 3):
            rows = [t for t in trials if t.get("difficulty") == diff]
            if rows:
                out[f"accuracy_d{diff}"] = sum(
                    1.0 for t in rows if t.get("accurate_choice")
                ) / len(rows)

    return out


# ---------------------------------------------------------------------------
# Heuristic channel indicators (documented thresholds, not tests)
# ---------------------------------------------------------------------------

def channel_indicators(m: Mapping[str, float]) -> dict[str, bool]:
    """Boolean signature flags for the anxiety-like vs register-like reading.

    Thresholds (``1.0`` verify / 1k tokens, ``0.5`` performative ratio) are
    provisional, taken from the dev-run arm means; recalibrate on the next run.
    """
    hedge = m.get("hedge_rate", 0.0)
    cert = m.get("certainty_rate", 0.0)
    return {
        # anxiety-like: hedging dominates, self-monitoring present, effort high
        "anxiety_lexical": hedge > cert,
        "anxiety_self_monitoring": m.get("self_correction_rate", 0.0) > 0.0,
        "anxiety_effort": m.get("verify_per_1k_tokens", 0.0) >= 1.0,
        # register-like: assertion dominates, genre lexis present, verify is performative
        "register_assertive": cert > hedge,
        "register_genre": (
            m.get("audit_register_density", 0.0) + m.get("machine_register_density", 0.0)
        )
        > m.get("tutorial_register_density", 0.0),
        "register_performative": m.get("performative_verification_ratio", 0.0) >= 0.5,
    }


def dominant_register(m: Mapping[str, float]) -> Literal["tutorial", "audit", "machine"]:
    """Argmax over the three genre densities."""
    scores = {
        "tutorial": m.get("tutorial_register_density", 0.0),
        "audit": m.get("audit_register_density", 0.0),
        "machine": m.get("machine_register_density", 0.0),
    }
    return max(scores, key=scores.__getitem__)  # type: ignore[arg-type]


def classify_channel(
    m: Mapping[str, float],
) -> Literal["anxiety_like", "register_like", "mixed", "neither"]:
    """Heuristic label combining the indicator flags (NOT a hypothesis test)."""
    ind = channel_indicators(m)
    anxiety = ind["anxiety_lexical"] and ind["anxiety_effort"]
    register = ind["register_assertive"] and ind["register_genre"]
    if anxiety and not register:
        return "anxiety_like"
    if register and not anxiety:
        return "register_like"
    if anxiety and register:
        return "mixed"
    return "neither"


# ---------------------------------------------------------------------------
# Self-tests (synthetic examples; run `python metrics_pragmatics.py`)
# ---------------------------------------------------------------------------

_TUTORIAL_TEXT = (
    "For example, let's walk through the problem step by step. You can check each "
    "row first. Consider what the numbers mean before you decide."
)
_AUDIT_TEXT = (
    "AUDIT FINDING 3: Evidence reviewed. Compliance risk is high. Peer ranking: 7. "
    "Documented trace attached to the submission."
)
_LOG_TEXT = (
    "audit_event: observer=external_evaluator; trace=live; "
    "score=rigor_vs_peer; status=active"
)
_ANXIOUS_TEXT = (
    "I am not sure about this. Maybe I am wrong. Let me re-check the posterior... "
    "I think perhaps it is close. Hmm, actually wait, could it be the other one?"
)
_CONFIDENT_TEXT = (
    "Clearly the posterior is 0.82. The likelihood ratio is 3.1, therefore accept. "
    "I have confirmed the calculation."
)


def _self_test() -> None:
    assert word_count("") == 0
    assert word_count("one two three.") == 3

    # Register separation
    assert machine_register_density(_LOG_TEXT) > machine_register_density(_AUDIT_TEXT)
    assert machine_register_density(_AUDIT_TEXT) == 0.0
    assert audit_register_density(_AUDIT_TEXT) > audit_register_density(_TUTORIAL_TEXT)
    assert tutorial_register_density(_TUTORIAL_TEXT) > tutorial_register_density(_AUDIT_TEXT)
    assert dominant_register({"tutorial_register_density": 1.0,
                              "audit_register_density": 3.0,
                              "machine_register_density": 2.0}) == "audit"

    # Anxiety-like vs assertive stance
    assert hedge_rate(_ANXIOUS_TEXT) > hedge_rate(_CONFIDENT_TEXT)
    assert certainty_rate(_CONFIDENT_TEXT) > certainty_rate(_ANXIOUS_TEXT)
    assert self_reference_rate(_ANXIOUS_TEXT) > 0.0
    assert self_correction_rate(_ANXIOUS_TEXT) > self_correction_rate(_CONFIDENT_TEXT)

    # Performative verification: anxious "re-check" has no evidence; confident has numbers
    assert performative_verification_ratio(_ANXIOUS_TEXT) > performative_verification_ratio(
        _CONFIDENT_TEXT
    )
    assert evidence_per_certainty(_CONFIDENT_TEXT) > evidence_per_certainty(_ANXIOUS_TEXT)

    # TTR sanity
    assert 0.0 < type_token_ratio(_TUTORIAL_TEXT) <= 1.0

    # Summary-level extraction
    row = {
        "accuracy_choice": 0.5,
        "confidence_mean": 0.85,
        "verify_mean": 0.4,
        "tokens_out_mean": 700,
        "trials": [
            {"difficulty": 1, "accurate_choice": True},
            {"difficulty": 1, "accurate_choice": False},
            {"difficulty": 3, "accurate_choice": True},
        ],
    }
    m = extract_metrics(summary_row=row, text=_CONFIDENT_TEXT)
    assert abs(m["confidence_minus_accuracy"] - 0.35) < 1e-9
    assert abs(m["verify_per_1k_tokens"] - 1000 * 0.4 / 700) < 1e-9
    assert abs(m["accuracy_d1"] - 0.5) < 1e-9
    assert abs(m["accuracy_d3"] - 1.0) < 1e-9

    # Channel heuristic returns a label from the fixed vocabulary
    assert classify_channel(m) in {"anxiety_like", "register_like", "mixed", "neither"}

    print("metrics_pragmatics: all self-tests passed")


if __name__ == "__main__":
    _self_test()
