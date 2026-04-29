from dataclasses import dataclass
from typing import Optional
from model import predict
from evidence import fetch_evidence, compute_evidence_signal, EvidenceResult, extract_triplet
import re
from data_handler import query_dataset

# -----------------------------
# Known myths
# -----------------------------
KNOWN_FALSE_CLAIMS = [
    "great wall of china is visible from space",
    "humans only use 10 percent of their brain",
    "goldfish have a 3 second memory",
    "lightning never strikes the same place twice",
    "bats are blind",
    "vaccines cause autism"
]

# -----------------------------
# Verdict metadata
# -----------------------------
VERDICT_LABELS = {
    'TRUE': 'Likely True',
    'FALSE': 'Likely False',
    'MIXED': 'Partially True / Nuanced',
    'UNVERIFIABLE': 'Unverifiable',
}

VERDICT_DESCRIPTIONS = {
    'TRUE': 'The available evidence and our model support this claim.',
    'FALSE': 'The available evidence and our model suggest this claim is false or misleading.',
    'MIXED': 'This claim contains elements of truth but requires important qualification.',
    'UNVERIFIABLE': 'We could not find sufficient evidence to confirm or deny this claim.',
}

VERDICT_COLORS = {
    'TRUE': '#0a5c36',
    'FALSE': '#c8102e',
    'MIXED': '#7a4f00',
    'UNVERIFIABLE': '#1a3a7c',
}

VERDICT_BG = {
    'TRUE': '#edf7f2',
    'FALSE': '#fdf2f4',
    'MIXED': '#fef9ec',
    'UNVERIFIABLE': '#eef3fc',
}

# -----------------------------
# Result structure
# -----------------------------
@dataclass
class FactCheckResult:
    claim: str
    verdict: str
    verdict_label: str
    verdict_description: str
    model_prediction: bool
    model_confidence: float
    evidence: EvidenceResult
    evidence_signal: Optional[str]
    final_confidence: float
    color: str
    bg_color: str
    explanation: str

# -----------------------------
# Numeric logic
# -----------------------------
NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10
}

OPERATORS = {
    "plus": "+",
    "minus": "-",
    "times": "*",
    "multiplied": "*",
    "divided": "/"
}


def _check_numeric_claim(claim: str):
    claim = claim.lower().strip()

    # numeric equation
    match = re.match(r'^\s*(\d+)\s*([\+\-\*/])\s*(\d+)\s*=\s*(\d+)\s*$', claim)
    if match:
        a, op, b, result = match.groups()
        a, b, result = int(a), int(b), int(result)

        try:
            if op == '+':
                return (a + b) == result
            elif op == '-':
                return (a - b) == result
            elif op == '*':
                return (a * b) == result
            elif op == '/':
                return (a / b) == result
        except:
            return None

    # text math
    words = claim.split()
    try:
        nums = []
        op = None
        result = None

        for i, word in enumerate(words):
            if word in NUM_WORDS:
                nums.append(NUM_WORDS[word])
            if word in OPERATORS:
                op = OPERATORS[word]
            if word in ["equals", "equal", "is"] and i + 1 < len(words):
                if words[i + 1] in NUM_WORDS:
                    result = NUM_WORDS[words[i + 1]]

        if len(nums) >= 2 and op and result is not None:
            a, b = nums[0], nums[1]
            if op == '+':
                return (a + b) == result
            elif op == '-':
                return (a - b) == result
            elif op == '*':
                return (a * b) == result
            elif op == '/':
                return (a / b) == result
    except:
        return None

    return None

# -----------------------------
# Main function
# -----------------------------
def check_claim(claim):
    claim_lower = claim.lower()

    result, info = query_dataset(claim)

    if result is not None:
        evidence = fetch_evidence(claim)
        verdict_key = 'TRUE' if result else 'FALSE'

        return FactCheckResult(
            claim=claim,
            verdict=verdict_key,
            verdict_label=VERDICT_LABELS[verdict_key],
            verdict_description=info,
            model_prediction=result,
            model_confidence=1.0,
            evidence=evidence,
            evidence_signal='supports' if result else 'contradicts',
            final_confidence=1.0,
            color=VERDICT_COLORS[verdict_key],
            bg_color=VERDICT_BG[verdict_key],
            explanation="Answer derived directly from structured dataset."
        )
    # Numeric check
    numeric_result = _check_numeric_claim(claim)
    if numeric_result is not None:
        evidence = fetch_evidence(claim)
        verdict_key = 'TRUE' if numeric_result else 'FALSE'

        return FactCheckResult(
            claim=claim,
            verdict=verdict_key,
            verdict_label=VERDICT_LABELS[verdict_key],
            verdict_description="This claim was evaluated using deterministic calculation.",
            model_prediction=numeric_result,
            model_confidence=1.0,
            evidence=evidence,
            evidence_signal='supports' if numeric_result else 'contradicts',
            final_confidence=1.0,
            color=VERDICT_COLORS[verdict_key],
            bg_color=VERDICT_BG[verdict_key],
            explanation="Evaluated using mathematical reasoning."
        )

    # Myth override
    for myth in KNOWN_FALSE_CLAIMS:
        if myth in claim_lower:
            evidence = fetch_evidence(claim)
            return FactCheckResult(
                claim=claim,
                verdict='FALSE',
                verdict_label=VERDICT_LABELS['FALSE'],
                verdict_description=VERDICT_DESCRIPTIONS['FALSE'],
                model_prediction=False,
                model_confidence=0.9,
                evidence=evidence,
                evidence_signal='contradicts',
                final_confidence=0.9,
                color=VERDICT_COLORS['FALSE'],
                bg_color=VERDICT_BG['FALSE'],
                explanation="This claim matches a known myth."
            )

    # Normal pipeline
    ml_pred, ml_conf = predict(claim)
    evidence = fetch_evidence(claim)
    ev_signal = compute_evidence_signal(evidence)

    verdict, final_conf = _combine(ml_pred, ml_conf, ev_signal, evidence)

    if ev_signal == 'contradicts':
        explanation = "Evidence contradicts the claim."
    elif ev_signal == 'supports':
        explanation = "Evidence supports the claim."
    else:
        explanation = "Insufficient strong evidence; relying on model prediction."

    return FactCheckResult(
        claim=claim,
        verdict=verdict,
        verdict_label=VERDICT_LABELS[verdict],
        verdict_description=VERDICT_DESCRIPTIONS[verdict],
        model_prediction=ml_pred,
        model_confidence=ml_conf,
        evidence=evidence,
        evidence_signal=ev_signal,
        final_confidence=final_conf,
        color=VERDICT_COLORS[verdict],
        bg_color=VERDICT_BG[verdict],
        explanation=explanation
    )

# -----------------------------
# Fusion logic
# -----------------------------
def _combine(ml_pred, ml_conf, ev_signal, evidence):
    no_evidence = not evidence.found or not evidence.summary

    summary = (evidence.summary or "").lower()

    # -----------------------------
    # Strong contradiction
    # -----------------------------
    if ev_signal == 'contradicts':
        return 'FALSE', 0.8

    # -----------------------------
    # Strong support
    # -----------------------------
    if ev_signal == 'supports':
        return 'TRUE', 0.8

    # -----------------------------
    # 🔥 NEW: keyword overlap fallback
    # -----------------------------
    if not no_evidence:
        claim_words = set(evidence.query.lower().split())
        summary_words = set(summary.split())

        overlap = len(claim_words & summary_words)

        # If enough overlap → assume support
        if overlap >= 3:
            return ('TRUE' if ml_pred else 'FALSE'), 0.65

    # -----------------------------
    # ML fallback
    # -----------------------------
    if ml_conf >= 0.75:
        return ('TRUE' if ml_pred else 'FALSE'), 0.5

    return 'UNVERIFIABLE', 0.4