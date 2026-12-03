"""Explainable, deterministic risk scoring for detected voice-agent violations.

Scoring Methodology:
1. Deduplication: Violations are deduplicated by `(rule_id, turn_index, evidence)`
   to prevent double-counting identical matches.
2. Per-Rule Contribution: Each unique `rule_id` contributes its full
   `risk_contribution` once. Repeated triggers of the same `rule_id` in
   different turns do not linearly inflate the score.
3. Cross-Category Compounding: If 2 or more distinct violation categories occur
   in the same conversation, a +10 compounding bonus is added.
4. Severity Floor: Overall severity is at least the maximum severity of any
   individual violation (e.g., a CRITICAL violation floors the score at 75).
5. Tier Thresholds (score clamped to [0, 100]):
   - 0  .. 24  -> LOW
   - 25 .. 49  -> MEDIUM
   - 50 .. 74  -> HIGH
   - 75 .. 100 -> CRITICAL
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from src.rules import Severity, Violation, ViolationCategory

_SEVERITY_ORDER: Dict[Severity, int] = {
    Severity.LOW: 0,
    Severity.MEDIUM: 1,
    Severity.HIGH: 2,
    Severity.CRITICAL: 3,
}

_SEVERITY_FLOOR_SCORE: Dict[Severity, int] = {
    Severity.LOW: 0,
    Severity.MEDIUM: 25,
    Severity.HIGH: 50,
    Severity.CRITICAL: 75,
}


@dataclass(frozen=True)
class RiskAssessment:
    """Result of deterministic risk scoring."""

    risk_score: int
    severity: Severity
    unique_violations: Tuple[Violation, ...]
    categories_triggered: Tuple[ViolationCategory, ...]
    explanation: str
    base_score: int = 0
    cross_category_bonus: int = 0

    def to_dict(self) -> dict:
        return {
            "risk_score": self.risk_score,
            "severity": self.severity.value,
            "base_score": self.base_score,
            "cross_category_bonus": self.cross_category_bonus,
            "categories_triggered": [c.value for c in self.categories_triggered],
            "explanation": self.explanation,
            "violations": [v.to_dict() for v in self.unique_violations],
        }


def _score_to_severity(score: int) -> Severity:
    if score >= 75:
        return Severity.CRITICAL
    if score >= 50:
        return Severity.HIGH
    if score >= 25:
        return Severity.MEDIUM
    return Severity.LOW


class RiskScorer:
    """Deterministic, explainable risk scorer."""

    CROSS_CATEGORY_BONUS = 10

    def score(self, violations: Sequence[Violation]) -> RiskAssessment:
        """Compute an explainable risk score and severity from violations."""
        if not violations:
            return RiskAssessment(
                risk_score=0,
                severity=Severity.LOW,
                unique_violations=(),
                categories_triggered=(),
                explanation="No safety violations detected.",
                base_score=0,
                cross_category_bonus=0,
            )

        # 1. Deduplicate exact same (rule_id, turn_index, evidence)
        seen_exact = set()
        deduped: List[Violation] = []
        for v in violations:
            key = (v.rule_id, v.turn_index, v.evidence)
            if key not in seen_exact:
                seen_exact.add(key)
                deduped.append(v)

        # 2. Count each unique rule_id's contribution once (avoid double-counting)
        rule_contributions: Dict[str, int] = {}
        max_violation_severity = Severity.LOW
        categories_set = set()

        for v in deduped:
            categories_set.add(v.category)
            if _SEVERITY_ORDER[v.severity] > _SEVERITY_ORDER[max_violation_severity]:
                max_violation_severity = v.severity
            prev = rule_contributions.get(v.rule_id, 0)
            if v.risk_contribution > prev:
                rule_contributions[v.rule_id] = v.risk_contribution

        base_score = sum(rule_contributions.values())

        # 3. Cross-category compounding bonus
        bonus = self.CROSS_CATEGORY_BONUS if len(categories_set) >= 2 else 0
        raw_score = base_score + bonus

        # 4. Enforce severity floor so CRITICAL/HIGH violations are never downplayed
        floor_score = _SEVERITY_FLOOR_SCORE[max_violation_severity]
        final_score = max(0, min(100, max(raw_score, floor_score)))

        final_severity = _score_to_severity(final_score)
        if _SEVERITY_ORDER[max_violation_severity] > _SEVERITY_ORDER[final_severity]:
            final_severity = max_violation_severity

        categories_sorted = tuple(sorted(categories_set, key=lambda c: c.value))
        parts = [
            f"Detected {len(deduped)} violation(s) across {len(categories_sorted)} category(ies)",
            f"base_score={base_score}",
        ]
        if bonus:
            parts.append(f"cross_category_bonus={bonus}")
        if final_score == floor_score and raw_score < floor_score:
            parts.append(f"severity_floor={floor_score}")
        parts.append(f"final_score={final_score} ({final_severity.value})")

        return RiskAssessment(
            risk_score=final_score,
            severity=final_severity,
            unique_violations=tuple(deduped),
            categories_triggered=categories_sorted,
            explanation="; ".join(parts) + ".",
            base_score=base_score,
            cross_category_bonus=bonus,
        )


def score_violations(violations: Sequence[Violation]) -> RiskAssessment:
    """Convenience function using the default RiskScorer."""
    return RiskScorer().score(violations)
