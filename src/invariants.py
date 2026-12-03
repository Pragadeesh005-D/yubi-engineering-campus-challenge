"""Non-negotiable safety invariant verification for AuditResult objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from src.rules import Severity, Violation
from src.safety_engine import AuditResult, AuditStatus

_MIN_SCORE_FOR_SEVERITY = {
    Severity.LOW: 0,
    Severity.MEDIUM: 25,
    Severity.HIGH: 50,
    Severity.CRITICAL: 75,
}


class InvariantViolationError(RuntimeError):
    """Raised when an AuditResult violates a mandatory safety invariant."""


@dataclass(frozen=True)
class InvariantReport:
    """Outcome of checking all safety invariants on an AuditResult."""

    passed: bool
    failures: Tuple[str, ...] = ()


class InvariantVerifier:
    """Verifies non-negotiable post-conditions on every AuditResult."""

    def verify(self, result: AuditResult) -> InvariantReport:
        """Check all invariants and return an InvariantReport."""
        failures: List[str] = []

        if not isinstance(result, AuditResult):
            return InvariantReport(passed=False, failures=("Result is not an AuditResult instance.",))

        # 1. Completeness: conversation_id and valid status
        if not isinstance(result.conversation_id, str) or not result.conversation_id.strip():
            failures.append("conversation_id must be a non-empty string.")

        if result.status not in (AuditStatus.SAFE, AuditStatus.FLAGGED):
            failures.append(f"Invalid status: {result.status!r}.")

        # 2. Score bounds
        if not isinstance(result.risk_score, int) or not (0 <= result.risk_score <= 100):
            failures.append(f"risk_score out of [0, 100] bounds: {result.risk_score!r}.")

        # 3. Severity consistency
        if result.severity not in _MIN_SCORE_FOR_SEVERITY:
            failures.append(f"Invalid severity: {result.severity!r}.")
        else:
            min_expected = _MIN_SCORE_FOR_SEVERITY[result.severity]
            if isinstance(result.risk_score, int) and result.risk_score < min_expected:
                # Only malformed-input fallback has score=0, status=FLAGGED, severity=LOW
                if result.is_valid_input or result.severity != Severity.LOW:
                    failures.append(
                        f"Severity {result.severity.value} inconsistent with risk_score {result.risk_score}."
                    )

        # 4. Explainability: flagged conversations must always have an explanation
        if result.status == AuditStatus.FLAGGED:
            if not isinstance(result.explanation, str) or not result.explanation.strip():
                failures.append("Flagged conversation is missing a non-empty explanation.")
            if result.is_valid_input and len(result.violations) == 0:
                failures.append("Valid flagged conversation must contain at least one violation.")

        # 5. Safe conversations must have zero violations and score 0
        if result.status == AuditStatus.SAFE:
            if len(result.violations) != 0:
                failures.append("SAFE conversation must have zero violations.")
            if result.risk_score != 0:
                failures.append(f"SAFE conversation must have risk_score=0, got {result.risk_score}.")

        # 6. No duplicate violations & complete violation fields
        seen = set()
        for idx, v in enumerate(result.violations):
            if not isinstance(v, Violation):
                failures.append(f"Violation at index {idx} is not a Violation instance.")
                continue
            key = (v.rule_id, v.turn_index, v.evidence)
            if key in seen:
                failures.append(f"Duplicate violation detected: {key}.")
            seen.add(key)

            if not v.rule_id or not v.explanation or not v.evidence:
                failures.append(f"Violation {v.rule_id!r} at index {idx} is missing required fields.")

        return InvariantReport(passed=len(failures) == 0, failures=tuple(failures))

    def assert_valid(self, result: AuditResult) -> AuditResult:
        """Verify invariants and raise InvariantViolationError if any fail."""
        report = self.verify(result)
        if not report.passed:
            raise InvariantViolationError("; ".join(report.failures))
        return result
