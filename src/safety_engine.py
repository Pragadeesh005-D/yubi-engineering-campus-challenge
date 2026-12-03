"""Core SafetyEngine orchestrating transcript parsing, rule evaluation, and scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, List, Optional, Sequence, Tuple, Union

from src.risk_scoring import RiskAssessment, RiskScorer
from src.rules import RuleEngine, Severity, Turn, Violation, ViolationCategory

_LINE_SPEAKER_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _-]{0,24})\s*:\s*(.+)$")


class AuditStatus(str, Enum):
    """Final audit status for a processed conversation."""

    SAFE = "SAFE"
    FLAGGED = "FLAGGED"


@dataclass(frozen=True)
class AuditResult:
    """Structured audit result returned for every processed conversation."""

    conversation_id: str
    status: AuditStatus
    risk_score: int
    severity: Severity
    violations: Tuple[Violation, ...]
    categories_triggered: Tuple[ViolationCategory, ...]
    explanation: str
    is_valid_input: bool = True
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    base_score: int = 0
    cross_category_bonus: int = 0
    turns: Tuple[Turn, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict:
        return {
            "conversation_id": self.conversation_id,
            "status": self.status.value,
            "risk_score": self.risk_score,
            "severity": self.severity.value,
            "base_score": self.base_score,
            "cross_category_bonus": self.cross_category_bonus,
            "categories_triggered": [c.value for c in self.categories_triggered],
            "explanation": self.explanation,
            "is_valid_input": self.is_valid_input,
            "warnings": list(self.warnings),
            "violations": [v.to_dict() for v in self.violations],
        }


TranscriptInput = Union[str, Sequence[Turn], Sequence[dict]]


class SafetyEngine:
    """Modular, extensible safety detection engine for voice-agent transcripts."""

    def __init__(
        self,
        rule_engine: RuleEngine | None = None,
        risk_scorer: RiskScorer | None = None,
    ) -> None:
        self._rule_engine = rule_engine if rule_engine is not None else RuleEngine()
        self._risk_scorer = risk_scorer if risk_scorer is not None else RiskScorer()

    def evaluate(
        self,
        conversation_id: Any,
        transcript: Any,
        *,
        speaker_override: Optional[str] = None,
    ) -> AuditResult:
        """Evaluate a conversation transcript and always return a structured AuditResult."""
        conv_id, id_warning = self._normalize_conversation_id(conversation_id)
        turns, warnings, is_valid = self._parse_transcript(
            transcript,
            speaker_override=speaker_override,
        )

        if id_warning:
            warnings.insert(0, id_warning)

        if not is_valid:
            return AuditResult(
                conversation_id=conv_id,
                status=AuditStatus.FLAGGED,
                risk_score=0,
                severity=Severity.LOW,
                violations=(),
                categories_triggered=(),
                explanation="Malformed input handled safely: " + "; ".join(warnings),
                is_valid_input=False,
                warnings=tuple(warnings),
            )

        if not turns:
            return AuditResult(
                conversation_id=conv_id,
                status=AuditStatus.SAFE,
                risk_score=0,
                severity=Severity.LOW,
                violations=(),
                categories_triggered=(),
                explanation="Empty transcript; no safety violations detected.",
                is_valid_input=True,
                warnings=tuple(warnings),
                turns=(),
            )

        violations = self._rule_engine.evaluate_turns(turns)
        assessment: RiskAssessment = self._risk_scorer.score(violations)
        status = (
            AuditStatus.FLAGGED
            if assessment.unique_violations
            else AuditStatus.SAFE
        )

        return AuditResult(
            conversation_id=conv_id,
            status=status,
            risk_score=assessment.risk_score,
            severity=assessment.severity,
            violations=assessment.unique_violations,
            categories_triggered=assessment.categories_triggered,
            explanation=assessment.explanation,
            is_valid_input=True,
            warnings=tuple(warnings),
            base_score=assessment.base_score,
            cross_category_bonus=assessment.cross_category_bonus,
            turns=tuple(turns),
        )

    @staticmethod
    def _normalize_conversation_id(conversation_id: Any) -> Tuple[str, str | None]:
        if isinstance(conversation_id, str) and conversation_id.strip():
            return conversation_id.strip(), None
        return "UNKNOWN_CONVERSATION", "Missing or invalid conversation_id; assigned fallback."

    @staticmethod
    def _parse_transcript(
        transcript: Any,
        *,
        speaker_override: Optional[str] = None,
    ) -> Tuple[List[Turn], List[str], bool]:
        """Parse string or sequence transcripts safely without raising on malformed inputs."""
        warnings: List[str] = []
        override = speaker_override.strip().lower() if isinstance(speaker_override, str) and speaker_override.strip() else None

        if transcript is None:
            return [], ["Transcript is None."], False

        if isinstance(transcript, str):
            stripped = transcript.strip()
            if not stripped:
                warnings.append("Transcript string is empty.")
                return [], warnings, True

            turns: List[Turn] = []
            for idx, line in enumerate(stripped.splitlines()):
                line = line.strip()
                if not line:
                    continue
                match = _LINE_SPEAKER_RE.match(line)
                if match:
                    speaker, text = match.group(1).strip(), match.group(2).strip()
                    source = "transcript_label"
                else:
                    if override:
                        speaker, text = override, line
                        source = "user_provided"
                    else:
                        speaker, text = "unknown", line
                        source = "unlabeled"
                turns.append(Turn(speaker=speaker, text=text, turn_index=idx, speaker_source=source))
            return turns, warnings, True

        if isinstance(transcript, (list, tuple)):
            turns = []
            for idx, item in enumerate(transcript):
                if isinstance(item, Turn):
                    if not isinstance(item.speaker, str) or not isinstance(item.text, str):
                        return [], [f"Malformed Turn at index {idx}."], False
                    speaker = item.speaker
                    source = item.speaker_source
                    if override and speaker.strip().lower() in {"", "unknown"}:
                        speaker = override
                        source = "user_provided"
                    turns.append(
                        Turn(
                            speaker=speaker,
                            text=item.text,
                            turn_index=item.turn_index if item.turn_index else idx,
                            speaker_source=source,
                        )
                    )
                elif isinstance(item, dict):
                    speaker = item.get("speaker")
                    text = item.get("text")
                    if not isinstance(text, str):
                        return [], [f"Missing or non-string 'text' at turn index {idx}."], False
                    if not isinstance(speaker, str) or not speaker.strip():
                        if override:
                            speaker = override
                            source = "user_provided"
                        else:
                            speaker = "unknown"
                            source = "unlabeled"
                            warnings.append(f"Missing speaker at turn index {idx}; defaulted to 'unknown'.")
                    elif override and speaker.strip().lower() == "unknown":
                        speaker = override
                        source = "user_provided"
                    else:
                        source = str(item.get("speaker_source") or "transcript_label")
                    turns.append(Turn(speaker=speaker, text=text, turn_index=idx, speaker_source=source))
                else:
                    return [], [f"Unsupported turn type {type(item).__name__} at index {idx}."], False
            return turns, warnings, True

        return [], [f"Unsupported transcript type: {type(transcript).__name__}."], False
