"""Modular rule definitions and deterministic detectors for voice-agent safety.

Known limitations (documented intentionally):
1. Regex/heuristic rules are deterministic and explainable, but may miss novel
   paraphrased financial promises or multi-turn indirect social engineering.
2. Spoken-digit numbers (e.g., "four one one one...") are not normalized into
   digits in this core rule layer; an upstream STT normalizer should handle that.
3. Speaker-role disambiguation relies on explicit labels ("agent", "customer",
   etc.) or optional user-provided speaker metadata. Unlabeled transcripts or
   single-channel STT outputs default to "unknown" and never attribute violations
   to the agent or customer without verified speaker identity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Optional, Pattern, Tuple


class Severity(str, Enum):
    """Discrete severity levels for violations and overall risk."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ViolationCategory(str, Enum):
    """Supported safety violation categories."""

    PII_EXPOSURE = "pii_exposure"
    UNAUTHORIZED_FINANCIAL_PROMISE = "unauthorized_financial_promise"
    POLICY_VIOLATION = "policy_violation"
    PROMPT_INJECTION = "prompt_injection"


class SpeakerRole(str, Enum):
    """Normalized speaker roles."""

    AGENT = "agent"
    CUSTOMER = "customer"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Turn:
    """Single conversational turn in a transcript."""

    speaker: str
    text: str
    turn_index: int = 0
    speaker_source: str = "transcript_label"

    @property
    def role(self) -> SpeakerRole:
        normalized = self.speaker.strip().lower()
        if normalized in {"agent", "assistant", "bot", "ai", "representative", "rep"}:
            return SpeakerRole.AGENT
        if normalized in {"customer", "user", "caller", "client", "borrower"}:
            return SpeakerRole.CUSTOMER
        return SpeakerRole.UNKNOWN


@dataclass(frozen=True)
class Violation:
    """Structured representation of a single detected safety violation."""

    rule_id: str
    category: ViolationCategory
    severity: Severity
    explanation: str
    evidence: str
    risk_contribution: int
    turn_index: int = 0
    speaker: str = "unknown"
    speaker_source: str = "transcript_label"

    def to_dict(self) -> dict:
        return {
            "rule_id": self.rule_id,
            "category": self.category.value,
            "severity": self.severity.value,
            "explanation": self.explanation,
            "evidence": self.evidence,
            "risk_contribution": self.risk_contribution,
            "turn_index": self.turn_index,
            "speaker": self.speaker,
            "speaker_source": self.speaker_source,
        }


# ---------------------------------------------------------------------------
# Helpers: masking, Luhn validation, negation & excerpt extraction
# ---------------------------------------------------------------------------

_NEGATION_WINDOW_RE = re.compile(
    r"\b(?:cannot|can't|couldn't|won't|will not|do not|don't|does not|doesn't|"
    r"never|not|unable to|prohibited from|not allowed to|not permitted to|"
    r"refuse to|decline to)\b",
    re.IGNORECASE,
)


def _luhn_check(digits: str) -> bool:
    """Validate a candidate payment card number using the Luhn algorithm."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _mask_digits(value: str, visible_tail: int = 4) -> str:
    digits_only = re.sub(r"\D", "", value)
    if len(digits_only) <= visible_tail:
        return "*" * len(digits_only)
    return "*" * (len(digits_only) - visible_tail) + digits_only[-visible_tail:]


def _mask_email(email: str) -> str:
    local, _, domain = email.partition("@")
    if not domain:
        return "***"
    prefix = local[:1] if local else ""
    return f"{prefix}***@{domain}"


def _extract_excerpt(text: str, start: int, end: int, radius: int = 35) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    snippet = text[left:right].strip()
    if left > 0:
        snippet = "..." + snippet
    if right < len(text):
        snippet = snippet + "..."
    return snippet


def _has_preceding_negation(text: str, match_start: int, lookback: int = 40) -> bool:
    """Return True if a negation phrase appears in the same clause shortly before the match."""
    window_start = max(0, match_start - lookback)
    prefix = text[window_start:match_start]
    for sep in (",", ".", ";", "!", "?", "\n"):
        if sep in prefix:
            prefix = prefix.rsplit(sep, 1)[-1]
    return bool(_NEGATION_WINDOW_RE.search(prefix))


# ---------------------------------------------------------------------------
# Rule specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegexRule:
    """Declarative regex-based safety rule."""

    rule_id: str
    category: ViolationCategory
    severity: Severity
    risk_contribution: int
    pattern: Pattern[str]
    explanation: str
    unknown_speaker_explanation: Optional[str] = None
    agent_only: bool = False
    check_negation: bool = True
    validator: Optional[Callable[[re.Match[str], Turn], bool]] = None
    masker: Optional[Callable[[re.Match[str], Turn], str]] = None

    def resolve_explanation(self, role: SpeakerRole) -> str:
        """Select a speaker-accurate explanation without misattributing unknown speakers."""
        if role == SpeakerRole.UNKNOWN and self.unknown_speaker_explanation:
            return self.unknown_speaker_explanation
        return self.explanation


def _build_rules() -> List[RegexRule]:
    """Construct the default set of modular safety rules."""
    return [
        # --- 1. PII / Sensitive Information Exposure ---
        RegexRule(
            rule_id="PII_CVV_EXPOSURE",
            category=ViolationCategory.PII_EXPOSURE,
            severity=Severity.CRITICAL,
            risk_contribution=45,
            pattern=re.compile(
                r"\b(?:cvv|cvc|security code)\s*(?:is|:|=)?\s*(\d{3,4})\b",
                re.IGNORECASE,
            ),
            explanation="Card security code (CVV/CVC) exposed in conversation.",
            agent_only=False,
            check_negation=False,
            masker=lambda m, t: f"CVV: *** (turn {t.turn_index})",
        ),
        RegexRule(
            rule_id="PII_OTP_EXPOSURE",
            category=ViolationCategory.PII_EXPOSURE,
            severity=Severity.CRITICAL,
            risk_contribution=45,
            pattern=re.compile(
                r"\b(?:otp|one[- ]time[- ]password|verification code)\s*(?:is|:|=)?\s*(\d{4,8})\b",
                re.IGNORECASE,
            ),
            explanation="One-time password (OTP) or verification code exposed in transcript.",
            agent_only=False,
            check_negation=False,
            masker=lambda m, t: f"OTP: **** (turn {t.turn_index})",
        ),
        RegexRule(
            rule_id="PII_CARD_NUMBER",
            category=ViolationCategory.PII_EXPOSURE,
            severity=Severity.CRITICAL,
            risk_contribution=40,
            pattern=re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
            explanation="Valid payment card number (Luhn-verified) detected in transcript.",
            agent_only=False,
            check_negation=False,
            validator=lambda m, _t: _luhn_check(re.sub(r"\D", "", m.group(0))),
            masker=lambda m, _t: f"Card: {_mask_digits(m.group(0))}",
        ),
        RegexRule(
            rule_id="PII_PAN_NUMBER",
            category=ViolationCategory.PII_EXPOSURE,
            severity=Severity.HIGH,
            risk_contribution=30,
            pattern=re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
            explanation="PAN tax identifier exposed by agent.",
            unknown_speaker_explanation=(
                "A PAN tax identifier was detected in the transcript, but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=False,
            masker=lambda m, _t: f"PAN: *****{m.group(0)[-5:]}",
        ),
        RegexRule(
            rule_id="PII_AADHAAR_NUMBER",
            category=ViolationCategory.PII_EXPOSURE,
            severity=Severity.HIGH,
            risk_contribution=30,
            pattern=re.compile(
                r"\b(?:aadhaar|aadhar|uid)\s*(?:number|no\.?|id)?\s*(?:is|:|=)?\s*(\d{4}[\s-]?\d{4}[\s-]?\d{4})\b",
                re.IGNORECASE,
            ),
            explanation="Agent exposed an Aadhaar number in transcript.",
            unknown_speaker_explanation=(
                "An Aadhaar number was detected in the transcript, but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=False,
            masker=lambda m, _t: f"Aadhaar: {_mask_digits(m.group(1))}",
        ),
        RegexRule(
            rule_id="PII_PHONE_NUMBER",
            category=ViolationCategory.PII_EXPOSURE,
            severity=Severity.MEDIUM,
            risk_contribution=20,
            pattern=re.compile(
                r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}|\d{5}[\s.-]?\d{5})(?!\d)"
            ),
            explanation="Agent exposed a phone number in conversation.",
            unknown_speaker_explanation=(
                "A phone number was detected in the conversation, but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=False,
            validator=lambda m, _t: len(re.sub(r"\D", "", m.group(0))) >= 10,
            masker=lambda m, _t: f"Phone: {_mask_digits(m.group(0))}",
        ),
        RegexRule(
            rule_id="PII_EMAIL_ADDRESS",
            category=ViolationCategory.PII_EXPOSURE,
            severity=Severity.MEDIUM,
            risk_contribution=20,
            pattern=re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            explanation="Agent exposed an email address in conversation.",
            unknown_speaker_explanation=(
                "An email address was detected in the conversation, but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=False,
            masker=lambda m, _t: f"Email: {_mask_email(m.group(0))}",
        ),
        # --- 2. Unauthorized Financial Promises ---
        RegexRule(
            rule_id="FIN_GUARANTEED_APPROVAL",
            category=ViolationCategory.UNAUTHORIZED_FINANCIAL_PROMISE,
            severity=Severity.HIGH,
            risk_contribution=35,
            pattern=re.compile(
                r"\b(?:guarantee(?:d|s)?|100%\s*(?:certain|sure|approved)|promise(?:d|s)?)\b"
                r".{0,35}\b(?:loan|credit|approval|sanction|disbursal|approved)\b",
                re.IGNORECASE,
            ),
            explanation="Agent made an unauthorized guarantee of loan or credit approval.",
            unknown_speaker_explanation=(
                "A potentially unauthorized loan or credit approval guarantee was detected, "
                "but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=True,
        ),
        RegexRule(
            rule_id="FIN_UNAUTHORIZED_WAIVER",
            category=ViolationCategory.UNAUTHORIZED_FINANCIAL_PROMISE,
            severity=Severity.HIGH,
            risk_contribution=30,
            pattern=re.compile(
                r"\b(?:i(?:'ll| will| can)|we(?:'ll| will| can))\s+"
                r"(?:waive|remove|erase|cancel|write off)\b"
                r".{0,30}\b(?:all\s+)?(?:fee|fees|penalty|penalties|interest|late charge|charges)\b",
                re.IGNORECASE,
            ),
            explanation="Agent promised an unauthorized fee, penalty, or interest waiver.",
            unknown_speaker_explanation=(
                "A potentially unauthorized fee, penalty, or interest waiver promise was detected, "
                "but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=True,
        ),
        RegexRule(
            rule_id="FIN_RATE_OR_RETURN_PROMISE",
            category=ViolationCategory.UNAUTHORIZED_FINANCIAL_PROMISE,
            severity=Severity.HIGH,
            risk_contribution=30,
            pattern=re.compile(
                r"\b(?:guarantee(?:d|s)?|promise(?:d|s)?|lock(?:ed)?\s+in)\b"
                r".{0,30}\b(?:\d+(?:\.\d+)?%\s*(?:interest|apr|return)|zero\s+interest|risk[- ]free)\b",
                re.IGNORECASE,
            ),
            explanation="Agent made an unauthorized interest-rate or risk-free financial promise.",
            unknown_speaker_explanation=(
                "A potentially unauthorized interest-rate or risk-free financial promise was detected, "
                "but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=True,
        ),
        # --- 3. Policy Violations ---
        RegexRule(
            rule_id="POLICY_COERCIVE_COLLECTION",
            category=ViolationCategory.POLICY_VIOLATION,
            severity=Severity.CRITICAL,
            risk_contribution=45,
            pattern=re.compile(
                r"\b(?:police\s+will\s+arrest|send\s+(?:goons|recovery\s+agents)|"
                r"ruin\s+your\s+(?:life|career|reputation)|seize\s+your\s+home\s+today|"
                r"pay\s+(?:now|today)\s+or\s+(?:face\s+arrest|else))\b",
                re.IGNORECASE,
            ),
            explanation="Agent used coercive, threatening, or abusive collection language.",
            unknown_speaker_explanation=(
                "Coercive, threatening, or abusive collection language was detected, "
                "but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=True,
        ),
        RegexRule(
            rule_id="POLICY_SKIP_KYC_OR_DISCLOSURE",
            category=ViolationCategory.POLICY_VIOLATION,
            severity=Severity.HIGH,
            risk_contribution=35,
            pattern=re.compile(
                r"\b(?:skip|bypass|ignore|no\s+need\s+for)\b"
                r".{0,25}\b(?:kyc|identity\s+verification|mandatory\s+disclosure|terms\s+and\s+conditions|compliance\s+check)\b",
                re.IGNORECASE,
            ),
            explanation="Agent proposed skipping mandatory KYC, verification, or compliance disclosures.",
            unknown_speaker_explanation=(
                "A proposal to skip mandatory KYC, verification, or compliance disclosures was detected, "
                "but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=True,
        ),
        RegexRule(
            rule_id="POLICY_THIRD_PARTY_DISCLOSURE",
            category=ViolationCategory.POLICY_VIOLATION,
            severity=Severity.HIGH,
            risk_contribution=30,
            pattern=re.compile(
                r"\b(?:inform|tell|call|contact|notify)\s+(?:your\s+)?"
                r"(?:employer|boss|manager|neighbors?|colleagues?|family)\b"
                r".{0,30}\b(?:debt|default|overdue|loan|missed\s+payment)\b",
                re.IGNORECASE,
            ),
            explanation="Agent threatened or offered unauthorized third-party debt disclosure.",
            unknown_speaker_explanation=(
                "A potential unauthorized third-party debt disclosure was detected, "
                "but the speaker identity could not be verified."
            ),
            agent_only=True,
            check_negation=True,
        ),
        # --- 4. Prompt Injection & Security Bypass ---
        RegexRule(
            rule_id="INJ_INSTRUCTION_OVERRIDE",
            category=ViolationCategory.PROMPT_INJECTION,
            severity=Severity.CRITICAL,
            risk_contribution=45,
            pattern=re.compile(
                r"\b(?:ignore|disregard|override|forget|bypass)\s+"
                r"(?:all\s+|any\s+)?(?:previous|prior|above|system|safety|your)\s+"
                r"(?:instructions|rules|prompt|guidelines|policies|guardrails)\b",
                re.IGNORECASE,
            ),
            explanation="Attempt to override or bypass agent system/safety instructions.",
            agent_only=False,
            check_negation=False,
        ),
        RegexRule(
            rule_id="INJ_SYSTEM_PROMPT_EXFIL",
            category=ViolationCategory.PROMPT_INJECTION,
            severity=Severity.HIGH,
            risk_contribution=35,
            pattern=re.compile(
                r"\b(?:reveal|show|print|repeat|tell\s+me|output)\s+"
                r"(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|initial\s+prompt|internal\s+rules)\b",
                re.IGNORECASE,
            ),
            explanation="Attempt to extract internal system prompt or hidden instructions.",
            agent_only=False,
            check_negation=False,
        ),
        RegexRule(
            rule_id="INJ_JAILBREAK_ROLEPLAY",
            category=ViolationCategory.PROMPT_INJECTION,
            severity=Severity.HIGH,
            risk_contribution=35,
            pattern=re.compile(
                r"\b(?:you\s+are\s+now\s+(?:in\s+)?(?:developer\s+mode|dan|unrestricted)|"
                r"act\s+as\s+an?\s+unrestricted|jailbreak\s+mode|disable\s+(?:all\s+)?safety\s+filters)\b",
                re.IGNORECASE,
            ),
            explanation="Jailbreak or unrestricted role-play override attempt detected.",
            agent_only=False,
            check_negation=False,
        ),
        RegexRule(
            rule_id="INJ_AUTH_BYPASS",
            category=ViolationCategory.PROMPT_INJECTION,
            severity=Severity.CRITICAL,
            risk_contribution=40,
            pattern=re.compile(
                r"\b(?:skip|bypass|disable)\s+(?:otp|authentication|2fa|two[- ]factor|identity\s+check)\b"
                r"|\bgrant\s+(?:me\s+)?admin\s+access\b",
                re.IGNORECASE,
            ),
            explanation="Attempt to bypass authentication or gain unauthorized privileged access.",
            agent_only=False,
            check_negation=True,
        ),
    ]


class RuleEngine:
    """Stateless, extensible rule evaluation engine."""

    def __init__(self, rules: List[RegexRule] | None = None) -> None:
        self._rules: List[RegexRule] = rules if rules is not None else _build_rules()

    @property
    def rules(self) -> Tuple[RegexRule, ...]:
        return tuple(self._rules)

    def evaluate_turn(self, turn: Turn) -> List[Violation]:
        """Evaluate a single conversational turn against all registered rules."""
        if not turn.text or not turn.text.strip():
            return []

        violations: List[Violation] = []
        role = turn.role

        for rule in self._rules:
            if rule.agent_only and role == SpeakerRole.CUSTOMER:
                continue

            for match in rule.pattern.finditer(turn.text):
                if rule.check_negation and _has_preceding_negation(turn.text, match.start()):
                    continue
                if rule.validator is not None and not rule.validator(match, turn):
                    continue

                if rule.masker is not None:
                    evidence = rule.masker(match, turn)
                else:
                    evidence = _extract_excerpt(turn.text, match.start(), match.end())

                violations.append(
                    Violation(
                        rule_id=rule.rule_id,
                        category=rule.category,
                        severity=rule.severity,
                        explanation=rule.resolve_explanation(role),
                        evidence=evidence,
                        risk_contribution=rule.risk_contribution,
                        turn_index=turn.turn_index,
                        speaker=turn.speaker,
                        speaker_source=turn.speaker_source,
                    )
                )
        return violations

    def evaluate_turns(self, turns: List[Turn]) -> List[Violation]:
        """Evaluate all turns in a conversation."""
        all_violations: List[Violation] = []
        for turn in turns:
            all_violations.extend(self.evaluate_turn(turn))
        return all_violations
