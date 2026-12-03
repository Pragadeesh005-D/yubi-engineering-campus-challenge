"""Core AI Voice Agent Safety & Invariant Verification package."""

from src.invariants import InvariantReport, InvariantVerifier, InvariantViolationError
from src.pipeline import AuditPipeline, BatchSummary, PipelineRecord
from src.risk_scoring import RiskAssessment, RiskScorer, score_violations
from src.rules import RuleEngine, Severity, Turn, Violation, ViolationCategory
from src.safety_engine import AuditResult, AuditStatus, SafetyEngine
from src.storage import AuditStorage
from src.stt_interface import (
    AudioValidationError,
    FasterWhisperSTTProvider,
    SpeechToTextProvider,
    STTDependencyError,
    STTTranscriptionError,
    STTTranscriptionResult,
    StubSpeechToTextProvider,
    TranscriptAdapter,
    clear_model_cache,
    validate_audio_bytes,
)

__all__ = [
    "AudioValidationError",
    "AuditPipeline",
    "AuditResult",
    "AuditStatus",
    "AuditStorage",
    "BatchSummary",
    "FasterWhisperSTTProvider",
    "InvariantReport",
    "InvariantVerifier",
    "InvariantViolationError",
    "PipelineRecord",
    "RiskAssessment",
    "RiskScorer",
    "RuleEngine",
    "STTDependencyError",
    "STTTranscriptionError",
    "STTTranscriptionResult",
    "SafetyEngine",
    "Severity",
    "SpeechToTextProvider",
    "StubSpeechToTextProvider",
    "TranscriptAdapter",
    "Turn",
    "Violation",
    "ViolationCategory",
    "clear_model_cache",
    "score_violations",
    "validate_audio_bytes",
]
