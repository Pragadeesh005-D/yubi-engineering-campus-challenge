"""Modular Speech-to-Text (STT) interface and local faster-whisper provider.

Supports:
1. Audio validation for WAV and MP3 uploads (extension, size, non-empty, header/stream integrity).
2. Local CPU-friendly transcription via `faster-whisper` (default: `base`, `cpu`, `int8`)
   with thread-safe model caching.
3. Extraction of real provider metadata (detected language, language probability,
   duration, and per-segment avg_logprob / no_speech_prob when available) without
   ever inventing confidence scores or altering recognized words.
4. Backwards-compatible `StubSpeechToTextProvider` and `TranscriptAdapter`.

Note: Single-channel STT does not perform speaker diarization; turns default to
`speaker="unknown"` with `speaker_source="stt_unidentified"` unless the evaluator
explicitly provides speaker metadata.
"""

from __future__ import annotations

import importlib.util
import io
import threading
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from src.rules import Turn

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3"}
DEFAULT_MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB

_MODEL_CACHE: Dict[Tuple[str, str, str], Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()


class AudioValidationError(ValueError):
    """Raised when an uploaded or supplied audio file fails validation."""


class STTDependencyError(RuntimeError):
    """Raised when required STT dependencies (e.g., faster-whisper) are missing."""


class STTTranscriptionError(RuntimeError):
    """Raised when model loading, audio decoding, or transcription fails."""


def clear_model_cache() -> None:
    """Clear the cached STT model instances (primarily for testing)."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


def get_stt_runtime_status() -> Dict[str, Any]:
    """Inspect actual availability of faster-whisper and cached models."""
    installed = importlib.util.find_spec("faster_whisper") is not None
    with _MODEL_CACHE_LOCK:
        cached_keys = [
            f"{m} ({d}/{c})" for (m, d, c) in sorted(_MODEL_CACHE.keys())
        ]
    return {
        "faster_whisper_installed": installed,
        "cached_models": cached_keys,
    }


def _has_mp3_header(data: bytes) -> bool:
    if len(data) < 4:
        return False
    if data[:3] == b"ID3":
        return True
    return data[0] == 0xFF and (data[1] & 0xE0) == 0xE0


def _optional_float(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def inspect_audio_metadata(data: bytes, filename: str) -> Dict[str, Any]:
    """Best-effort extraction of format, byte size, and duration without running STT."""
    ext = Path(filename).suffix.lower() if filename else ""
    duration_seconds: Optional[float] = None

    if data and ext == ".wav":
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                if rate > 0 and frames > 0:
                    duration_seconds = round(frames / float(rate), 2)
        except Exception:
            duration_seconds = None
    elif data and ext == ".mp3":
        try:
            import av  # type: ignore

            with av.open(io.BytesIO(data), format="mp3") as container:
                if container.duration is not None:
                    duration_seconds = round(float(container.duration) / 1_000_000.0, 2)
        except Exception:
            duration_seconds = None

    return {
        "filename": filename,
        "extension": ext,
        "size_bytes": len(data) if data else 0,
        "duration_seconds": duration_seconds,
    }


def validate_audio_bytes(
    data: bytes,
    filename: str,
    *,
    max_size_bytes: int = DEFAULT_MAX_AUDIO_BYTES,
) -> str:
    """Validate audio bytes and filename, returning normalized extension ('.wav' or '.mp3')."""
    if not filename or not isinstance(filename, str):
        raise AudioValidationError("Audio filename is required.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio format '{ext or 'none'}'. Supported formats: .wav, .mp3."
        )

    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise AudioValidationError("Audio file is empty (0 bytes).")

    if len(data) > max_size_bytes:
        max_mb = round(max_size_bytes / (1024 * 1024), 2)
        raise AudioValidationError(
            f"Audio file exceeds maximum allowed size of {max_mb} MB."
        )

    raw = bytes(data)
    if ext == ".wav":
        try:
            with wave.open(io.BytesIO(raw), "rb") as wf:
                if wf.getnchannels() <= 0 or wf.getframerate() <= 0 or wf.getnframes() <= 0:
                    raise AudioValidationError("WAV file contains no audio frames.")
        except AudioValidationError:
            raise
        except (wave.Error, EOFError, Exception) as exc:
            raise AudioValidationError(f"Corrupted or invalid WAV audio: {exc}") from exc
    elif ext == ".mp3":
        if not _has_mp3_header(raw):
            raise AudioValidationError(
                "Corrupted or invalid MP3 audio: missing ID3/MPEG frame header."
            )
        try:
            import av  # type: ignore

            with av.open(io.BytesIO(raw), format="mp3") as container:
                audio_streams = [s for s in container.streams if s.type == "audio"]
                if not audio_streams:
                    raise AudioValidationError("MP3 file contains no audio stream.")
                decoded_frames = 0
                for frame in container.decode(audio=0):
                    decoded_frames += frame.samples
                    if decoded_frames > 0:
                        break
                if decoded_frames <= 0:
                    raise AudioValidationError("MP3 file contains no decodable audio frames.")
        except ImportError:
            pass
        except AudioValidationError:
            raise
        except Exception as exc:
            raise AudioValidationError(f"Corrupted or invalid MP3 audio: {exc}") from exc

    return ext


@dataclass(frozen=True)
class STTTranscriptionResult:
    """Standardized output produced by any SpeechToTextProvider."""

    conversation_id: str
    turns: List[Turn]
    language: str = "en"
    duration_seconds: Optional[float] = None
    provider_name: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return " ".join(t.text for t in self.turns if t.text).strip()


class SpeechToTextProvider(ABC):
    """Abstract interface for speech-to-text / ASR adapters."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable identifier of the STT backend."""

    @abstractmethod
    def transcribe(
        self,
        audio_source: Union[str, Path, bytes],
        *,
        conversation_id: Optional[str] = None,
        language: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> STTTranscriptionResult:
        """Transcribe an audio file path or raw audio bytes into Turns."""


class StubSpeechToTextProvider(SpeechToTextProvider):
    """Placeholder STT provider documenting the abstract boundary (not a real ASR)."""

    @property
    def provider_name(self) -> str:
        return "stub-no-asr"

    def transcribe(
        self,
        audio_source: Union[str, Path, bytes],
        *,
        conversation_id: Optional[str] = None,
        language: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> STTTranscriptionResult:
        raise NotImplementedError(
            "StubSpeechToTextProvider is a placeholder and does not perform audio "
            "transcription. Use FasterWhisperSTTProvider for local STT."
        )


class FasterWhisperSTTProvider(SpeechToTextProvider):
    """Local CPU-friendly Speech-to-Text provider powered by faster-whisper."""

    def __init__(
        self,
        model_size: str = "base",
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        max_size_bytes: int = DEFAULT_MAX_AUDIO_BYTES,
        model_factory: Optional[Callable[[str, str, str], Any]] = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.max_size_bytes = max_size_bytes
        self._model_factory = model_factory

    @property
    def provider_name(self) -> str:
        return f"faster-whisper-{self.model_size}"

    def _get_model(self) -> Any:
        cache_key = (self.model_size, self.device, self.compute_type)
        with _MODEL_CACHE_LOCK:
            if cache_key in _MODEL_CACHE:
                return _MODEL_CACHE[cache_key]

            if self._model_factory is not None:
                try:
                    model = self._model_factory(self.model_size, self.device, self.compute_type)
                except Exception as exc:
                    raise STTTranscriptionError(
                        f"Failed to initialize STT model '{self.model_size}': {exc}"
                    ) from exc
                _MODEL_CACHE[cache_key] = model
                return model

            try:
                from faster_whisper import WhisperModel  # type: ignore
            except ImportError as exc:
                raise STTDependencyError(
                    "faster-whisper is not installed. Install it with: pip install faster-whisper"
                ) from exc

            try:
                model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except Exception as exc:
                raise STTTranscriptionError(
                    f"Failed to load or download faster-whisper model '{self.model_size}': {exc}"
                ) from exc

            _MODEL_CACHE[cache_key] = model
            return model

    def transcribe(
        self,
        audio_source: Union[str, Path, bytes],
        *,
        conversation_id: Optional[str] = None,
        language: Optional[str] = None,
        filename: Optional[str] = None,
    ) -> STTTranscriptionResult:
        conv_id = (conversation_id or "").strip() or "audio-conversation"

        if isinstance(audio_source, (str, Path)):
            path = Path(audio_source)
            if not path.exists() or not path.is_file():
                raise AudioValidationError(f"Audio file not found: {path}")
            data = path.read_bytes()
            inferred_name = filename or path.name
        elif isinstance(audio_source, (bytes, bytearray)):
            data = bytes(audio_source)
            inferred_name = filename or "upload.wav"
        else:
            raise AudioValidationError(
                f"Unsupported audio_source type: {type(audio_source).__name__}."
            )

        ext = validate_audio_bytes(
            data,
            inferred_name,
            max_size_bytes=self.max_size_bytes,
        )
        file_meta = inspect_audio_metadata(data, inferred_name)

        model = self._get_model()

        try:
            transcribe_kwargs: Dict[str, Any] = {"vad_filter": True}
            if language:
                transcribe_kwargs["language"] = language
            segments_iter, info = model.transcribe(io.BytesIO(data), **transcribe_kwargs)
            segments = list(segments_iter)
        except Exception as exc:
            raise STTTranscriptionError(
                f"Audio transcription failed for '{inferred_name}': {exc}"
            ) from exc

        turns: List[Turn] = []
        segment_metrics: List[Dict[str, Any]] = []
        for seg in segments:
            raw_text = getattr(seg, "text", "") or ""
            text = raw_text.strip()
            if text:
                turn_idx = len(turns)
                turns.append(
                    Turn(
                        speaker="unknown",
                        text=text,
                        turn_index=turn_idx,
                        speaker_source="stt_unidentified",
                    )
                )
                segment_metrics.append(
                    {
                        "turn_index": turn_idx,
                        "start": _optional_float(getattr(seg, "start", None)),
                        "end": _optional_float(getattr(seg, "end", None)),
                        "avg_logprob": _optional_float(getattr(seg, "avg_logprob", None)),
                        "no_speech_prob": _optional_float(getattr(seg, "no_speech_prob", None)),
                    }
                )

        if not turns:
            raise STTTranscriptionError(
                "Transcription completed but produced an empty transcript (no intelligible speech detected)."
            )

        detected_lang = getattr(info, "language", None) or language or "unknown"
        lang_prob = _optional_float(getattr(info, "language_probability", None))
        duration = _optional_float(getattr(info, "duration", None))
        if duration is None:
            duration = file_meta.get("duration_seconds")

        return STTTranscriptionResult(
            conversation_id=conv_id,
            turns=turns,
            language=str(detected_lang),
            duration_seconds=round(duration, 2) if duration is not None else None,
            provider_name=self.provider_name,
            metadata={
                "filename": inferred_name,
                "audio_format": ext,
                "size_bytes": len(data),
                "model_size": self.model_size,
                "device": self.device,
                "compute_type": self.compute_type,
                "language_probability": round(lang_prob, 4) if lang_prob is not None else None,
                "segment_metrics": segment_metrics,
                "speaker_diarization_available": False,
                "speaker_note": (
                    "Speaker identification/diarization is unavailable in single-channel STT; "
                    "all transcribed segments default to 'unknown' unless user-provided."
                ),
            },
        )


class TranscriptAdapter:
    """Adapter converting pre-transcribed or STT payloads into Turns/STTTranscriptionResult."""

    @staticmethod
    def from_turns(
        conversation_id: str,
        turns: List[Dict[str, Any]],
        *,
        language: str = "en",
        duration_seconds: Optional[float] = None,
    ) -> STTTranscriptionResult:
        parsed_turns = [
            Turn(
                speaker=str(item.get("speaker", "unknown")),
                text=str(item.get("text", "")),
                turn_index=idx,
                speaker_source=str(item.get("speaker_source", "transcript_label")),
            )
            for idx, item in enumerate(turns)
        ]
        return STTTranscriptionResult(
            conversation_id=conversation_id,
            turns=parsed_turns,
            language=language,
            duration_seconds=duration_seconds,
            provider_name="pre-transcribed-json",
        )

    @staticmethod
    def to_safety_turns(
        stt_result: STTTranscriptionResult,
        *,
        speaker_override: Optional[str] = None,
    ) -> List[Turn]:
        """Extract Turn objects from STTTranscriptionResult for SafetyEngine.

        If speaker_override is provided by the evaluator (e.g. 'agent' or 'customer'),
        it is explicitly tagged with speaker_source='user_provided'. Otherwise the
        original 'unknown' speaker and 'stt_unidentified' source are preserved.
        """
        override = (
            speaker_override.strip().lower()
            if isinstance(speaker_override, str) and speaker_override.strip()
            else None
        )
        if override and override != "unknown":
            return [
                Turn(
                    speaker=override,
                    text=t.text,
                    turn_index=t.turn_index,
                    speaker_source="user_provided",
                )
                for t in stt_result.turns
            ]
        return list(stt_result.turns)
