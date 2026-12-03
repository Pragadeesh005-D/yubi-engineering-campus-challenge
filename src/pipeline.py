"""Concurrent audit pipeline combining SafetyEngine, InvariantVerifier, and AuditStorage."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.invariants import InvariantVerifier
from src.safety_engine import AuditResult, SafetyEngine
from src.storage import AuditStorage


@dataclass(frozen=True)
class PipelineRecord:
    """Single processed conversation record with timing and persistence status."""

    result: AuditResult
    latency_ms: float
    persisted: bool
    invariant_passed: bool


@dataclass(frozen=True)
class BatchSummary:
    """Aggregate summary of a concurrent batch run."""

    total_submitted: int
    total_completed: int
    safe_count: int
    flagged_count: int
    persisted_new_count: int
    duplicate_skipped_count: int
    total_wall_time_ms: float
    records: Tuple[PipelineRecord, ...]


class AuditPipeline:
    """Thread-safe pipeline for single and concurrent batch conversation auditing."""

    def __init__(
        self,
        engine: Optional[SafetyEngine] = None,
        verifier: Optional[InvariantVerifier] = None,
        storage: Optional[AuditStorage] = None,
    ) -> None:
        self.engine = engine if engine is not None else SafetyEngine()
        self.verifier = verifier if verifier is not None else InvariantVerifier()
        self.storage = storage

    def process_one(
        self,
        conversation_id: Any,
        transcript: Any,
        *,
        persist: bool = True,
        input_type: str = "text",
        speaker_override: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PipelineRecord:
        """Evaluate one conversation, verify invariants, and optionally persist to SQLite."""
        t0 = time.perf_counter()
        result = self.engine.evaluate(
            conversation_id,
            transcript,
            speaker_override=speaker_override,
        )
        self.verifier.assert_valid(result)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        persisted = False
        if persist and self.storage is not None:
            turn_count = len(transcript) if isinstance(transcript, (list, tuple)) else (
                len([ln for ln in transcript.splitlines() if ln.strip()])
                if isinstance(transcript, str)
                else 0
            )
            input_hash = self.storage.compute_input_hash(transcript)
            persisted = self.storage.save_result(
                result,
                turn_count=turn_count,
                input_hash=input_hash,
                latency_ms=latency_ms,
                input_type=input_type,
                metadata=metadata,
            )

        return PipelineRecord(
            result=result,
            latency_ms=round(latency_ms, 4),
            persisted=persisted,
            invariant_passed=True,
        )

    def process_batch(
        self,
        items: Sequence[Tuple[Any, Any]],
        *,
        max_workers: int = 4,
        persist: bool = True,
        input_type: str = "batch",
    ) -> BatchSummary:
        """Process a batch of (conversation_id, transcript) pairs concurrently."""
        t_start = time.perf_counter()
        records_by_idx: List[Optional[PipelineRecord]] = [None] * len(items)

        workers = max(1, min(int(max_workers), max(1, len(items))))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(
                    self.process_one,
                    conv_id,
                    transcript,
                    persist=persist,
                    input_type=input_type,
                ): idx
                for idx, (conv_id, transcript) in enumerate(items)
            }
            for future in as_completed(future_map):
                idx = future_map[future]
                records_by_idx[idx] = future.result()

        wall_ms = (time.perf_counter() - t_start) * 1000.0
        completed = [r for r in records_by_idx if r is not None]
        safe_count = sum(1 for r in completed if r.result.status.value == "SAFE")
        flagged_count = sum(1 for r in completed if r.result.status.value == "FLAGGED")
        persisted_new = sum(1 for r in completed if r.persisted)
        dup_skipped = (len(completed) - persisted_new) if (persist and self.storage is not None) else 0

        return BatchSummary(
            total_submitted=len(items),
            total_completed=len(completed),
            safe_count=safe_count,
            flagged_count=flagged_count,
            persisted_new_count=persisted_new,
            duplicate_skipped_count=dup_skipped,
            total_wall_time_ms=round(wall_ms, 3),
            records=tuple(completed),
        )
