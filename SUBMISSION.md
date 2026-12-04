# Submission: Yubi Engineering Campus Challenge – Problem 4

- **Candidate Name**: Pragadeesh
- **Roll Number**: 2023503035
- **College / Institution**: Madras Institute of Technology
- **GitHub Repository URL**: https://github.com/Pragadeesh005-D/yubi-engineering-campus-challenge
- **Implementation Commit SHA**: d0b05ca5e6686127ef4892d48956deae8c314d7b

---

## 1. Problem Definition
Autonomous AI voice agents handling financial, KYC, and collections calls risk leaking PII/credentials, making unauthorized financial commitments, violating compliance policies, or succumbing to prompt-injection and authentication-bypass attacks. At 100,000 daily calls, organizations require deterministic, explainable auditing that enforces non-negotiable safety invariants, handles malformed and concurrent inputs safely, and prevents duplicate or misattributed audit records.

## 2. Solution Approach with usecase
Our solution audits both text transcripts and `.wav`/`.mp3` call recordings (e.g., loan-servicing and debt-collection voice interactions). Text inputs and local `faster-whisper` transcriptions feed a unified `SafetyEngine` detecting PII/credential exposure (CVV, OTP, Luhn-validated cards, PAN, Aadhaar, phone, email), unauthorized financial promises, policy violations, and prompt injections. Risk scores (`0–100`, `LOW` to `CRITICAL`) use per-rule deduplication, cross-category bonuses, and severity floors. Unidentified single-channel speakers remain `unknown` with neutral explanations unless manually labeled (`user_provided`).

## 3. User Interface Design wherever applicable
The redesigned dark-mode cybersecurity Streamlit dashboard (`src/dashboard.py`, `src/dashboard_ui.py`) uses a deep navy canvas (`#0B1020`), purple/electric-blue accents, and high-contrast severity badges (`CRITICAL` red, `HIGH` orange, `MEDIUM` amber, `LOW` green). It features a hero status header (live-checked Engine, STT, and SQLite health), four live KPI cards, a collapsible dark sidebar, Altair charts, a circular SVG risk gauge, readable violation cards with expandable raw JSON, and six tabs: **Overview**, **Single Conversation Audit**, **Audio Audit**, **Batch Processing**, **Audit History**, and **Synthetic Workload & Performance**.

## 4. System Architecture & Technical Approach
Maintaining strictly five root entries (`README.md`, `SUBMISSION.md`, `Dockerfile`, `src/`, `tests/`), the `src/` package separates concerns into:
- `rules.py`, `risk_scoring.py`, `safety_engine.py`: Speaker-aware rule evaluation, masking, clause-scoped negation checks, and deterministic scoring.
- `stt_interface.py`: Validates `.wav`/`.mp3` uploads (25 MB limit, `wave`/PyAV checks) and runs cached CPU INT8 `faster-whisper` (`base` default; `tiny`/`small` configurable), preserving verbatim transcripts and real model probabilities without inventing confidence values.
- `invariants.py`, `pipeline.py`, `storage.py`: `InvariantVerifier`, `ThreadPoolExecutor` batching, and WAL-mode SQLite stored outside the repo root (`YUBI_DB_PATH`) with schema migration.
- `simulator.py`: Reproducible labeled synthetic benchmarker.

## 5. Invariants, Concurrency & Edge Conditions
`InvariantVerifier` asserts six post-conditions on every `AuditResult`: (1) non-empty `conversation_id` and `SAFE`/`FLAGGED` status; (2) `risk_score` in `[0, 100]`; (3) severity consistent with thresholds/floors; (4) non-empty `explanation` on flagged calls; (5) zero violations and `risk_score == 0` on `SAFE` calls; and (6) zero duplicate `(rule_id, turn_index, evidence)` tuples. Malformed/empty inputs return safe `AuditResult`s without crashing. `AuditStorage` uses `journal_mode=WAL`, `busy_timeout=5000`, a threading lock, and `ON CONFLICT(conversation_id) DO NOTHING`; an 8-thread race test (60 unique + 20 duplicate IDs) persisted exactly 60 rows with zero lock errors.

## 6. Empirical Benchmarks & Performance Metrics
Running `python -m src.simulator --size 500 --workers 4 --seed 42` measured:
- **Wall Time**: `0.543 s` (**920.77 calls/sec**)
- **Latency**: avg `0.3194 ms`, P50 `0.2768 ms`, P95 `0.6223 ms`, max `1.5442 ms`
- **Synthetic Text Quality**: Precision `1.0`, Recall `1.0`, F1 `1.0`, Accuracy `1.0`, Invariant Failures `0`

## 7. Trade-Off Analysis & Scalability Limits
- **Single-channel STT limitation**: `faster-whisper` lacks speaker diarization; unlabeled audio segments remain `unknown`, preventing definitive agent attribution unless user-supplied.
- **Rule-based detection**: Fast, deterministic, and explainable, but less flexible on paraphrased promises than an LLM classifier; spoken-digit numbers are not normalized.
- **100k/day scaling**: 100,000 calls/day (~1.16 calls/sec avg, ~12/sec at 10x peak) fits within single-node text-auditing throughput; multi-node scaling requires a message queue and partitioned PostgreSQL. Synthetic text benchmarks exclude Whisper audio latency.

## 8. AI Assistance Audit Log (Mandatory)
- **AI Tool Used**: Antigravity AI coding assistant.
- **Scope**: Architecture design, core modules, STT integration, SQLite persistence, Streamlit UI, automated tests, `Dockerfile`, `README.md`, and `SUBMISSION.md`.
- **AI-Generated Flaw Diagnosed & Fixed**: Two concrete issues occurred during development: (1) Initial clause negation lookback (`_has_preceding_negation`) scanned 40 characters across punctuation, causing phrases like *"Don't worry, I guarantee..."* and *"If you don't pay, we will inform your employer..."* to be falsely suppressed; unit tests caught both failures and we scoped negation checks to the current clause. (2) Agent-only rules initially emitted *"Agent made..."* for `speaker="unknown"` audio transcripts; fixed via `RegexRule.resolve_explanation` with neutral unknown-speaker wording. All tests and live WAV/MP3 runs were executed locally.
