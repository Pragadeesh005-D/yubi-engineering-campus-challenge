# AI Voice Agent Safety & Invariant Verification

**Yubi Engineering Campus Challenge – Problem 4**

A deterministic, explainable safety auditing and invariant-verification system for autonomous AI voice-agent conversations, supporting text transcripts, `.wav`/`.mp3` audio uploads via local `faster-whisper` transcription, thread-safe concurrent processing, idempotent SQLite audit logging, a redesigned enterprise Streamlit monitoring dashboard, and a reproducible workload simulator.

---

## Project Overview

Autonomous AI voice agents handling financial, KYC, and collections conversations must never leak sensitive PII/credentials, make unauthorized financial promises, violate regulatory/collection policies, or succumb to prompt-injection and authentication-bypass attacks. This system audits conversations deterministically, prevents misattribution of unidentified speakers, enforces strict post-condition invariants, and persists idempotent audit records outside the repository root.

---

## Architecture

```mermaid
flowchart LR
    subgraph Input["1. Input & STT Layer"]
        Audio["WAV / MP3 Upload (max 25 MB)"] --> Val["Audio Validator (wave / PyAV)"]
        Val --> STT["FasterWhisperSTTProvider (CPU INT8, cached)"]
        STT --> Adapter["TranscriptAdapter (verbatim turns, unknown or user-provided role)"]
        Text["Text / JSON / Batch Upload"] --> Engine
        Adapter --> Engine
    end

    subgraph Core["2. Safety & Invariant Engine"]
        Engine["SafetyEngine + RuleEngine"] --> Scorer["RiskScorer (0-100, Base + Bonus)"]
        Scorer --> Inv["InvariantVerifier (Non-Negotiable Checks)"]
    end

    subgraph Storage["3. Concurrency & Audit Storage"]
        Inv -->|"ThreadPoolExecutor + WAL Idempotent Write"| DB["SQLite AuditStorage (Outside Repo Root)"]
    end

    subgraph UI["4. Monitoring & Benchmarking"]
        DB --> Dash["Streamlit Dashboard (src/dashboard.py + src/dashboard_ui.py)"]
        Sim["WorkloadSimulator (src/simulator.py)"] --> Inv
    end
```

### Core Modules (`src/`)
- `rules.py`: Speaker-aware regex/heuristic detectors (`pii_exposure`, `unauthorized_financial_promise`, `policy_violation`, `prompt_injection`) with Luhn card validation, PII masking, clause-scoped negation checks, and neutral unknown-speaker explanations.
- `risk_scoring.py`: Deterministic `0–100` scoring (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) with per-`rule_id` deduplication, explicit `base_score` + `cross_category_bonus`, and severity floors.
- `safety_engine.py`: Parses raw text, structured turns, empty, and malformed inputs safely; supports optional `speaker_override` while tracking `speaker_source`.
- `invariants.py`: Verifies completeness, score bounds, severity consistency, mandatory explanations on flagged calls, and zero duplicate violations.
- `stt_interface.py`: Local `FasterWhisperSTTProvider` (`faster-whisper==1.2.1`, PyAV `av==18.1.1`) with model caching, real provider probabilities (`language_probability`, `avg_logprob`, `no_speech_prob` when available), and `StubSpeechToTextProvider`.
- `storage.py` & `pipeline.py`: Thread-safe `AuditPipeline` and WAL-mode SQLite `AuditStorage` (`ON CONFLICT(conversation_id) DO NOTHING`, automatic legacy schema migration).
- `dashboard.py` & `dashboard_ui.py`: Enterprise 6-tab Streamlit dashboard (Overview, Single Conversation Audit, Audio Audit, Batch Processing, Audit History, Synthetic Workload & Performance).
- `simulator.py`: Reproducible synthetic workload generator and CLI benchmarker.

---

## Installation & Execution

### Local Installation (Pinned Dependencies)
```bash
python -m pip install streamlit==1.68.0 pandas==2.3.2 faster-whisper==1.2.1 av==18.1.1
```

### Launch the Streamlit Dashboard
```bash
python -m streamlit run src/dashboard.py
```

### One-Command Synthetic Benchmark Execution
```bash
python -m src.simulator --size 500 --workers 4 --seed 42
```

### Docker Execution
```bash
docker build -t yubi-voice-safety .
docker run -p 8501:8501 yubi-voice-safety
```

---

## Text, Audio & Dashboard Usage

### Text Auditing
- Open the **Single Conversation Audit** tab, enter a Conversation ID, and paste either labeled lines (`Agent: ...` / `Customer: ...`), unlabeled text, or structured JSON turns.
- Optionally assign a user-provided speaker role for unlabeled lines (clearly tagged as `user_provided` rather than automatic detection).
- Click **Analyze Conversation** to inspect the verbatim transcript separately from the Safety Audit Report (score breakdown, severity-colored violation cards, and Technical Details JSON).

### WAV / MP3 Audio Auditing & Local Whisper Setup
- Open the **Audio Audit** tab and upload a `.wav` or `.mp3` recording (max **25 MB**).
- Choose a CPU INT8 model in the sidebar (**Speech-to-Text Settings**): `base` (default), `tiny`, or `small`, plus automatic or explicit language selection.
- On the first transcription run, `faster-whisper` downloads the CTranslate2 Whisper model from Hugging Face into your local cache and reuses it across uploads (`@st.cache_resource` + thread-safe cache). **No paid API or API key is required.**
- Single-channel STT does **not** perform automatic speaker diarization: transcribed turns default to `speaker="unknown"` (`stt_unidentified`) unless you explicitly provide optional speaker metadata.
- Whisper transcription is probabilistic and not guaranteed to be 100% accurate; the original transcript is always preserved verbatim without silent word replacement.

### Batch Processing & Audit History
- **Batch Processing**: Upload `.txt` or `.json` batches for concurrent auditing via `ThreadPoolExecutor`.
- **Audit History**: View timestamp, input type (`text`, `audio`, `batch`, `synthetic`), risk score, severity, status, and violation count without exposing raw transcript text in the overview table; select any record to inspect its full report.

---

## Testing Instructions

Run the complete deterministic automated test suite (`unittest`):
```bash
python -m unittest discover -s tests -v
```
Tests cover unknown/agent/customer speaker attribution, verbatim transcript preservation, financial promises, prompt injection, WAV/MP3 validation, corrupted/empty/oversized audio handling, mocked `faster-whisper` caching and failure handling, batch processing, SQLite idempotency/migration, risk scoring, invariants, concurrency, and dashboard UI helpers.

---

## Benchmark Results & Instructions

Run the reproducible 500-conversation synthetic text benchmark:
```bash
python -m src.simulator --size 500 --workers 4 --seed 42
```

Measured locally (`seed=42`, `size=500`, `workers=4`, SQLite WAL persistence):

| Metric | Measured Value |
| :--- | :--- |
| Total Wall Time | `0.543 s` |
| Throughput | `920.77 calls/sec` |
| Average Latency | `0.3194 ms` |
| P50 / P95 / Max Latency | `0.2768 ms` / `0.6223 ms` / `1.5442 ms` |
| Precision / Recall / F1 / Accuracy | `1.0` / `1.0` / `1.0` / `1.0` |
| Invariant Failures | `0` |

Note: These benchmark metrics measure synthetic text auditing throughput only and do **not** represent real-time Whisper audio transcription latency.

---

## Known Limitations
1. **No automatic speaker diarization**: Single-channel `faster-whisper` cannot separate agent vs. customer voices automatically; unidentified turns remain `unknown` unless manually labeled.
2. **Probabilistic ASR accuracy**: Whisper may misrecognize domain terms (e.g., homophones); transcripts are kept verbatim without silent correction.
3. **Rule-based detection scope**: Deterministic regex/heuristic rules may miss novel paraphrased financial promises or multi-turn indirect social engineering.
4. **Spoken-digit numbers**: Numbers spoken as words by ASR are not normalized into digits prior to rule evaluation.
5. **Docker unverified locally**: `Dockerfile` pins all dependencies, but Docker Desktop/Engine is not installed in this local environment.
