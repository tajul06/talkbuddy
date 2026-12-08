# TalkBuddy

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A real-time conversational voice agent powered by local, open-source AI models.**

TalkBuddy delivers low-latency, full-duplex voice conversations using local speech recognition, local or OpenAI-compatible LLM inference, and neural text-to-speech. Inspired by Sesame Maya, it runs on your own hardware with no mandatory cloud dependencies.

---

## Preview

| Dashboard | Live Voice Call |
|---|---|
| ![TalkBuddy Dashboard](docs/images/dashboard.png) | ![TalkBuddy Call UI](docs/images/call-ui.png) |

---

## Features

- **Real-time full-duplex streaming** — Bidirectional WebSocket audio with pipelined sentence-by-sentence TTS synthesis
- **Live barge-in** — Interrupt the assistant mid-sentence naturally via thread-safe `CancellationToken` cancellation
- **Dual STT engines** — Switch between `whisper` (`faster-whisper`) and `parakeet` (Parakeet TDT) at runtime via `STTManager`
- **Dual TTS backends** — Use built-in `kokoro` (Kokoro-82M, 24kHz multi-voice) or external `crispasr` HTTP TTS
- **Three-layer SQLite memory** — Short-term conversation turns, LLM-generated session summaries, and long-term user facts stored locally in `data/talkbuddy.db`
- **Multiple personas** — Built-in conversational personas (`maya`, `miles`, `nora`)
- **Modern web UI** — React 19 + Vite + Tailwind CSS interface (`talkbuddy-final-ui`) with live audio streaming and settings controls
- **Model-agnostic LLM** — Works with `llama-server` (llama.cpp with Vulkan/CUDA) or any OpenAI-compatible endpoint

---

## Architecture

```text
[Client Mic (16kHz PCM)]
        │ (WebSocket)
        ▼
  [Silero VAD v5] ──(speech endpoint)──► [STTManager (Whisper / Parakeet)]
                                                    │
                                                    ▼
                                         [Prompt + 3-Layer Memory]
                                                    │
                                                    ▼
                                        [LLM (llama-server / OpenAI API)]
                                                    │ (streaming tokens)
                                                    ▼
                                            [SentenceChunker]
                                                    │ (sentence boundaries)
                                                    ▼
                                        [TTSManager (Kokoro / CrispASR)]
                                                    │ (24kHz PCM)
                                                    ▼
                                        [Client Speaker via WebSocket]
```

### Core Components

- **VAD (`app/services/vad_service.py`)**: Silero VAD v5 processing 512-sample frames at 16kHz
- **STT (`app/services/stt_service.py`)**: `STTManager` supporting `whisper` (`faster-whisper`) and `parakeet`
- **LLM (`app/services/llm_service.py`)**: Async streaming client for external `llama-server` or OpenAI-compatible endpoints
- **Pipeline (`app/pipeline/`)**: `PipelineOrchestrator`, `SentenceChunker` (low-latency first-sentence flushing), and `InterruptionCoordinator`
- **TTS (`app/services/tts_service.py`)**: `TTSManager` supporting `kokoro` (Kokoro-82M) and `crispasr`
- **Memory (`app/services/db_service.py`, `memory_service.py`, `memory_worker.py`)**:
  1. **Short-term**: Recent turns in-memory with auto-pruning
  2. **Session summaries**: Background LLM summaries of past conversations
  3. **Long-term facts**: Persistent user preferences and facts stored in SQLite

---

## Personas & Voices

### Built-in Personas
- `maya` — Warm, natural conversational companion
- `miles` — Direct, upbeat conversational partner
- `nora` — Calm, grounded conversational partner

### Kokoro TTS Voices
- **American Female:** `af_heart` (default), `af_sky`, `af_bella`, `af_sarah`
- **American Male:** `am_adam`, `am_michael`
- **British:** `bf_emma`, `bm_george`

---

## Quick Start

### Prerequisites

- **Python 3.11+**
- **Node.js 18+** (for `talkbuddy-final-ui`)
- **llama.cpp** (`llama-server`) for local GGUF inference (Vulkan for AMD Radeon, CUDA for NVIDIA, or CPU)
- **Disk Space:** ~6–8 GB for models and dependencies

### 1. Clone the Repository

```bash
git clone https://github.com/tajul06/talkbuddy.git
cd talkbuddy
```

### 2. Install Python Dependencies

```bash
python -m venv .venv
.venv\Scripts\activate  # On Linux/macOS: source .venv/bin/activate

# With uv (recommended)
uv pip install -r requirements.txt

# Or with pip
pip install -r requirements.txt
```

### 3. Download Models

Place a GGUF LLM model at `models/llm/model.gguf` (for example, Llama 3.2 3B Instruct or Llama 3.1 8B Instruct Q4_K_M).

> **Note:** `faster-whisper`, Kokoro-82M, and Silero VAD v5 auto-download on first startup.

### 4. Configure Environment

```bash
cp .env.example .env
```

Adjust `.env` as needed (see [Configuration](#configuration)).

### 5. Start Services

**Terminal 1 — LLM Server (`llama-server`):**

```bash
llama-server -m models/llm/model.gguf --host 0.0.0.0 --port 8080 -ngl 99 -c 4096 -fa --cache-prompt
```

*(On Windows/MSYS2, you can also adapt [start_llm_server.sh](start_llm_server.sh).)*

**Terminal 2 — TalkBuddy Backend:**

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 3 — Web UI (`talkbuddy-final-ui`):**

```bash
cd talkbuddy-final-ui
npm install
npm run dev
```

Open the local URL printed by Vite (typically `http://localhost:5173`).

---

## Configuration

All settings are defined in `app/core/config.py` using Pydantic `BaseSettings` with `__` as the nested delimiter:

```ini
# Server
SERVER__HOST=0.0.0.0
SERVER__PORT=8000
SERVER__LOG_LEVEL=INFO

# LLM (external llama-server or OpenAI-compatible server)
LLM__API_URL=http://localhost:8080
LLM__TEMPERATURE=0.7
LLM__MAX_TOKENS=256

# STT
STT__MODEL_SIZE=large-v3-turbo
STT__DEVICE=cpu
STT__COMPUTE_TYPE=int8
STT__LANGUAGE=en

# TTS
TTS__BACKEND=kokoro           # "kokoro" or "crispasr"
TTS__VOICE=af_heart
TTS__SPEED=1.0
TTS__LANG_CODE=a

# VAD
VAD__THRESHOLD=0.5
VAD__MIN_SILENCE_DURATION_MS=350
VAD__MIN_SPEECH_DURATION_MS=96

# Audio
AUDIO__INPUT_SAMPLE_RATE=16000
AUDIO__OUTPUT_SAMPLE_RATE=24000

# Local SQLite database
DATABASE__PATH=data/talkbuddy.db
```

---

## API & WebSocket Reference

Interactive Swagger docs are available at `http://localhost:8000/docs` when the server is running.

### Core REST (`/api/v1`)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | System status and loaded model info |
| `POST` | `/api/v1/voice/chat` | Upload WAV audio and receive streamed WAV response |
| `POST` | `/api/v1/text/chat` | Text chat with optional audio |
| `POST` | `/api/v1/text/chat/stream` | Text chat with streaming audio response |
| `POST` | `/api/v1/sessions` | Create a new session |
| `GET` | `/api/v1/sessions` | List active sessions |
| `GET` | `/api/v1/sessions/history` | List past sessions |
| `DELETE` | `/api/v1/sessions/history` | Clear past session history |
| `GET` | `/api/v1/sessions/{session_id}` | Get session details |
| `DELETE` | `/api/v1/sessions/{session_id}` | Delete a session |
| `GET` | `/api/v1/config` | Inspect current configuration (`/llm`, `/tts`, `/vad`) |

### Memory (`/api/v1/memory`)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/memory/facts` | List stored user facts |
| `POST` | `/api/v1/memory/facts` | Create a user fact |
| `PUT` | `/api/v1/memory/facts/{fact_id}` | Update a user fact |
| `DELETE` | `/api/v1/memory/facts/{fact_id}` | Delete a user fact |
| `DELETE` | `/api/v1/memory/facts` | Wipe all user facts |
| `GET` | `/api/v1/memory/summaries` | List session summaries |
| `DELETE` | `/api/v1/memory/summaries/{session_id}` | Delete a session summary |

### Engine & Model Settings (`/api`)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/settings/experiments` | Get persisted engine/model settings |
| `PUT` | `/api/settings/experiments` | Update persisted engine/model settings |
| `PUT` | `/api/experiments/stt` | Switch active STT engine (`whisper` or `parakeet`) |
| `GET` | `/api/tts/health` | Check CrispASR TTS server health |
| `POST` | `/api/llm/models` | List models from an OpenAI-compatible endpoint |
| `POST` | `/api/llm/test` | Test connection and measure TTFT on an LLM endpoint |
| `GET` | `/api/prompts/{persona_id}` | Get persona prompt (`maya`, `miles`, `nora`) |

### WebSocket (`/api/v1/voice/stream`)

- **Client → Server:** Binary frames (`16kHz` 16-bit mono PCM, 512 samples/frame) and JSON control messages (`init`, `interrupt`, `ping`).
- **Server → Client:** Binary frames (`24kHz` 16-bit mono PCM) and JSON events (`agent_state`, `vad_state`, `transcript`, `llm_chunk`, `turn_end`, `interrupted`, `error`).

---

## Testing

Run the full test suite or unit tests with `pytest`:

```bash
# All tests
python -m pytest tests/ -v

# Unit tests only
python -m pytest tests/unit/ -v
```

---

## Project Structure

```text
talkbuddy/
├── app/
│   ├── main.py                    # FastAPI app factory & lifespan
│   ├── api/
│   │   ├── experiments.py         # Engine switching & LLM proxy endpoints
│   │   └── v1/                    # Core REST & WebSocket endpoints
│   ├── core/                      # Config, logging, constants, prompts
│   ├── pipeline/                  # Orchestrator, chunker, interruption
│   ├── schemas/                   # Pydantic request/response & WS schemas
│   ├── services/                  # VAD, STT, LLM, TTS, DB, Memory, Session
│   └── utils/                     # Audio conversions & thread executors
├── talkbuddy-final-ui/            # React 19 + Vite + Tailwind CSS web UI
├── models/                        # Local GGUF LLM and speech models
├── data/                          # SQLite database (talkbuddy.db)
├── tests/                         # Unit and integration tests
├── .env.example                   # Environment variable template
├── requirements.txt               # Python dependencies
├── start_llm_server.sh            # Example llama-server launch script
├── LICENSE                        # MIT License
└── README.md
```

---

## Troubleshooting

- **Microphone blocked over LAN:** Browsers require a secure context (HTTPS or `localhost`) for `getUserMedia`. Use `localhost` for local testing or configure HTTPS for LAN access.
- **LLM latency too high:** Use a smaller quantized model (e.g., 3B Q4_K_M), lower `LLM__MAX_TOKENS`, and pass `-ngl 99 -fa --cache-prompt` to `llama-server`.
- **STT too slow on CPU:** Switch `STT__MODEL_SIZE` to `small` or `base`, or switch to `parakeet` via `/api/experiments/stt`.

---

## Acknowledgments

- [llama.cpp](https://github.com/ggerganov/llama.cpp) — Local LLM inference
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — Speech-to-text
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) — Neural text-to-speech
- [Silero VAD](https://github.com/snakers4/silero-vad) — Voice activity detection

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
