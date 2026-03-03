# Voice Agent Project

Comprehensive local real-time voice-to-text pipeline with lightweight LLM post-processing and a dashboard for live metrics.

---

**Purpose:** This project records microphone audio, performs VAD chunking, sends chunks to Whisper ASR for transcription, refines transcriptions with a local LLM (preferred: Ollama + `tinyllama`) and exposes a dashboard to monitor ASR/LLM metrics and recent chunk history.

---

**Quick Links**
- **Run server:** `C:/Users/Aryaman/voice_agent_project/voice_agent_env/Scripts/python.exe -m uvicorn src.streaming_service:app --reload`
- **Dashboard:** http://127.0.0.1:8000/dashboard
- **WebSocket endpoint (test page):** ws://127.0.0.1:8000/ws — interactive demo at http://127.0.0.1:8000/test
- **Simulation:** `tools/simulate_transcription.py` (writes `logs/simulate_transcription.log`)
- **Tests:** `test_all_components.py` (writes `logs/test_all_components.log` when run with logging redirected)

---

**Prerequisites**
- OS: Windows (instructions use PowerShell examples). Should work on Linux/macOS with equivalent shell commands.
- Python 3.10+ recommended. The project uses a virtualenv at `voice_agent_env/` in this workspace.
- If you want to use local Ollama (recommended): install Ollama from https://ollama.ai and run the Ollama daemon.

**Python packages (minimum)**
- fastapi, uvicorn, requests, transformers, torch, scipy, numpy, sounddevice, openai-whisper (or `whisper`), jinja2

If you don't have a `requirements.txt`, you can install these manually (example):
```powershell
.\voice_agent_env\Scripts\python.exe -m pip install --upgrade pip
.\voice_agent_env\Scripts\python.exe -m pip install fastapi uvicorn requests transformers torch scipy numpy sounddevice openai-whisper jinja2
```

If you prefer a minimal pinned set of runtime dependencies (smaller, faster install), see `requirements-minimal.txt` in the project root. Install it into your virtualenv with:

```powershell
C:/Users/Aryaman/voice_agent_project/voice_agent_env/Scripts/python.exe -m pip install -r requirements-minimal.txt
```

---

**Project layout (important files)**
- `src/streaming_service.py`: main FastAPI app and `VoiceAgent`. Mounts the dashboard sub-app and hosts the WebSocket `/ws` and test page `/test`.
- `src/simple_vad_chunker.py`: contains `ChunkConfig` and `SimpleVADChunker` — this is where chunking config lives.
- `src/whisper_asr.py`: wrapper around Whisper ASR model usage.
- `src/llm_processor.py`: LLM integration. Primary path: local Ollama HTTP API (http://127.0.0.1:11434). Fallback: Hugging Face `google/flan-t5-small` lazy-loading, final fallback: rule-based corrections.
- `src/metrics.py`: thread-safe metrics aggregator and recent per-chunk history (circular buffer).
- `src/dashboard.py` & `templates/dashboard.html`: dashboard UI and API endpoint (`/dashboard/metrics`).
- `tools/simulate_transcription.py`: sample runner that transcribes `harvard.wav` and calls the LLM; logs to `logs/simulate_transcription.log`.
- `test_all_components.py`: small integration and import test suite.

---

How to run (PowerShell examples)

1) Start the local Ollama daemon (recommended)

 - Install / run Ollama per their docs. Then pull the tiny model (one of two ways):

```powershell
# If you have Ollama CLI available
ollama pull tinyllama

# Alternatively, use the included probe tool to pull via Ollama HTTP API
.\voice_agent_env\Scripts\python.exe tools\ollama_probe.py --pull tinyllama
```

2) Start the FastAPI server (use the project virtualenv to ensure packages are available):

```powershell
C:/Users/Aryaman/voice_agent_project/voice_agent_env/Scripts/python.exe -m uvicorn src.streaming_service:app --reload
```

Open the dashboard in your browser:

http://127.0.0.1:8000/dashboard

Open the interactive test page (connects to the WebSocket):

http://127.0.0.1:8000/test

3) Run the simulation/example transcription (saves logs)

```powershell
$env:PYTHONPATH='src'
$env:PYTHONUTF8='1'  # avoid emoji encoding issues on Windows consoles
.\voice_agent_env\Scripts\python.exe tools\simulate_transcription.py
```

The simulation logs to `logs/simulate_transcription.log` and prints a summary to the console.

4) Run the test suite

```powershell
$env:PYTHONUTF8='1'
.\voice_agent_env\Scripts\python.exe test_all_components.py
```

You can capture the test output to a log file:

```powershell
.\voice_agent_env\Scripts\python.exe test_all_components.py 2>&1 | Tee-Object -FilePath logs\test_all_components.log
```

---

Dashboard details
- Endpoint: mounted at `/dashboard` and associated metrics endpoint at `/dashboard/metrics` (when mounted through `src/streaming_service.py`).
- What it shows:
  - **Chunks Processed**: running count of chunks the ASR has processed
  - **Avg ASR Time**: average time spent running ASR per chunk (seconds)
  - **Avg Confidence**: running average ASR confidence score
  - **Avg LLM Time**: average time spent by the LLM refinement
  - **Last Model**: last LLM model used (e.g., `tinyllama`)
  - **Current Domain**: detected domain for recent chunks
  - **Recent Chunks**: table of recent per-chunk timings (ASR/LLM), confidence, model and domain

If you see a JSON response or "detail: Not Found" in the browser, refresh the page after starting the server and ensure the dashboard is being loaded from `/dashboard` (we use a relative fetch for `/dashboard/metrics`).

---

Common issues & troubleshooting

- "UnicodeEncodeError" or garbled console characters when printing emoji on Windows:
  - Set `PYTHONUTF8=1` in PowerShell before running python or run `chcp 65001` to switch to UTF-8 code page.
  - Example:
    ```powershell
    $env:PYTHONUTF8 = '1'
    chcp 65001
    .\voice_agent_env\Scripts\python.exe test_all_components.py
    ```

- If the dashboard shows a JSON error with `detail: Not Found`:
  - Make sure the server is running and you opened `/dashboard` (the dashboard fetches `metrics` relative to the current path so mounting matters).

- If the simulation triggers a large HF model download:
  - Ensure Ollama + `tinyllama` is running/pulled. If Ollama is available the code will use it and avoid HF downloads. To force HF behavior you can temporarily disable Ollama in `src/llm_processor.py` by creating `LLMProcessor(use_ollama=False)` where the instance is created (or stop the Ollama service).

- If ASR is slow:
  - Use a smaller Whisper model (e.g., `tiny`) or run on a machine with a GPU (Torch + CUDA). The environment currently uses CPU by default.

---

Development notes & extension points

- To change chunking defaults edit `src/simple_vad_chunker.py` and the `ChunkConfig` dataclass.
- To customize LLM prompts or domain detection, edit `src/llm_processor.py` (functions `_refine_with_ollama`, `_refine_with_hf`, and `detect_domain`).
- Metrics are provided by `src/metrics.py`. You can increase history size by changing the default `history_size` parameter.

---

Security & privacy
- The system is designed to avoid persistent cross-session learning: conversation context is only kept in-memory for the running process and is not stored persistently.
- If you operate with sensitive audio/text, ensure you run the entire stack locally and do not enable remote model APIs.

---

Where to go next (suggestions)
- Add model-selection controls to the dashboard (allow toggling Ollama vs HF fallback).
- Add per-chunk visual timelines / simple charts for ASR vs LLM time to spot latency spikes.
- Add persistent logging/rotation and a small retention policy for `logs/`.

---

If anything here is unclear or you want the README expanded with exact dependency pins and example `requirements.txt` or `pyproject.toml`, tell me which format you prefer and I'll add it.
