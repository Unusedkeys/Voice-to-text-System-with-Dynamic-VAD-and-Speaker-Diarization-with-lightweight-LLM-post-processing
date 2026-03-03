# Voice Agent Architecture (Mermaid Diagram)

Embed this in GitHub markdown or Notion by pasting the code block:

```mermaid
graph LR
    A[Microphone<br/>sounddevice] -->|raw PCM| B[Dynamic VAD Chunker<br/>src/simple_vad_chunker.py]
    B -->|chunks 300-4000ms| C[Whisper ASR<br/>src/whisper_asr.py<br/>Model: tiny]
    C -->|text + confidence| D[LLM Refinement<br/>src/llm_processor.py<br/>Primary: Ollama<br/>Fallback: HF + Rules]
    C -->|raw transcript| E[WebSocket Output<br/>/ws endpoint]
    D -->|refined text| E
    D -->|timing data| F[Metrics & History<br/>src/metrics.py<br/>Thread-safe aggregator]
    F -->|JSON/metrics| G[Web Dashboard<br/>src/dashboard.py<br/>/dashboard endpoint]
    E -->|live updates| G
    
    H[Thread 1:<br/>capture] -.->|audio buffer| I[Thread 2:<br/>processing]
    I -.->|chunk queue| J[Thread 3:<br/>transcription]
    J -.->|WebSocket| E

    style A fill:#FFE6E6
    style B fill:#D4E6F1
    style C fill:#AED6F1
    style D fill:#A9CCE3
    style F fill:#F9E79F
    style E fill:#E1BEE7
    style G fill:#F8BBD0
    
```
