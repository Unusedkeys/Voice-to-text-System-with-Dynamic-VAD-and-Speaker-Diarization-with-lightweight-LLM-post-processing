#!/usr/bin/env python3
"""
generate_architecture_diagram.py

Generate system architecture diagram as a publication-ready figure.
Uses graphviz (dot) format and renders to PNG/PDF.

Requires: graphviz (system package) and python-graphviz package
Install: pip install graphviz
Then: apt-get install graphviz (Linux) or brew install graphviz (macOS) or download from graphviz.org (Windows)

Usage:
    python scripts/generate_architecture_diagram.py --output_dir results/figures
"""

import argparse
import os


def generate_architecture_dot():
    """Generate graphviz DOT representation of the Voice Agent architecture."""
    
    dot_code = r"""
digraph VoiceAgentArchitecture {
    rankdir=LR;
    node [shape=box, style="rounded,filled", fillcolor="#E8F4F8", fontname="Helvetica"];
    edge [fontname="Helvetica", fontsize=10];

    // Input
    subgraph cluster_input {
        label="Input";
        style="dashed";
        mic [label="Microphone\n(sounddevice)", fillcolor="#FFE6E6"];
    }

    // Audio Processing Pipeline
    subgraph cluster_pipeline {
        label="Audio Processing Pipeline";
        style="rounded,filled";
        fillcolor="#F0F0F0";
        
        vad [label="Dynamic VAD Chunker\n(src/simple_vad_chunker.py)\n\nConfig:\n- frame_ms: 50\n- energy_threshold: 0.005\n- min_speech_ms: 300\n- max_chunk_ms: 4000", fillcolor="#D4E6F1"];
        
        asr [label="Whisper ASR\n(src/whisper_asr.py)\n\nModel: tiny (39M)\nLatency: 2-5s/chunk\nOutput: text + confidence", fillcolor="#AED6F1"];
        
        llm [label="LLM Refinement\n(src/llm_processor.py)\n\nPrimary: Ollama tinyllama\nFallback: HF flan-t5-small\nFinal: rule-based", fillcolor="#A9CCE3"];
    }

    // Supporting Systems
    subgraph cluster_supporting {
        label="Supporting Systems";
        style="rounded,filled";
        fillcolor="#F0F0F0";
        
        metrics [label="Metrics & History\n(src/metrics.py)\n\nThread-safe aggregator\nRecent chunks: circular buffer (50)\nFields: time, confidence, domain, model", fillcolor="#F9E79F"];
        
        dashboard [label="Web Dashboard\n(src/dashboard.py)\nTemplate: templates/dashboard.html\n\nEndpoint: /dashboard\nMetrics API: /dashboard/metrics\nRefresh: 1s", fillcolor="#F8BBD0"];
        
        ws [label="WebSocket Server\n(src/streaming_service.py)\n\nEndpoint: /ws\nMessages: transcript, refined, timing\nTest page: /test", fillcolor="#E1BEE7"];
    }

    // Data Flow
    mic -> vad [label="raw PCM"];
    vad -> asr [label="chunks (300-4000ms)"];
    asr -> llm [label="text + confidence"];
    llm -> metrics [label="refined text + timing"];
    metrics -> dashboard [label="JSON/metrics"];
    asr -> ws [label="raw transcript"];
    llm -> ws [label="refined text"];
    
    // Threading
    subgraph cluster_threads {
        label="Concurrency (VoiceAgent threads)";
        style="dashed";
        fillcolor="white";
        t1 [label="capture_thread", shape="ellipse"];
        t2 [label="processing_thread", shape="ellipse"];
        t3 [label="transcription_thread", shape="ellipse"];
    }
    
    mic -> t1;
    t1 -> t2 [style="dashed"];
    t2 -> t3 [style="dashed"];
    t3 -> ws;

    // Legend
    subgraph cluster_legend {
        label="Legend";
        style="dashed";
        leg1 [label="Module/Component"];
        leg2 [label="Data Flow", shape="none", label="─────"];
    }

    // Annotation
    note [shape="note", label="All processing is local.\nNo cloud dependencies.\nPrivacy-preserving by design.", fillcolor="#FFFFCC"];
}
"""
    return dot_code


def generate_architecture_mermaid():
    """Generate Mermaid diagram (alternative, can be embedded in markdown)."""
    
    mermaid_code = """graph LR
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
    """
    return mermaid_code


def save_dot_file(output_dir: str):
    """Save DOT file and instructions for rendering."""
    os.makedirs(output_dir, exist_ok=True)
    
    dot_code = generate_architecture_dot()
    dot_path = os.path.join(output_dir, 'architecture.dot')
    
    with open(dot_path, 'w', encoding='utf-8') as f:
        f.write(dot_code)
    
    print(f"Saved: {dot_path}")
    
    # Write rendering instructions
    instructions = os.path.join(output_dir, 'RENDER_INSTRUCTIONS.txt')
    with open(instructions, 'w', encoding='utf-8') as f:
        f.write("""HOW TO RENDER ARCHITECTURE DIAGRAM
===================================

The file 'architecture.dot' is in Graphviz DOT format.

Option 1: Command-line (requires graphviz system package)
----------------------------------------------------------
# Install graphviz first:
# Ubuntu/Debian: sudo apt-get install graphviz
# macOS: brew install graphviz
# Windows: Download from https://graphviz.org/download/

# Render to PNG:
dot -Tpng architecture.dot -o architecture.png

# Render to PDF:
dot -Tpdf architecture.dot -o architecture.pdf

# Render to SVG:
dot -Tsvg architecture.dot -o architecture.svg


Option 2: Python (using python-graphviz package)
--------------------------------------------------
pip install graphviz

# Then use the following code:
from graphviz import Source
s = Source.from_file('architecture.dot')
s.render('architecture', format='png', cleanup=True)


Option 3: Online
----------------
Paste the contents of 'architecture.dot' into:
https://dreampuf.github.io/GraphvizOnline/
or
https://www.edrawsoft.com/diagram-viewer/

This will display the diagram interactively in the browser.


Output files created:
- architecture.png: raster image (for papers, presentations)
- architecture.pdf: vector format (for LaTeX papers)
- architecture.svg: scalable vector (for web)
""")
    print(f"Saved: {instructions}")


def save_mermaid_file(output_dir: str):
    """Save Mermaid markdown version."""
    os.makedirs(output_dir, exist_ok=True)
    
    mermaid_code = generate_architecture_mermaid()
    mermaid_path = os.path.join(output_dir, 'architecture_mermaid.md')
    
    with open(mermaid_path, 'w', encoding='utf-8') as f:
        f.write("# Voice Agent Architecture (Mermaid Diagram)\n\n")
        f.write("Embed this in GitHub markdown or Notion by pasting the code block:\n\n")
        f.write("```mermaid\n")
        f.write(mermaid_code)
        f.write("\n```\n")
    
    print(f"Saved: {mermaid_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate system architecture diagram.')
    parser.add_argument('--output_dir', type=str, default='results/figures',
                        help='Output directory for diagram files.')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Generating architecture diagrams in {args.output_dir}...")
    save_dot_file(args.output_dir)
    save_mermaid_file(args.output_dir)
    
    print("\nDone!")
    print("\nNext steps:")
    print(f"1. Read {args.output_dir}/RENDER_INSTRUCTIONS.txt")
    print(f"2. Render architecture.dot to PNG/PDF using graphviz or online tools")
    print(f"3. Use the rendered image in your paper (Figure 1)")


if __name__ == '__main__':
    main()
