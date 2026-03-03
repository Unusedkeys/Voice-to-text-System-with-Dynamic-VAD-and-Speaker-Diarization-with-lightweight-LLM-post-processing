#!/usr/bin/env python3
"""Test ASR initialization only"""

import sys
sys.path.insert(0, 'src')

print("Testing ASR import...")
from whisper_asr import WhisperASR

print("Initializing Whisper (tiny model)...")
try:
    asr = WhisperASR('tiny')
    print("✅ Whisper initialized successfully!")
except Exception as e:
    print(f"❌ Failed to initialize Whisper: {e}")
    sys.exit(1)

print("\nTesting LLM import...")
from llm_processor import LLMProcessor

print("Initializing LLM processor...")
try:
    llm = LLMProcessor(use_ollama=True)
    print(f"✅ LLM processor initialized!")
    print(f"   Ollama available: {getattr(llm, 'ollama_available', False)}")
except Exception as e:
    print(f"❌ Failed to initialize LLM: {e}")
    sys.exit(1)

print("\n✅ ALL IMPORTS AND INITIALIZATION SUCCESS!")
