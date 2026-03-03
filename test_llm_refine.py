#!/usr/bin/env python3
"""Quick test: send an English transcription to Ollama and print the refined text."""
import sys
import time
from pathlib import Path

sys.path.insert(0, 'src')

from llm_processor import LLMProcessor

text = (
    "Please call Stella. Ask her to bring these things with her from the store: Six spoons of fresh snow peas, "
    "five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need a small plastic snake "
    "and a big toy frog for the kids. She can scoop these things into three red bags, and we will go meet her "
    "Wednesday at the train station."
)

print("=== INPUT TEXT ===")
print(text)
print("==================\n")

print("Initializing LLMProcessor (Ollama)...")
llm = LLMProcessor(use_ollama=True)
print(f"Ollama available: {llm.ollama_available}\n")

if not llm.ollama_available:
    print("Ollama not available; aborting test.")
    sys.exit(2)

print("Calling Ollama refinement...")
t0 = time.time()
refined = llm._refine_with_ollama(text, domain='general', context=None)
elapsed = time.time() - t0
print(f"\n=== REFINED (t={elapsed:.2f}s) ===")
print(refined)
print("===============================\n")

# Exit with 0 so run logs are simple
sys.exit(0)
