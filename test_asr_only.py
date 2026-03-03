#!/usr/bin/env python3
"""Quick test: ASR only (no LLM) to verify pipeline"""

import sys
import os
import time
from pathlib import Path

sys.path.insert(0, 'src')

from whisper_asr import WhisperASR
from whisper import load_model
from jiwer import wer
import librosa

# Ground truth
ground_truth = "Please call Stella. Ask her to bring these things with her from the store: Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob. We also need a small plastic snake and a big toy frog for the kids. She can scoop these things into three red bags, and we will go meet her Wednesday at the train station."

# Test file
audio_file = Path('evaluation/audio_files/afrikaans1.mp3')

print("="*70)
print("QUICK ASR TEST (Whisper Only)")
print("="*70)

if not audio_file.exists():
    print(f"❌ File not found: {audio_file}")
    sys.exit(1)

try:
    # Load audio
    print(f"\n1️⃣ Loading {audio_file.name}...")
    y, sr = librosa.load(str(audio_file), sr=16000, mono=True)
    audio_int16 = (y * 32767).astype('int16')
    print(f"   ✅ {len(audio_int16)} samples @ {sr}Hz")
    
    # Load Whisper model once
    print(f"\n2️⃣ Loading Whisper model (cached)...")
    model = load_model('tiny', device='cpu')
    print(f"   ✅ Model loaded")
    
    # Convert audio to floating-point before passing to Whisper
    audio_float = audio_int16.astype('float32') / 32768.0
    # Test transcription
    print(f"\n3️⃣ Transcribing audio (this takes 20-30 seconds)...")
    t0 = time.time()
    result = model.transcribe(audio_float, language='en', fp16=False)
    elapsed = (time.time() - t0) * 1000
    
    asr_text = result['text']
    print(f"   ✅ Result: '{asr_text}'")
    print(f"   ⏱️  Latency: {elapsed:.0f}ms")
    
    # Compute WER
    print(f"\n4️⃣ Computing WER...")
    wer_val = wer(ground_truth, asr_text) * 100
    print(f"   📊 WER: {wer_val:.1f}%")
    
    print("\n" + "="*70)
    print("✅ ASR PIPELINE WORKS!")
    print("="*70)
    print("Ready to run full evaluation.")
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
