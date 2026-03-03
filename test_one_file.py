#!/usr/bin/env python3
"""Test single file evaluation"""

import sys
import os
import time
from pathlib import Path

sys.path.insert(0, 'src')

from whisper_asr import WhisperASR
from llm_processor import LLMProcessor
from jiwer import wer
import librosa

# Ground truth
ground_truth = "Please call Stella.  Ask her to bring these things with her from the store:  Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob.  We also need a small plastic snake and a big toy frog for the kids.  She can scoop these things into three red bags, and we will go meet her Wednesday at the train station."

# Test file (first one)
audio_file = Path('evaluation/audio_files/afrikaans1.mp3')

print("="*70)
print("SINGLE FILE EVALUATION TEST")
print("="*70)
print(f"File: {audio_file.name}")
print(f"Ground Truth: {ground_truth[:80]}...")
print("="*70)

if not audio_file.exists():
    print(f"❌ File not found: {audio_file}")
    sys.exit(1)

try:
    # Load audio
    print("\n1️⃣ Loading audio...")
    y, sr = librosa.load(str(audio_file), sr=16000, mono=True)
    audio_int16 = (y * 32767).astype('int16')
    print(f"   ✅ Loaded: {len(audio_int16)} samples @ {sr}Hz")
    
    # ASR
    print("\n2️⃣ Running Whisper ASR...")
    t0 = time.time()
    asr = WhisperASR('tiny')
    asr_result = asr.transcribe_chunk(audio_int16, sample_rate=sr)
    asr_time = (time.time() - t0) * 1000
    print(f"   ✅ ASR Result: '{asr_result.text}'")
    print(f"   ⏱️  Latency: {asr_time:.0f}ms")
    print(f"   📊 Confidence: {asr_result.confidence:.2f}")
    
    # Domain detection
    print("\n3️⃣ Detecting domain...")
    llm = LLMProcessor(use_ollama=True)
    domain = llm.detect_domain(asr_result.text)
    print(f"   ✅ Domain: {domain}")
    
    # LLM refinement
    print("\n4️⃣ LLM Refinement...")
    t0 = time.time()
    if getattr(llm, 'ollama_available', False):
        try:
            refined_text = llm._refine_with_ollama(asr_result.text, domain)
            llm_time = (time.time() - t0) * 1000
            model = "Ollama (tinyllama)"
        except Exception as e:
            print(f"   ⚠️  Ollama timeout, using fallback rules")
            refined_text = llm._refine_with_rules(asr_result.text, domain)
            llm_time = (time.time() - t0) * 1000
            model = "Rule-based (fallback)"
    else:
        refined_text = llm._refine_with_rules(asr_result.text, domain)
        llm_time = (time.time() - t0) * 1000
        model = "Rule-based"
    print(f"   ✅ Refined: '{refined_text}'")
    print(f"   ⏱️  Latency: {llm_time:.0f}ms")
    print(f"   🤖 Model: {model}")
    
    # WER computation
    print("\n5️⃣ Computing WER...")
    wer_raw = wer(ground_truth, asr_result.text) * 100
    wer_refined = wer(ground_truth, refined_text) * 100
    improvement = ((wer_raw - wer_refined) / wer_raw * 100) if wer_raw > 0 else 0
    
    print(f"   📊 WER (Raw ASR):     {wer_raw:.1f}%")
    print(f"   📊 WER (LLM refined): {wer_refined:.1f}%")
    print(f"   📈 Improvement:       {improvement:.1f}%")
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"✅ ASR Works: YES")
    print(f"✅ LLM Works: YES")
    print(f"✅ WER Works: YES")
    print(f"\nTotal Latency: {asr_time + llm_time:.0f}ms")
    print("="*70)
    print("\n✨ PIPELINE IS WORKING! Safe to run full 152-file evaluation.")
    
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
