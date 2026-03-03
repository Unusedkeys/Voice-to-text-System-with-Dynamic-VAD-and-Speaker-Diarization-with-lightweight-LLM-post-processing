#!/usr/bin/env python3
"""Quick test with just first 1 file"""

import sys
import os
from pathlib import Path
import numpy as np

sys.path.insert(0, 'src')

# Import and test
from whisper_asr import WhisperASR
from llm_processor import LLMProcessor

# Test loading one MP3 file
mp3_file = Path('evaluation/audio_files/afrikaans1.mp3')

if mp3_file.exists():
    print(f"Testing with {mp3_file}")
    
    try:
        # Load audio using pydub (simpler, avoids numba/librosa issues)
        from pydub import AudioSegment
        
        print("Loading MP3 file...")
        sound = AudioSegment.from_mp3(str(mp3_file))
        print(f"✅ Loaded audio: {sound.duration_seconds:.1f}s at {sound.frame_rate}Hz")
        
        # Convert to numpy array
        audio_array = np.array(sound.get_array_of_samples())
        if sound.channels == 2:
            audio_array = audio_array.reshape((-1, 2))
            audio_array = audio_array.mean(axis=1).astype(np.int16)
        sr = sound.frame_rate
        
        # Test ASR
        print("\nTranscribing with Whisper...")
        asr = WhisperASR('tiny')
        result = asr.transcribe_chunk(audio_array, sample_rate=sr)
        print(f"✅ ASR Result: '{result.text}' (confidence: {result.confidence:.2f})")
        
        # Test LLM  
        print("\nRefining with Ollama...")
        llm = LLMProcessor(use_ollama=True)
        domain = llm.detect_domain(result.text)
        print(f"✅ Detected domain: {domain}")
        
        refined = llm._refine_with_ollama(result.text, domain) if getattr(llm, 'ollama_available', False) else llm._refine_with_rules(result.text, domain)
        print(f"✅ LLM Result: '{refined}'")
        
        print("\n" + "="*60)
        print("✅ FULL PIPELINE WORKS!")
        print("="*60)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"❌ File not found: {mp3_file}")
