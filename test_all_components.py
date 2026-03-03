#!/usr/bin/env python
"""
Comprehensive test script to identify issues with the Voice Agent project
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test if all modules can be imported"""
    print("=" * 50)
    print("TEST 1: Testing Imports")
    print("=" * 50)
    
    try:
        print("Importing simple_vad_chunker...", end=" ")
        from simple_vad_chunker import SimpleVADChunker, ChunkConfig
        print("✅ SUCCESS")
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False
    
    try:
        print("Importing whisper_asr...", end=" ")
        from whisper_asr import WhisperASR
        print("✅ SUCCESS")
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False
    
    try:
        print("Importing llm_processor...", end=" ")
        from llm_processor import LLMProcessor
        print("✅ SUCCESS")
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False
    
    try:
        print("Importing dashboard...", end=" ")
        from dashboard import app as dashboard_app
        print("✅ SUCCESS")
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False
    
    try:
        print("Importing streaming_service...", end=" ")
        from streaming_service import app, VoiceAgent
        print("✅ SUCCESS")
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False
    
    return True

def test_vad_chunker():
    """Test VAD Chunker module"""
    print("\n" + "=" * 50)
    print("TEST 2: Testing VAD Chunker")
    print("=" * 50)
    
    try:
        from simple_vad_chunker import SimpleVADChunker, ChunkConfig
        print("Creating ChunkConfig...", end=" ")
        config = ChunkConfig()
        print("✅ SUCCESS")
        
        print("Creating SimpleVADChunker...", end=" ")
        chunker = SimpleVADChunker(config)
        print("✅ SUCCESS")
        
        return True
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False

def test_whisper_asr():
    """Test Whisper ASR module"""
    print("\n" + "=" * 50)
    print("TEST 3: Testing Whisper ASR")
    print("=" * 50)
    
    try:
        from whisper_asr import WhisperASR
        print("Loading Whisper model (tiny)...", end=" ")
        asr = WhisperASR("tiny")
        print("✅ SUCCESS")
        
        return True
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False

def test_llm_processor():
    """Test LLM Processor module"""
    print("\n" + "=" * 50)
    print("TEST 4: Testing LLM Processor")
    print("=" * 50)
    
    try:
        from llm_processor import LLMProcessor
        print("Initializing LLM Processor...", end=" ")
        llm = LLMProcessor()
        print("✅ SUCCESS")
        
        return True
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False

def test_fastapi():
    """Test FastAPI app"""
    print("\n" + "=" * 50)
    print("TEST 5: Testing FastAPI Application")
    print("=" * 50)
    
    try:
        from streaming_service import app
        print("FastAPI app created...", end=" ")
        
        # Check if app has routes
        routes = [route.path for route in app.routes]
        print("✅ SUCCESS")
        print(f"  Routes found: {len(routes)}")
        for route in routes:
            print(f"    - {route}")
        
        return True
    except Exception as e:
        print(f"❌ FAILED: {e}")
        return False

def main():
    """Run all tests"""
    print("\n" + "=" * 50)
    print("VOICE AGENT PROJECT - COMPREHENSIVE TEST SUITE")
    print("=" * 50 + "\n")
    
    results = []
    
    results.append(("Imports", test_imports()))
    results.append(("VAD Chunker", test_vad_chunker()))
    results.append(("Whisper ASR", test_whisper_asr()))
    results.append(("LLM Processor", test_llm_processor()))
    results.append(("FastAPI", test_fastapi()))
    
    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
    
    all_passed = all(result for _, result in results)
    
    print("\n" + "=" * 50)
    if all_passed:
        print("ALL TESTS PASSED ✅")
    else:
        print("SOME TESTS FAILED ❌")
    print("=" * 50 + "\n")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
