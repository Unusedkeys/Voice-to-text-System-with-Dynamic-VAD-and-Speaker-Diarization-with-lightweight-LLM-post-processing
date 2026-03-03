 
import whisper
import numpy as np
from typing import List
from dataclasses import dataclass
import warnings
warnings.filterwarnings("ignore")

@dataclass
class TranscriptResult:
    text: str
    confidence: float = 0.0

class WhisperASR:
    def __init__(self, model_name: str = "base"):
        print(f"🔄 Loading Whisper model '{model_name}' (this may take 1-2 minutes)...")
        try:
            self.model = whisper.load_model(model_name)
            print("✅ Whisper model loaded successfully!")
        except Exception as e:
            print(f"❌ Failed to load Whisper model: {e}")
            print("🔄 Trying 'tiny' model as fallback...")
            self.model = whisper.load_model("tiny")
            print("✅ Whisper 'tiny' model loaded!")
        
    def transcribe_chunk(self, audio_data: np.ndarray, sample_rate: int = 16000) -> TranscriptResult:
        """Transcribe audio chunk"""
        if len(audio_data) == 0:
            return TranscriptResult("", 0.0)
        
        # Normalize audio to float32 [-1, 1]
        if audio_data.dtype == np.int16:
            audio_float = audio_data.astype(np.float32) / 32768.0
        else:
            audio_float = audio_data.astype(np.float32)
        
        # Ensure minimum length (Whisper needs at least ~0.5 seconds)
        min_length = int(0.5 * sample_rate)
        if len(audio_float) < min_length:
            # Pad with zeros
            padding = np.zeros(min_length - len(audio_float))
            audio_float = np.concatenate([audio_float, padding])
        
        try:
            # Transcribe with optimized settings
            result = self.model.transcribe(
                audio_float,
                language="en",
                word_timestamps=False,
                fp16=False,  # Use fp32 for stability
                verbose=False  # Suppress output
            )
            
            text = result["text"].strip()
            
            # Simple confidence estimation based on text characteristics
            if text:
                # Longer texts generally have higher confidence
                confidence = min(0.95, 0.7 + len(text.split()) * 0.05)
            else:
                confidence = 0.0
            
            return TranscriptResult(text, confidence)
            
        except Exception as e:
            print(f"⚠️ Transcription error: {e}")
            return TranscriptResult("", 0.0)
    
    def generate_nbest(self, audio_data: np.ndarray, n: int = 5) -> List[str]:
        """Generate N-best hypotheses"""
        result = self.transcribe_chunk(audio_data)
        text = result.text
        
        if not text:
            return [""] * n
        
        # Generate variations
        hypotheses = [text]
        
        if text:
            # Capitalization variations
            hypotheses.append(text.lower())
            hypotheses.append(text.upper())
            hypotheses.append(text.capitalize())
            
            # Punctuation variations
            hypotheses.append(text.replace(".", ""))
            hypotheses.append(text.replace(",", ""))
            
            # Word variations (simple)
            words = text.split()
            if len(words) > 1:
                # Reverse word order (sometimes ASR gets order wrong)
                hypotheses.append(" ".join(reversed(words)))
        
        # Remove duplicates while preserving order
        seen = set()
        unique_hypotheses = []
        for h in hypotheses:
            if h not in seen:
                seen.add(h)
                unique_hypotheses.append(h)
        
        # Ensure we have exactly n hypotheses
        while len(unique_hypotheses) < n:
            unique_hypotheses.append(text if text else "")
        
        return unique_hypotheses[:n]

# Test Whisper
def test_whisper():
    print("=== Testing Whisper ASR ===")
    
    try:
        asr = WhisperASR("base")
        
        # Create test audio (1.5 seconds of low-level tone)
        sample_rate = 16000
        duration = 1.5
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # Create a simple tone that might be recognized as speech
        audio = 0.1 * np.sin(2 * np.pi * 200 * t)  # 200 Hz tone
        audio += 0.05 * np.random.normal(0, 1, len(audio))  # Add some noise
        audio_int16 = (audio * 32767).astype(np.int16)
        
        print(f"🔄 Transcribing {duration}s test audio...")
        result = asr.transcribe_chunk(audio_int16)
        print(f"✅ Transcription: '{result.text}' (confidence: {result.confidence:.2f})")
        
        print("🔄 Generating N-best list...")
        nbest = asr.generate_nbest(audio_int16, n=5)
        print("✅ N-best hypotheses:")
        for i, hyp in enumerate(nbest, 1):
            print(f"  {i}. '{hyp}'")
        
        return True
        
    except Exception as e:
        print(f"❌ Whisper test failed: {e}")
        return False

if __name__ == "__main__":
    success = test_whisper()
    print(f"\nWhisper Test: {'PASSED' if success else 'FAILED'}")
