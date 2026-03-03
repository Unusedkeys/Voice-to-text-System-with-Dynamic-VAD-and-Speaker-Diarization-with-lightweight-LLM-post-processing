 
import numpy as np
from typing import List
from dataclasses import dataclass
from enum import Enum

class ChunkerState(Enum):
    SILENCE = "silence"
    SPEECH = "speech"
    BUFFERING = "buffering"

@dataclass
class ChunkConfig:
    sample_rate: int = 16000
    frame_ms: int = 50  # Larger frames for stability
    min_speech_ms: int = 300
    min_silence_ms: int = 200
    max_chunk_ms: int = 4000
    overlap_ms: int = 100
    # Energy threshold for simple VAD
    energy_threshold: float = 0.005  # Adjusted for better detection

@dataclass
class AudioChunk:
    start_ms: int
    end_ms: int
    audio_data: np.ndarray

class SimpleVADChunker:
    """Energy-based VAD chunker (Windows compatible)"""
    
    def __init__(self, config: ChunkConfig):
        self.config = config
        self.frame_samples = int(config.sample_rate * config.frame_ms / 1000)
        self.reset()
        
    def reset(self):
        """Reset chunker state"""
        self.state = ChunkerState.SILENCE
        self.current_chunk_start = 0
        self.speech_frames = 0
        self.silence_frames = 0
        self.total_frames = 0
        self.chunk_start_sample = 0
        self.current_chunk_samples = []
        
    def process_audio_buffer(self, audio_buffer: np.ndarray) -> List[AudioChunk]:
        """Process audio buffer and return completed chunks"""
        chunks = []
        
        # Process in frame-sized chunks
        for i in range(0, len(audio_buffer) - self.frame_samples, self.frame_samples):
            frame = audio_buffer[i:i + self.frame_samples]
            
            is_speech = self._is_speech_frame(frame)
            chunk = self._update_state(frame, is_speech, i)
            if chunk:
                chunks.append(chunk)
        
        return chunks
    
    def _is_speech_frame(self, frame: np.ndarray) -> bool:
        """Energy-based voice activity detection"""
        if len(frame) == 0:
            return False
        
        # Normalize to [-1, 1] if needed
        if frame.dtype == np.int16:
            frame_float = frame.astype(np.float32) / 32768.0
        else:
            frame_float = frame.astype(np.float32)
        
        # Calculate RMS energy
        energy = np.sqrt(np.mean(frame_float ** 2))
        
        # Additional checks for speech-like characteristics
        # Check for variation (speech has more variation than pure noise)
        variation = np.std(frame_float)
        
        return energy > self.config.energy_threshold and variation > 0.001
    
    def _update_state(self, frame: np.ndarray, is_speech: bool, frame_start_sample: int) -> AudioChunk:
        """Update chunker state and return chunk if ready"""
        current_time_ms = self.total_frames * self.config.frame_ms
        self.total_frames += 1
        
        if self.state == ChunkerState.SILENCE:
            if is_speech:
                self._start_speech_chunk(current_time_ms, frame_start_sample)
                self.current_chunk_samples.extend(frame)
                self.speech_frames = 1
                self.state = ChunkerState.SPEECH
            
        elif self.state == ChunkerState.SPEECH:
            self.current_chunk_samples.extend(frame)
            if is_speech:
                self.speech_frames += 1
                # Check max chunk duration
                if self._chunk_duration_ms() >= self.config.max_chunk_ms:
                    return self._finalize_chunk(current_time_ms)
            else:
                self.silence_frames = 1
                self.state = ChunkerState.BUFFERING
                
        elif self.state == ChunkerState.BUFFERING:
            self.current_chunk_samples.extend(frame)
            if is_speech:
                # Continue speech
                self.speech_frames += self.silence_frames + 1
                self.silence_frames = 0
                self.state = ChunkerState.SPEECH
            else:
                self.silence_frames += 1
                # Check if we have enough silence to end chunk
                if self.silence_frames * self.config.frame_ms >= self.config.min_silence_ms:
                    if self._chunk_duration_ms() >= self.config.min_speech_ms:
                        return self._finalize_chunk(current_time_ms)
                    else:
                        # Too short, reset to silence
                        self._reset_to_silence()
        
        return None
    
    def _start_speech_chunk(self, start_time_ms: int, start_sample: int):
        """Initialize new speech chunk"""
        self.current_chunk_start = start_time_ms
        self.chunk_start_sample = start_sample
        self.speech_frames = 0
        self.silence_frames = 0
        self.current_chunk_samples = []
    
    def _chunk_duration_ms(self) -> int:
        """Calculate current chunk duration"""
        return (self.speech_frames + self.silence_frames) * self.config.frame_ms
    
    def _finalize_chunk(self, end_time_ms: int) -> AudioChunk:
        """Create final chunk"""
        chunk_audio = np.array(self.current_chunk_samples, dtype=np.int16)
        
        chunk = AudioChunk(
            start_ms=self.current_chunk_start,
            end_ms=end_time_ms,
            audio_data=chunk_audio
        )
        
        # Reset for next chunk
        self._reset_to_silence()
        return chunk
    
    def _reset_to_silence(self):
        """Reset to silence state"""
        self.state = ChunkerState.SILENCE
        self.speech_frames = 0
        self.silence_frames = 0
        self.current_chunk_samples = []

# Test the chunker
def test_simple_vad_chunker():
    print("=== Testing Simple VAD Chunker ===")
    
    config = ChunkConfig()
    chunker = SimpleVADChunker(config)
    
    # Generate test audio with speech patterns
    sample_rate = 16000
    duration = 6  # 6 seconds
    
    print(f"Generating {duration}s test audio...")
    
    # Create realistic test audio
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = np.random.normal(0, 0.001, len(t)).astype(np.float32)  # Background noise
    
    # Add "speech" sections with varying energy
    # Speech section 1: 1.0 - 2.5 seconds
    start1, end1 = int(1.0 * sample_rate), int(2.5 * sample_rate)
    speech1 = 0.1 * np.sin(2 * np.pi * 440 * t[start1:end1])  # 440 Hz tone
    speech1 += 0.05 * np.random.normal(0, 1, len(speech1))  # Add variation
    audio[start1:end1] += speech1
    
    # Silence gap: 2.5 - 3.2 seconds (just noise)
    
    # Speech section 2: 3.2 - 4.8 seconds  
    start2, end2 = int(3.2 * sample_rate), int(4.8 * sample_rate)
    speech2 = 0.08 * np.sin(2 * np.pi * 880 * t[start2:end2])  # 880 Hz tone
    speech2 += 0.04 * np.random.normal(0, 1, len(speech2))
    audio[start2:end2] += speech2
    
    # Convert to int16
    audio_int16 = (audio * 32767).astype(np.int16)
    
    print(f"Processing audio buffer...")
    chunks = chunker.process_audio_buffer(audio_int16)
    
    print(f"✅ Generated {len(chunks)} chunks from {duration}s audio")
    print("\nChunk Details:")
    for i, chunk in enumerate(chunks):
        duration_s = len(chunk.audio_data) / sample_rate
        energy = np.sqrt(np.mean((chunk.audio_data.astype(np.float32) / 32768.0) ** 2))
        print(f"  Chunk {i+1}: {chunk.start_ms:4d}-{chunk.end_ms:4d}ms ({duration_s:.2f}s) Energy: {energy:.4f}")
    
    if len(chunks) >= 2:
        print("✅ SUCCESS: Chunker successfully detected multiple speech segments!")
    elif len(chunks) == 1:
        print("⚠️ OK: Detected 1 chunk - may need threshold adjustment")
    else:
        print("❌ ISSUE: No chunks detected - check energy threshold")
    
    return len(chunks) > 0

if __name__ == "__main__":
    success = test_simple_vad_chunker()
    print(f"\nVAD Chunker Test: {'PASSED' if success else 'FAILED'}")
