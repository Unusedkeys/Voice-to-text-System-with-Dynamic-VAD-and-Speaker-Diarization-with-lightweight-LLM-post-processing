#!/usr/bin/env python3
"""
run_evaluation.py

Evaluate the Voice Agent system against a dataset of audio files.
Computes WER, latencies, and all metrics for statistical analysis.

Usage:
    python scripts/run_evaluation.py \
        --audio_dir evaluation/audio_files \
        --ground_truth evaluation/ground_truth.csv \
        --output_dir evaluation/results

Output:
    - results/metrics.csv (152 rows, all metrics per file)
    - results/summary_stats.json (aggregated statistics)
"""

import os
import sys
import json
import csv
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

# For audio loading
try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    
try:
    from pydub import AudioSegment
    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False

# For WER/CER computation
try:
    from jiwer import wer, cer
    HAS_JIWER = True
except ImportError:
    HAS_JIWER = False

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Import system components (after path setup)
try:
    from simple_vad_chunker import SimpleVADChunker, ChunkConfig
    from whisper_asr import WhisperASR
    from llm_processor import LLMProcessor
    from metrics import Metrics
except ImportError as e:
    print(f"Error importing system components: {e}")
    print("Make sure PYTHONPATH includes 'src' directory")
    sys.exit(1)


@dataclass
class EvaluationResult:
    """Result of evaluating a single audio file."""
    file: str
    file_id: str
    asr_text: str
    refined_text: str
    reference_text: str
    asr_time_ms: float
    llm_time_ms: float
    confidence: float
    domain: str
    model_used: str
    wer_raw: Optional[float] = None
    wer_refined: Optional[float] = None
    improvement_pct: Optional[float] = None


class VoiceAgentEvaluator:
    """Evaluate Voice Agent on audio files."""

    def __init__(self, whisper_model: str = "tiny", use_ollama: bool = True):
        self.asr = WhisperASR(whisper_model)
        self.llm = LLMProcessor(use_ollama=use_ollama)
        self.results: List[EvaluationResult] = []
        
        if not HAS_LIBROSA:
            print("⚠️  librosa not installed - MP3 support may be limited")

    def load_audio(self, audio_path: str, sr: int = 16000) -> tuple:
        """Load audio file (MP3 or WAV) and resample to 16kHz."""
        audio_path = Path(audio_path)
        
        try:
            if audio_path.suffix.lower() == '.mp3':
                # Try librosa first (best for MP3)
                if HAS_LIBROSA:
                    y, sr_orig = librosa.load(str(audio_path), sr=sr, mono=True)
                    audio = (y * 32767).astype(np.int16)
                    return audio, sr
                # Fallback to pydub
                elif HAS_PYDUB:
                    sound = AudioSegment.from_mp3(str(audio_path))
                    audio_array = np.array(sound.get_array_of_samples())
                    if sound.channels == 2:
                        audio_array = audio_array.reshape((-1, 2))
                        audio_array = audio_array.mean(axis=1).astype(np.int16)
                    return audio_array, sound.frame_rate
                else:
                    print(f"❌ Cannot load MP3: librosa and pydub not available")
                    return None, None
            else:
                # WAV file - use scipy
                from scipy.io import wavfile
                sr_orig, audio = wavfile.read(str(audio_path))
                
                # Convert to mono if needed
                if audio.ndim > 1:
                    audio = audio[:, 0]
                
                # Resample if needed
                if sr_orig != sr and HAS_LIBROSA:
                    audio_float = audio.astype(np.float32) / 32768.0
                    audio_float = librosa.resample(audio_float, orig_sr=sr_orig, target_sr=sr)
                    audio = (audio_float * 32767).astype(np.int16)
                    sr_orig = sr
                
                return audio, sr_orig
                
        except Exception as e:
            print(f"❌ Error loading {audio_path}: {e}")
            return None, None

    def process_audio_file(
        self,
        audio_path: str,
        file_id: str,
        reference_text: str,
    ) -> Optional[EvaluationResult]:
        """
        Process an audio file through ASR + LLM pipeline.
        
        Args:
            audio_path: path to audio file (MP3 or WAV)
            file_id: identifier for the file
            reference_text: ground-truth transcription for WER computation
            
        Returns:
            EvaluationResult or None if processing failed
        """
        print(f"Processing {file_id}...", end=" ")
        
        # Load audio
        audio, sample_rate = self.load_audio(audio_path)
        if audio is None:
            print(f"❌ Failed to load audio")
            return None

        try:
            # ASR with timing
            t0 = time.time()
            asr_result = self.asr.transcribe_chunk(audio, sample_rate=sample_rate)
            asr_time = (time.time() - t0) * 1000.0

            # LLM refinement with timing
            domain = self.llm.detect_domain(asr_result.text)
            t0 = time.time()
            refined_text = self.llm._refine_with_ollama(asr_result.text, domain) \
                if getattr(self.llm, 'ollama_available', False) \
                else self.llm._refine_with_rules(asr_result.text, domain)
            llm_time = (time.time() - t0) * 1000.0
            model_used = "ollama_tinyllama" if getattr(self.llm, 'ollama_available', False) else "rules"

            # Compute WER if reference available
            wer_raw = None
            wer_refined = None
            improvement_pct = None
            
            if reference_text and HAS_JIWER:
                try:
                    wer_raw = wer(reference_text, asr_result.text) * 100
                    wer_refined = wer(reference_text, refined_text) * 100
                    improvement_pct = ((wer_raw - wer_refined) / wer_raw * 100) if wer_raw > 0 else 0
                except Exception as e:
                    print(f"⚠️  WER computation failed: {e}")

            result = EvaluationResult(
                file=Path(audio_path).name,
                file_id=file_id,
                asr_text=asr_result.text,
                refined_text=refined_text,
                reference_text=reference_text,
                asr_time_ms=asr_time,
                llm_time_ms=llm_time,
                confidence=asr_result.confidence,
                domain=domain,
                model_used=model_used,
                wer_raw=wer_raw,
                wer_refined=wer_refined,
                improvement_pct=improvement_pct,
            )
            
            status = "✅" if wer_raw is not None else "⚠️ "
            print(f"{status} ASR={asr_time:.0f}ms, LLM={llm_time:.0f}ms, WER={wer_raw:.1f}% → {wer_refined:.1f}%")
            
            self.results.append(result)
            return result

        except Exception as e:
            print(f"❌ Error processing: {e}")
            return None

    def save_results_csv(self, output_path: str):
        """Save results to CSV."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'file', 'file_id', 'asr_text', 'refined_text', 'reference_text',
                'asr_time_ms', 'llm_time_ms', 'confidence', 'domain', 'model_used',
                'wer_raw', 'wer_refined', 'improvement_pct'
            ])
            writer.writeheader()
            for result in self.results:
                writer.writerow(asdict(result))
        
        print(f"\n✅ Results saved to {output_path}")

    def save_summary_stats(self, output_path: str):
        """Compute and save summary statistics."""
        if not self.results:
            print("No results to summarize.")
            return

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        asr_times = [r.asr_time_ms for r in self.results]
        llm_times = [r.llm_time_ms for r in self.results]
        total_times = [r.asr_time_ms + r.llm_time_ms for r in self.results]
        confidences = [r.confidence for r in self.results]
        wers_raw = [r.wer_raw for r in self.results if r.wer_raw is not None]
        wers_refined = [r.wer_refined for r in self.results if r.wer_refined is not None]
        improvements = [r.improvement_pct for r in self.results if r.improvement_pct is not None]

        summary = {
            'total_files': len(self.results),
            'timestamp': datetime.now().isoformat(),
            'asr_latency_ms': {
                'mean': float(np.mean(asr_times)),
                'std': float(np.std(asr_times)),
                'min': float(np.min(asr_times)),
                'max': float(np.max(asr_times)),
                'p95': float(np.percentile(asr_times, 95)),
            },
            'llm_latency_ms': {
                'mean': float(np.mean(llm_times)),
                'std': float(np.std(llm_times)),
                'min': float(np.min(llm_times)),
                'max': float(np.max(llm_times)),
                'p95': float(np.percentile(llm_times, 95)),
            },
            'total_latency_ms': {
                'mean': float(np.mean(total_times)),
                'std': float(np.std(total_times)),
                'min': float(np.min(total_times)),
                'max': float(np.max(total_times)),
                'p95': float(np.percentile(total_times, 95)),
            },
            'avg_confidence': float(np.mean(confidences)),
            'confidence_std': float(np.std(confidences)),
        }

        if wers_raw:
            summary['wer_raw'] = {
                'mean': float(np.mean(wers_raw)),
                'std': float(np.std(wers_raw)),
                'min': float(np.min(wers_raw)),
                'max': float(np.max(wers_raw)),
            }
        if wers_refined:
            summary['wer_refined'] = {
                'mean': float(np.mean(wers_refined)),
                'std': float(np.std(wers_refined)),
                'min': float(np.min(wers_refined)),
                'max': float(np.max(wers_refined)),
            }
        if improvements:
            summary['improvement_pct'] = {
                'mean': float(np.mean(improvements)),
                'std': float(np.std(improvements)),
                'min': float(np.min(improvements)),
                'max': float(np.max(improvements)),
            }

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"✅ Summary stats saved to {output_path}")
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        print(f"Total files: {summary['total_files']}")
        print(f"ASR latency: {summary['asr_latency_ms']['mean']:.0f}±{summary['asr_latency_ms']['std']:.0f}ms (p95: {summary['asr_latency_ms']['p95']:.0f}ms)")
        print(f"LLM latency: {summary['llm_latency_ms']['mean']:.0f}±{summary['llm_latency_ms']['std']:.0f}ms (p95: {summary['llm_latency_ms']['p95']:.0f}ms)")
        if 'wer_raw' in summary and 'wer_refined' in summary:
            print(f"WER raw: {summary['wer_raw']['mean']:.1f}% ± {summary['wer_raw']['std']:.1f}%")
            print(f"WER refined: {summary['wer_refined']['mean']:.1f}% ± {summary['wer_refined']['std']:.1f}%")
            print(f"Improvement: {summary['improvement_pct']['mean']:.1f}% ± {summary['improvement_pct']['std']:.1f}%")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description='Evaluate Voice Agent on audio files.')
    parser.add_argument('--audio_dir', type=str, default='evaluation/audio_files',
                        help='Directory containing audio files to evaluate.')
    parser.add_argument('--ground_truth', type=str, default='evaluation/ground_truth.csv',
                        help='CSV file with ground truth transcriptions.')
    parser.add_argument('--output_dir', type=str, default='evaluation/results',
                        help='Output directory for results.')
    parser.add_argument('--use_ollama', action='store_true', default=True,
                        help='Use Ollama for LLM refinement (default: True).')
    
    args = parser.parse_args()

    # Load ground truth
    ground_truth_df = pd.read_csv(args.ground_truth)
    print(f"✅ Loaded ground truth for {len(ground_truth_df)} files")

    # Create evaluator
    evaluator = VoiceAgentEvaluator(whisper_model="tiny", use_ollama=args.use_ollama)

    # Process all files
    audio_dir = Path(args.audio_dir)
    
    processed = 0
    for idx, (_, row) in enumerate(ground_truth_df.iterrows(), 1):
        file_id = row['file_id']
        
        # Try both .mp3 and .wav
        audio_path_mp3 = audio_dir / f"{file_id}.mp3"
        audio_path_wav = audio_dir / f"{file_id}.wav"
        
        if audio_path_mp3.exists():
            audio_path = audio_path_mp3
        elif audio_path_wav.exists():
            audio_path = audio_path_wav
        else:
            print(f"⚠️  {file_id}: File not found (tried .mp3 and .wav)")
            continue
        
        result = evaluator.process_audio_file(
            str(audio_path),
            file_id,
            row['ground_truth_text']
        )
        if result:
            processed += 1
        
        # Progress indicator
        if idx % 10 == 0:
            print(f"  [{idx}/{len(ground_truth_df)}] Progress: {processed} processed")

    # Save results
    output_dir = Path(args.output_dir)
    evaluator.save_results_csv(str(output_dir / 'metrics.csv'))
    evaluator.save_summary_stats(str(output_dir / 'summary_stats.json'))

    print(f"\n✅ Evaluation complete. Processed {processed}/{len(ground_truth_df)} files")


if __name__ == '__main__':
    main()
