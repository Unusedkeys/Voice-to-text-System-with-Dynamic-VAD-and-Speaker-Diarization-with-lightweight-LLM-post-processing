#!/usr/bin/env python3
"""
run_200_file_evaluation.py - TEMPLATE FOR NEXT SESSION

Complete evaluation script template for 200-file dataset.
Ready to run after you prepare the dataset.

Usage:
    python scripts/run_200_file_evaluation.py \
        --audio_dir evaluation/audio_files \
        --ground_truth evaluation/ground_truth.csv \
        --output_dir evaluation/results \
        --batch_size 10

Prerequisites:
    1. Place 200 audio files in evaluation/audio_files/
    2. Create evaluation/ground_truth.csv with columns:
       file_id, ground_truth_text, domain, audio_duration_ms
    3. Create evaluation/results/ directory
    4. Start Ollama: ollama serve
    5. Set PYTHONPATH: export PYTHONPATH=src (or via env var)
"""

import os
import sys
import json
import csv
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def setup_logging(log_file: str):
    """Configure logging to file and console."""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO)
    
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Compute Word Error Rate using Levenshtein distance.
    WER = (S + D + I) / N where S=subs, D=dels, I=ins, N=ref_len
    """
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    
    if len(ref_tokens) == 0:
        return 0.0 if len(hyp_tokens) == 0 else 100.0
    
    # Dynamic programming for Levenshtein distance
    d = {}
    for i in range(len(ref_tokens) + 1):
        d[i, 0] = i
    for j in range(len(hyp_tokens) + 1):
        d[0, j] = j
    
    for i in range(1, len(ref_tokens) + 1):
        for j in range(1, len(hyp_tokens) + 1):
            cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
            d[i, j] = min(
                d[i - 1, j] + 1,
                d[i, j - 1] + 1,
                d[i - 1, j - 1] + cost
            )
    
    wer = (d[len(ref_tokens), len(hyp_tokens)] / len(ref_tokens)) * 100.0
    return wer


def load_ground_truth(ground_truth_csv: str) -> Dict:
    """Load ground truth from CSV."""
    ground_truth = {}
    try:
        df = pd.read_csv(ground_truth_csv)
        for _, row in df.iterrows():
            file_id = row['file_id']
            ground_truth[file_id] = {
                'text': row['ground_truth_text'],
                'domain': row.get('domain', 'general'),
                'duration_ms': row.get('audio_duration_ms', 0)
            }
        return ground_truth
    except Exception as e:
        print(f"Error loading ground truth: {e}")
        return {}


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate Voice Agent on 200-file dataset'
    )
    parser.add_argument(
        '--audio_dir',
        type=str,
        required=True,
        help='Directory containing audio files (.wav)'
    )
    parser.add_argument(
        '--ground_truth',
        type=str,
        required=True,
        help='CSV file with ground truth'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='evaluation/results',
        help='Output directory'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=10,
        help='Save results every N files'
    )
    
    args = parser.parse_args()
    
    # Setup
    os.makedirs(args.output_dir, exist_ok=True)
    log_file = os.path.join(args.output_dir, 'evaluation.log')
    logger = setup_logging(log_file)
    
    logger.info("="*60)
    logger.info(f"Voice Agent 200-File Evaluation: {datetime.now()}")
    logger.info("="*60)
    
    # Load ground truth
    ground_truth = load_ground_truth(args.ground_truth)
    logger.info(f"Loaded ground truth for {len(ground_truth)} files")
    
    # TODO: Import and initialize system components
    # Uncomment when ready:
    # from simple_vad_chunker import VADChunker, ChunkConfig
    # from whisper_asr import WhisperASR
    # from llm_processor import LLMProcessor
    #
    # vad_chunker = VADChunker(ChunkConfig())
    # asr_system = WhisperASR(model='tiny')
    # llm_processor = LLMProcessor()
    
    # Get audio files
    audio_files = sorted(Path(args.audio_dir).glob('*.wav'))
    logger.info(f"Found {len(audio_files)} audio files")
    
    # Evaluation loop
    all_results = []
    errors = []
    
    for idx, audio_path in enumerate(audio_files, 1):
        file_id = audio_path.stem
        logger.info(f"\n[{idx}/{len(audio_files)}] Processing {file_id}...")
        
        result = {
            'file_id': file_id,
            'status': 'pending',  # TODO: Set to 'success' or 'failed' after processing
            'ground_truth': ground_truth.get(file_id, {}).get('text', ''),
            'raw_text': '',
            'refined_text': '',
            'wer_raw': None,
            'wer_refined': None,
            'confidence': None,
            'domain': 'general',
            'asr_latency_ms': None,
            'llm_latency_ms': None,
            'total_latency_ms': None,
            'audio_duration_ms': 0,
            'num_chunks': 0,
        }
        
        # TODO: Run full pipeline here
        # 1. Load audio
        # 2. VAD chunk
        # 3. Run ASR on each chunk
        # 4. Run LLM refinement
        # 5. Compute WER
        # 6. Store metrics
        
        all_results.append(result)
        
        # Save intermediate results
        if idx % args.batch_size == 0:
            df = pd.DataFrame(all_results)
            df.to_csv(os.path.join(args.output_dir, 'metrics.csv'), index=False)
            logger.info(f"Saved intermediate results ({idx}/{len(audio_files)})")
    
    # Compute summary
    logger.info("\n" + "="*60)
    logger.info("Computing Summary Statistics...")
    logger.info("="*60)
    
    results_df = pd.DataFrame(all_results)
    successful = results_df[results_df['status'] == 'success']
    
    summary = {
        'total_files': len(all_results),
        'successful': len(successful),
        'failed': len(errors),
        'mean_wer_raw': float(successful['wer_raw'].mean()) if len(successful) > 0 else None,
        'mean_wer_refined': float(successful['wer_refined'].mean()) if len(successful) > 0 else None,
        'mean_improvement': None,  # Will be computed after WER available
        'mean_confidence': float(successful['confidence'].mean()) if len(successful) > 0 else None,
        'mean_latency_ms': float(successful['total_latency_ms'].mean()) if len(successful) > 0 else None,
        'p95_latency_ms': float(successful['total_latency_ms'].quantile(0.95)) if len(successful) > 0 else None,
    }
    
    # Save results
    results_df.to_csv(os.path.join(args.output_dir, 'metrics.csv'), index=False)
    logger.info("✓ Saved: metrics.csv")
    
    with open(os.path.join(args.output_dir, 'summary_stats.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    logger.info("✓ Saved: summary_stats.json")
    
    if errors:
        errors_df = pd.DataFrame(errors)
        errors_df.to_csv(os.path.join(args.output_dir, 'error_analysis.csv'), index=False)
        logger.info(f"✓ Saved: error_analysis.csv ({len(errors)} errors)")
    
    logger.info("\n" + "="*60)
    logger.info("EVALUATION COMPLETE")
    logger.info("="*60)
    logger.info(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
