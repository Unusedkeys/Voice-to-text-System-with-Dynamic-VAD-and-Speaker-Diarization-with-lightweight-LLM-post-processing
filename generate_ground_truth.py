#!/usr/bin/env python3
"""Generate ground_truth.csv for evaluation"""

from pathlib import Path
import csv

# Ground truth text
ground_truth = """Please call Stella.  Ask her to bring these things with her from the store:  Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob.  We also need a small plastic snake and a big toy frog for the kids.  She can scoop these things into three red bags, and we will go meet her Wednesday at the train station."""

# Get list of MP3 files
audio_dir = Path('evaluation/audio_files')
files = sorted([f.name for f in audio_dir.glob('*.mp3')])

# Create CSV
csv_path = Path('evaluation/ground_truth.csv')
with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['file_id', 'ground_truth_text', 'domain', 'audio_duration_ms'])
    
    for fname in files:
        file_id = fname.replace('.mp3', '')
        writer.writerow([file_id, ground_truth, 'general', '5000'])

print(f'✅ Created ground_truth.csv with {len(files)} rows')
print(f'Location: {csv_path}')
