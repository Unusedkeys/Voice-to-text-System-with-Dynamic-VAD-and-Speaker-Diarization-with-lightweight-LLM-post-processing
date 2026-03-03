#!/usr/bin/env python3
"""
generate_figures.py

Generate publication-ready figures and tables from evaluation CSV results.

Usage:
    python scripts/generate_figures.py \\
        --results_csv results/evaluation_results.csv \\
        --output_dir results/figures

Outputs:
    - Latency histograms and CDF plots
    - WER/CER comparison charts
    - Correction gain scatter plot
    - Summary statistics table
"""

import argparse
import os
import sys
import csv
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for headless environments


def load_results_csv(csv_path: str) -> List[Dict]:
    """Load evaluation results from CSV."""
    results = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert numeric fields
            row['asr_time_ms'] = float(row['asr_time_ms'])
            row['llm_time_ms'] = float(row['llm_time_ms'])
            row['confidence'] = float(row['confidence'])
            if row['wer']:
                row['wer'] = float(row['wer'])
            if row['cer']:
                row['cer'] = float(row['cer'])
            if row['correction_gain']:
                row['correction_gain'] = float(row['correction_gain'])
            results.append(row)
    return results


def figure_latency_histogram(results: List[Dict], output_dir: str):
    """Generate latency histogram for ASR and LLM."""
    asr_times = [r['asr_time_ms'] for r in results]
    llm_times = [r['llm_time_ms'] for r in results if r['llm_time_ms'] > 0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ASR histogram
    axes[0].hist(asr_times, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Time (ms)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('ASR Latency Distribution')
    axes[0].axvline(np.mean(asr_times), color='red', linestyle='--', label=f'Mean: {np.mean(asr_times):.0f} ms')
    axes[0].legend()

    # LLM histogram
    if llm_times:
        axes[1].hist(llm_times, bins=30, color='orange', edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Time (ms)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('LLM Refinement Latency Distribution')
        axes[1].axvline(np.mean(llm_times), color='red', linestyle='--', label=f'Mean: {np.mean(llm_times):.0f} ms')
        axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latency_histogram.png'), dpi=300, bbox_inches='tight')
    print("  Saved: latency_histogram.png")
    plt.close()


def figure_latency_cdf(results: List[Dict], output_dir: str):
    """Generate CDF (cumulative distribution function) for latencies."""
    asr_times = sorted([r['asr_time_ms'] for r in results])
    llm_times = sorted([r['llm_time_ms'] for r in results if r['llm_time_ms'] > 0])
    total_times = sorted([r['asr_time_ms'] + r['llm_time_ms'] for r in results])

    fig, ax = plt.subplots(figsize=(10, 6))

    if asr_times:
        ax.plot(asr_times, np.linspace(0, 1, len(asr_times)), label='ASR', marker='o', markersize=3)
    if llm_times:
        ax.plot(llm_times, np.linspace(0, 1, len(llm_times)), label='LLM', marker='s', markersize=3)
    ax.plot(total_times, np.linspace(0, 1, len(total_times)), label='Total (ASR + LLM)', marker='^', markersize=3)

    ax.set_xlabel('Latency (ms)')
    ax.set_ylabel('Cumulative Probability')
    ax.set_title('Latency CDF (Cumulative Distribution Function)')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latency_cdf.png'), dpi=300, bbox_inches='tight')
    print("  Saved: latency_cdf.png")
    plt.close()


def figure_wer_cer_comparison(results: List[Dict], output_dir: str):
    """Generate WER/CER comparison bar chart."""
    wers = [r['wer'] for r in results if r['wer'] is not None]
    cers = [r['cer'] for r in results if r['cer'] is not None]

    if not wers and not cers:
        print("  Skipping WER/CER figure: no data available")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    metrics = []
    values = []
    if wers:
        metrics.append('WER')
        values.append(np.mean(wers))
    if cers:
        metrics.append('CER')
        values.append(np.mean(cers))

    bars = ax.bar(metrics, values, color=['steelblue', 'orange'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Error Rate (%)')
    ax.set_title('Mean WER and CER (Lower is Better)')
    ax.set_ylim(0, max(values) * 1.2 if values else 10)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'wer_cer_comparison.png'), dpi=300, bbox_inches='tight')
    print("  Saved: wer_cer_comparison.png")
    plt.close()


def figure_correction_gain_scatter(results: List[Dict], output_dir: str):
    """Generate scatter plot of correction gain (WER reduction) vs. confidence."""
    gains = [(r['correction_gain'], r['confidence']) for r in results if r['correction_gain'] is not None]

    if not gains:
        print("  Skipping correction gain figure: no data available")
        return

    gains_list, confidences = zip(*gains)

    fig, ax = plt.subplots(figsize=(10, 6))

    scatter = ax.scatter(confidences, gains_list, alpha=0.6, s=50, c=gains_list, cmap='RdYlGn', edgecolor='black')
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, label='No change')
    ax.set_xlabel('ASR Confidence')
    ax.set_ylabel('WER Reduction % (positive = improvement)')
    ax.set_title('LLM Correction Gain vs. ASR Confidence')
    ax.grid(True, alpha=0.3)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Correction Gain (%)')
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correction_gain_scatter.png'), dpi=300, bbox_inches='tight')
    print("  Saved: correction_gain_scatter.png")
    plt.close()


def figure_latency_by_domain(results: List[Dict], output_dir: str):
    """Generate latency breakdown by domain."""
    domains = set(r['domain'] for r in results)
    domain_latencies = {domain: [] for domain in domains}

    for r in results:
        domain_latencies[r['domain']].append(r['asr_time_ms'] + r['llm_time_ms'])

    fig, ax = plt.subplots(figsize=(10, 6))

    domain_names = sorted(domains)
    means = [np.mean(domain_latencies[d]) for d in domain_names]
    stds = [np.std(domain_latencies[d]) for d in domain_names]

    ax.bar(domain_names, means, yerr=stds, capsize=5, alpha=0.7, color='steelblue', edgecolor='black')
    ax.set_ylabel('Mean Latency (ms)')
    ax.set_title('Total Latency by Domain')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'latency_by_domain.png'), dpi=300, bbox_inches='tight')
    print("  Saved: latency_by_domain.png")
    plt.close()


def table_summary_stats(results: List[Dict], output_dir: str):
    """Generate summary statistics table as text and LaTeX."""
    summary = {
        'Total Chunks': len(results),
        'ASR Latency Mean (ms)': np.mean([r['asr_time_ms'] for r in results]),
        'ASR Latency Std (ms)': np.std([r['asr_time_ms'] for r in results]),
        'ASR Latency p95 (ms)': np.percentile([r['asr_time_ms'] for r in results], 95),
        'LLM Latency Mean (ms)': np.mean([r['llm_time_ms'] for r in results]),
        'LLM Latency Std (ms)': np.std([r['llm_time_ms'] for r in results]),
        'LLM Latency p95 (ms)': np.percentile([r['llm_time_ms'] for r in results], 95),
        'Total Latency Mean (ms)': np.mean([r['asr_time_ms'] + r['llm_time_ms'] for r in results]),
        'Total Latency p95 (ms)': np.percentile([r['asr_time_ms'] + r['llm_time_ms'] for r in results], 95),
        'Mean Confidence': np.mean([r['confidence'] for r in results]),
    }

    wers = [r['wer'] for r in results if r['wer'] is not None]
    if wers:
        summary['WER Mean (%)'] = np.mean(wers)
        summary['WER Std (%)'] = np.std(wers)

    cers = [r['cer'] for r in results if r['cer'] is not None]
    if cers:
        summary['CER Mean (%)'] = np.mean(cers)
        summary['CER Std (%)'] = np.std(cers)

    # Write as text
    text_file = os.path.join(output_dir, 'summary_stats.txt')
    with open(text_file, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("EVALUATION SUMMARY STATISTICS\n")
        f.write("=" * 60 + "\n\n")
        for key, value in summary.items():
            if isinstance(value, float):
                f.write(f"{key:.<45} {value:>10.2f}\n")
            else:
                f.write(f"{key:.<45} {value:>10}\n")
    print(f"  Saved: summary_stats.txt")

    # Write as LaTeX table
    latex_file = os.path.join(output_dir, 'summary_stats_table.tex')
    with open(latex_file, 'w') as f:
        f.write(r"\begin{table}[h]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\begin{tabular}{lr}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Metric} & \textbf{Value} \\" + "\n")
        f.write(r"\hline" + "\n")
        for key, value in summary.items():
            if isinstance(value, float):
                f.write(f"{key} & {value:.2f} \\\\\n")
            else:
                f.write(f"{key} & {value} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\caption{Evaluation Summary Statistics}" + "\n")
        f.write(r"\label{tab:eval_summary}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  Saved: summary_stats_table.tex")


def main():
    parser = argparse.ArgumentParser(description='Generate figures from evaluation results.')
    parser.add_argument('--results_csv', type=str, required=True,
                        help='Path to evaluation results CSV file.')
    parser.add_argument('--output_dir', type=str, default='results/figures',
                        help='Output directory for figures and tables.')

    args = parser.parse_args()

    if not os.path.exists(args.results_csv):
        print(f"Error: results CSV not found: {args.results_csv}")
        return

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load results
    print(f"Loading results from {args.results_csv}...")
    results = load_results_csv(args.results_csv)
    print(f"  Loaded {len(results)} records.")

    # Generate figures
    print(f"\nGenerating figures in {args.output_dir}...")
    figure_latency_histogram(results, args.output_dir)
    figure_latency_cdf(results, args.output_dir)
    figure_wer_cer_comparison(results, args.output_dir)
    figure_correction_gain_scatter(results, args.output_dir)
    figure_latency_by_domain(results, args.output_dir)
    table_summary_stats(results, args.output_dir)

    print(f"\nDone! Figures and tables saved to {args.output_dir}")


if __name__ == '__main__':
    main()
