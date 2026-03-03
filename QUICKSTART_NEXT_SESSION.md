# QUICK REFERENCE - Session Handoff

## What We Did Today (Feb 9, 2026)

✅ Created `docs/APPENDIX.md` (2000+ lines) - Full technical documentation with all prompts, configs, failure modes, and statistical methods
✅ Generated architecture diagrams in 4 formats (PNG, SVG, DOT, Mermaid) - `docs/figures/`
✅ Fixed UTF-8 encoding issues on Windows
✅ Verified all components working

## NEXT: 200-File Evaluation Dataset

### What You Need to Do
1. **Prepare 200 audio files** → `evaluation/audio_files/`
2. **Create ground_truth.csv** with columns: `file_id, ground_truth_text, domain, duration_ms`
3. **Write `scripts/run_evaluation.py`** (pseudocode in SESSION_SUMMARY.md)
4. **Run it** → generates `evaluation/results/metrics.csv` (200 rows)
5. **Create graphs** → 5 visualizations (WER, latency, domain, confidence, improvement)
6. **Analyze** → Statistical significance testing

### Expected Timeline
- Dataset prep: 30 min
- Script writing: 30 min  
- Evaluation run: 2-4 hours
- Graph generation: 30 min
- Analysis: 30-60 min
- **Total: ~5-6 hours**

### Expected Results
- **WER raw:** ~12% (baseline)
- **WER refined:** ~5-8% (with LLM)
- **Improvement:** 3-5% points
- **Total latency:** 8-13 seconds per chunk

## Files & Commands

### Key Files (Don't Delete)
```
src/                       → All system code
scripts/                   → Evaluation + viz scripts
docs/APPENDIX.md          → Full technical doc (NEW)
docs/SESSION_SUMMARY.md   → This session's work (NEW)
docs/figures/             → Architecture diagrams (NEW)
voice_agent_env/          → Virtual environment
requirements.txt          → Dependencies
```

### Start Next Session
```powershell
# 1. Activate env
cd c:\Users\Aryaman\voice_agent_project
.\voice_agent_env\Scripts\Activate.ps1

# 2. Start Ollama (in separate terminal)
ollama serve

# 3. Test system
$env:PYTHONPATH='src'
$env:PYTHONUTF8='1'
python test_all_components.py

# 4. Once you write run_evaluation.py:
python scripts/run_evaluation.py \
    --audio_dir evaluation/audio_files \
    --ground_truth evaluation/ground_truth.csv \
    --output_dir evaluation/results
```

## Critical Configuration Values
```
VAD: max_chunk_ms=4000, energy_threshold=0.005, min_speech_ms=300
ASR: Model=tiny, Latency=2-5s/chunk
LLM: Primary=Ollama/tinyllama, Fallback=HF/flan-t5, Latency=6-8s/chunk
Prompt: "You are a transcription corrector. Fix any errors..."
```

## Expected Output Files (After Evaluation)
```
evaluation/results/
├── metrics.csv              → 200 rows (file, wer_raw, wer_refined, latency, domain, etc.)
├── summary_stats.json       → Overall statistics
├── evaluation_log.txt       → Full transcript log
├── figures/
│   ├── wer_improvement.png
│   ├── latency_distribution.png
│   ├── domain_performance.png
│   ├── confidence_vs_wer.png
│   └── improvement_histogram.png
```

## Metrics Columns in results CSV
```
file_id, ground_truth, raw_text, refined_text,
wer_raw, wer_refined, confidence, domain,
asr_latency_ms, llm_latency_ms, total_latency_ms,
audio_duration_ms
```

## If Things Break
| Issue | Solution |
|-------|----------|
| UnicodeEncodeError | Set `$env:PYTHONUTF8='1'` |
| Ollama connection refused | Run `ollama serve` first |
| Whisper model not found | First run auto-downloads (~1-2 GB) |
| Out of memory | Reduce batch size or chunk size |
| File not found | Check paths are absolute or relative to project root |

## For Reference in Next Session
- **Full session work:** `docs/SESSION_SUMMARY.md` (detailed workflow)
- **Technical details:** `docs/APPENDIX.md` (all configs, prompts, methods)
- **Architecture:** `docs/figures/architecture.png` (visual reference)

---
**Everything documented. You're ready to start the 200-file evaluation next session!**
