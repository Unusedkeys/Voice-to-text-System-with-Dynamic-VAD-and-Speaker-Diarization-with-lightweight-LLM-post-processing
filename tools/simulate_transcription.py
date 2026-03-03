import time
import numpy as np
import sys
import os
import logging

# Ensure project src is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.whisper_asr import WhisperASR
from src.llm_processor import LLMProcessor
from scipy.io import wavfile

# Ensure logs directory exists and set up logging to file and stdout
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler('logs/simulate_transcription.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('simulate')

AUDIO_PATH = 'harvard.wav'

def main():
    logger.info('Loading Whisper ASR (may take a moment)...')
    asr = WhisperASR('tiny')

    logger.info('Initializing LLM Processor...')
    llm = LLMProcessor()
    # Refresh Ollama availability in case model was pulled after startup
    try:
        llm.check_ollama_availability()
    except Exception:
        pass

    logger.info(f'Loading audio from {AUDIO_PATH}...')
    sr, audio = wavfile.read(AUDIO_PATH)
    logger.info(f'Audio sample rate: {sr} shape: {getattr(audio, "shape", None)}')

    # If stereo, take first channel
    if audio.ndim > 1:
        audio = audio[:,0]

    # Cast to int16 if needed
    if audio.dtype != np.int16:
        # Normalize float audio
        if np.issubdtype(audio.dtype, np.floating):
            audio = (audio * 32767).astype(np.int16)
        else:
            audio = audio.astype(np.int16)

    # Run ASR
    t0 = time.time()
    asr_result = asr.transcribe_chunk(audio, sample_rate=sr)
    t1 = time.time()
    asr_time = t1 - t0

    logger.info('Raw ASR output:')
    logger.info(f"  Text: {asr_result.text}")
    logger.info(f"  Confidence: {asr_result.confidence}")
    logger.info(f"  Time: {asr_time:.2f}s")

    # Run LLM refinement. Prefer Ollama if available; avoid HF model download.
    if getattr(llm, 'ollama_available', False):
        t0 = time.time()
        llm_text = llm._refine_with_ollama(asr_result.text, llm.detect_domain(asr_result.text), context=None)
        t1 = time.time()
        llm_time = t1 - t0
        llm_result = type('R', (), {'text': llm_text, 'confidence': 0.95, 'domain': llm.detect_domain(asr_result.text)})
    else:
        t0 = time.time()
        llm_text = llm._refine_with_rules(asr_result.text, llm.detect_domain(asr_result.text))
        t1 = time.time()
        llm_time = t1 - t0
        llm_result = type('R', (), {'text': llm_text, 'confidence': 0.5, 'domain': llm.detect_domain(asr_result.text)})

    logger.info('LLM refined output:')
    logger.info(f"  Text: {llm_result.text}")
    logger.info(f"  Confidence: {llm_result.confidence}")
    logger.info(f"  Domain: {llm_result.domain}")
    logger.info(f"  Time: {llm_time:.2f}s")

if __name__ == '__main__':
    main()
