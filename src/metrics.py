import threading
import time
from collections import deque


class Metrics:
    def __init__(self, history_size: int = 50):
        self.lock = threading.Lock()
        # ASR metrics
        self.chunks_processed = 0
        self.total_asr_time = 0.0
        self.avg_asr_time = 0.0
        self.avg_confidence = 0.0
        # LLM metrics
        self.llm_calls = 0
        self.total_llm_time = 0.0
        self.last_model = None
        # Domain
        self.current_domain = "general"

        # Recent per-chunk history (circular buffer)
        self._history = deque(maxlen=history_size)
        self._next_chunk_id = 1

    def record_asr(self, duration: float, confidence: float):
        """Record ASR timing and create a new chunk history entry.

        Returns the chunk id assigned.
        """
        with self.lock:
            chunk_id = self._next_chunk_id
            self._next_chunk_id += 1

            entry = {
                "id": chunk_id,
                "timestamp": time.time(),
                "asr_time": float(duration),
                "llm_time": None,
                "confidence": float(confidence),
                "model": None,
                "domain": self.current_domain,
            }
            self._history.append(entry)

            # update aggregates
            self.chunks_processed += 1
            self.total_asr_time += duration
            self.avg_asr_time = self.total_asr_time / self.chunks_processed
            self.avg_confidence = ((self.avg_confidence * (self.chunks_processed - 1)) + confidence) / self.chunks_processed

            return chunk_id

    def record_llm(self, duration: float, model: str = None, domain: str = None):
        """Record LLM timing and attach it to the most recent chunk if applicable."""
        with self.lock:
            self.llm_calls += 1
            self.total_llm_time += duration
            if model:
                self.last_model = model
            if domain:
                self.current_domain = domain

            # Attach to most recent history entry that doesn't have llm_time yet
            for entry in reversed(self._history):
                if entry.get("llm_time") is None:
                    entry["llm_time"] = float(duration)
                    if model:
                        entry["model"] = model
                    if domain:
                        entry["domain"] = domain
                    break

    def get_snapshot(self):
        with self.lock:
            snapshot = {
                "chunks_processed": self.chunks_processed,
                "avg_asr_time": round(self.avg_asr_time, 3),
                "avg_confidence": round(self.avg_confidence, 3),
                "llm_calls": self.llm_calls,
                "avg_llm_time": round((self.total_llm_time / self.llm_calls) if self.llm_calls else 0.0, 3),
                "last_model": self.last_model,
                "current_domain": self.current_domain,
                "recent_chunks": list(self._history),
            }
            return snapshot


metrics = Metrics()
