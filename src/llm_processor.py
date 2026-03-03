import numpy as np
from typing import List
from dataclasses import dataclass
import requests
import json
import time
from metrics import metrics
import torch

# Lazy import transformers (only loaded if Ollama is unavailable)
# from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

@dataclass
class LLMResult:
    text: str
    confidence: float = 0.0
    domain: str = "general"

class LLMProcessor:
    def __init__(self, use_ollama: bool = True):
        """
        Initialize LLM Processor.
        If use_ollama is True, it will try to connect to a local Ollama instance.
        If False or Ollama is not available, it will use a rule-based approach.
        Transformers are only loaded if Ollama is unavailable.
        """
        self.use_ollama = use_ollama
        self.ollama_available = False
        self.model_name = "tinyllama"
        self._model_loaded = False
        self._tokenizer = None
        self._model = None
        
        if use_ollama:
            self.check_ollama_availability()
        
        if self.ollama_available:
            print(f"✅ Using Ollama with {self.model_name} model")
        else:
            print("⚠️ Ollama not available. Using HuggingFace or rule-based corrections.")
            print("   To enable Ollama: Install Ollama from https://ollama.ai and run 'ollama pull tinyllama'")
        
        # Hugging Face model placeholders (lazy-loaded)
        self.hf_model_name = "google/flan-t5-small"
        self.hf_tokenizer = None
        self.hf_model = None

    def check_ollama_availability(self):
        """Check if Ollama service is running"""
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            if response.status_code == 200:
                self.ollama_available = True
                print("✅ Ollama service is running!")
        except:
            self.ollama_available = False

    def process_transcription(self, transcription: str, context: List[str] = None) -> LLMResult:
        """Process transcription with LLM for corrections and domain-specific adjustments"""
        if not transcription:
            return LLMResult("", 0.0, "general")

        domain = self.detect_domain(transcription, context)
        
        start = time.time()
        model_used = None
        if self.ollama_available:
            refined_text = self._refine_with_ollama(transcription, domain, context)
            model_used = self.model_name
        else:
            # Try HF model first, then rules
            try:
                refined_text = self._refine_with_hf(transcription, domain, context)
                model_used = self.hf_model_name
            except Exception:
                refined_text = self._refine_with_rules(transcription, domain)
                model_used = "rules"

        duration = time.time() - start
        try:
            metrics.record_llm(duration, model=model_used, domain=domain)
        except Exception:
            pass

        return LLMResult(refined_text, 0.95, domain)

    def _refine_with_ollama(self, transcription: str, domain: str, context: List[str] = None) -> str:
        """Refine transcription using Ollama LLM"""
        def _looks_like_english(text: str) -> bool:
            if not text:
                return False
            lower = text.lower()
            # Quick heuristic: accented characters or common French words -> not English
            accents = set("éèêëàùûôçîïäöùáíóúñß")
            if any(c in accents for c in text):
                return False
            french_words = [" le ", " la ", " et ", " de ", " les ", " un ", " une ", " pour ", " avec "]
            if any(w in lower for w in french_words):
                return False
            return True

        try:
            conversation_context = ""
            if context:
                conversation_context = f"\nPrevious context: {' '.join(context[-3:])}\n"
            
            prompt = f"""You are a transcription corrector. Fix any speech-to-text errors in the following transcription.

IMPORTANT: Respond ONLY in English. Do NOT translate the text. Do NOT include any labels, commentary, or explanation. Output ONLY the corrected transcription as plain English text and nothing else.

Domain: {domain}
{conversation_context}

Original transcription:
"{transcription}"

Output ONLY the corrected transcription as plain English text and nothing else."""

            # Increase timeout and add retry logic for Ollama API requests
            for attempt in range(3):
                try:
                    response = requests.post(
                        "http://localhost:11434/api/generate",
                        json={
                            "model": self.model_name,
                            "prompt": prompt,
                            "stream": False,
                            "temperature": 0.3
                        },
                        timeout=30  # Increased timeout to 30 seconds
                    )
                    if response.status_code == 200:
                        break
                except requests.exceptions.RequestException as e:
                    print(f"Attempt {attempt + 1} failed: {e}")
                    if attempt == 2:
                        raise

            if response.status_code == 200:
                result = response.json()
                refined = result.get("response", transcription).strip()
                # If the model returned non-English, try once more with an explicit retry prompt
                if not _looks_like_english(refined):
                    retry_prompt = (
                        "The previous output appears to be non-English.\n"
                        "Please provide ONLY the corrected transcription in plain English. Do NOT translate, do NOT add labels or commentary.\n\n"
                        f"Original transcription:\n\"{transcription}\"\n\n"
                        "Output ONLY the corrected transcription in English."
                    )
                    try:
                        r2 = requests.post(
                            "http://localhost:11434/api/generate",
                            json={"model": self.model_name, "prompt": retry_prompt, "stream": False, "temperature": 0.1},
                            timeout=10,
                        )
                        if r2.status_code == 200:
                            j2 = r2.json()
                            refined2 = j2.get("response", "").strip()
                            if _looks_like_english(refined2):
                                return refined2
                    except Exception:
                        pass

                return refined if refined else transcription
        except Exception as e:
            print(f"❌ Ollama processing error: {e}")
        
        return transcription

    def _refine_with_rules(self, transcription: str, domain: str) -> str:
        """Apply rule-based corrections when LLM is not available"""
        text = transcription
        
        # Common speech-to-text corrections
        corrections = {
            "your": "you're" if "you're" in text.lower() and "your" in text.lower() else "your",
            "its": "it's" if text.lower().count("it") > 0 else "its",
            "thier": "their",
            "recieve": "receive",
            "occured": "occurred",
            "begining": "beginning",
        }
        
        for wrong, right in corrections.items():
            text = text.replace(wrong, right)
        
        # Domain-specific adjustments
        if domain == "medical":
            medical_terms = {
                "heart attack": "myocardial infarction",
                "stroke": "cerebrovascular accident",
            }
            for common, formal in medical_terms.items():
                if common in text.lower():
                    text = text.replace(common, formal)
        
        return text

    def _ensure_hf_model(self):
        if self.hf_model is not None and self.hf_tokenizer is not None:
            return
        try:
            # Lazy import transformers only when needed
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM as HFAutoModelForSeq2SeqLM
            
            print(f"🔄 Loading HF model {self.hf_model_name} (may take time)...")
            self.hf_tokenizer = AutoTokenizer.from_pretrained(self.hf_model_name)
            self.hf_model = HFAutoModelForSeq2SeqLM.from_pretrained(self.hf_model_name)
            if torch.cuda.is_available():
                self.hf_model = self.hf_model.to('cuda')
            print("✅ HF model loaded")
        except Exception as e:
            print(f"❌ Failed to load HF model: {e}")
            self.hf_model = None
            self.hf_tokenizer = None

    def _refine_with_hf(self, transcription: str, domain: str, context: List[str] = None) -> str:
        self._ensure_hf_model()
        if self.hf_model is None or self.hf_tokenizer is None:
            raise RuntimeError("HF model not available")

        prompt = f"Correct the following transcription for clarity and punctuation. Domain: {domain}\nTranscription: {transcription}"
        inputs = self.hf_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        if torch.cuda.is_available():
            inputs = {k: v.to('cuda') for k, v in inputs.items()}
        outputs = self.hf_model.generate(**inputs, max_length=512, num_beams=4)
        decoded = self.hf_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return decoded

    def detect_domain(self, transcription: str, context: List[str] = None) -> str:
        """Detect the domain of the conversation based on transcription and context"""
        text = transcription.lower()
        
        # Medical domain keywords
        medical_keywords = ["doctor", "patient", "medication", "symptom", "treatment", "hospital", "disease", "health"]
        if any(keyword in text for keyword in medical_keywords):
            return "medical"
        
        # Legal domain keywords
        legal_keywords = ["lawyer", "contract", "legal", "court", "law", "statute", "agreement", "plaintiff"]
        if any(keyword in text for keyword in legal_keywords):
            return "legal"
        
        # Education domain keywords
        education_keywords = ["student", "teacher", "class", "course", "exam", "assignment", "lecture", "academic"]
        if any(keyword in text for keyword in education_keywords):
            return "education"
        
        # Business domain keywords
        business_keywords = ["meeting", "business", "sales", "revenue", "client", "project", "deadline", "budget"]
        if any(keyword in text for keyword in business_keywords):
            return "business"
        
        return "general"