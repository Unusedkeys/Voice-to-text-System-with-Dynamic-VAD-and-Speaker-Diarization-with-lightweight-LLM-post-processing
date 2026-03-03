#!/usr/bin/env python3
import requests
import json

prompt = (
    "You are a transcription corrector. Fix the following transcription.\n\n"
    "IMPORTANT: Respond ONLY in English. Do NOT translate the text. Do NOT include any labels, commentary, or explanation. "
    "Output ONLY the corrected transcription as plain English text and nothing else.\n\n"
    "Original transcription:\n\"Please call Stella. Ask her to bring these things with her from the store.\"\n\n"
    "Provide only the corrected text."
)

url = "http://localhost:11434/api/generate"
body = {"model": "tinyllama", "prompt": prompt, "stream": False, "temperature": 0.1}
print("Sending request to Ollama...")
try:
    r = requests.post(url, json=body, timeout=20)
    print(f"Status: {r.status_code}")
    try:
        j = r.json()
        print("JSON keys:", list(j.keys()))
        print("Response field (first 1000 chars):")
        resp = j.get('response') or j.get('text') or str(j)
        print(resp[:2000])
    except Exception as e:
        print("Failed to parse JSON:", e)
        print("Raw text (first 2000 chars):")
        print(r.text[:2000])
except Exception as e:
    print("Request error:", e)
