from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import asyncio
import json
import sounddevice as sd
import numpy as np
import threading
import time
from datetime import datetime
import queue

# Import our modules
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from simple_vad_chunker import SimpleVADChunker, ChunkConfig
from whisper_asr import WhisperASR
from llm_processor import LLMProcessor
from dashboard import app as dashboard_app
from metrics import metrics

app = FastAPI(title="Voice Agent with Dynamic Chunking")

# Mount the dashboard app
app.mount("/dashboard", dashboard_app)

class VoiceAgent:
    def __init__(self):
        print(" Initializing Voice Agent...")
        self.config = ChunkConfig()
        self.chunker = SimpleVADChunker(self.config)
        
        print(" Loading Whisper ASR model...")
        self.asr = WhisperASR("base")
        print("✅ Voice Agent ready!")
        
        # Audio processing
        self.is_recording = False
        self.audio_buffer = np.array([], dtype=np.int16)
        self.websocket = None
        self.processed_samples = 0
        self.chunk_queue = queue.Queue()
        
        # Statistics
        self.chunks_processed = 0
        self.total_transcription_time = 0
        
        # LLM Processor
        print("\u2705 Initializing LLM Processor...")
        self.llm_processor = LLMProcessor()
        print("\u2705 LLM Processor ready!")

    def start_recording(self, websocket):
        """Start recording from microphone"""
        print("🎤 Starting audio recording...")
        self.websocket = websocket
        self.is_recording = True
        self.chunker.reset()
        self.audio_buffer = np.array([], dtype=np.int16)
        self.processed_samples = 0
        self.chunks_processed = 0
        
        # Start threads
        threading.Thread(target=self._audio_capture_thread, daemon=True).start()
        threading.Thread(target=self._audio_processing_thread, daemon=True).start()
        threading.Thread(target=self._transcription_thread, daemon=True).start()
        
    def stop_recording(self):
        """Stop recording"""
        print("⏹️ Stopping audio recording...")
        self.is_recording = False
        
        # Print statistics
        if self.chunks_processed > 0:
            avg_time = self.total_transcription_time / self.chunks_processed
            print(f" Stats: {self.chunks_processed} chunks, avg transcription time: {avg_time:.2f}s")
        
    def _audio_capture_thread(self):
        """Capture audio from microphone"""
        def callback(indata, frames, time, status):
            if status:
                print(f"⚠️ Audio callback status: {status}")
            
            if self.is_recording:
                # Convert to int16 and append to buffer
                audio_int16 = (indata[:, 0] * 32767).astype(np.int16)
                self.audio_buffer = np.concatenate([self.audio_buffer, audio_int16])
        
        try:
            print(" Starting audio stream...")
            with sd.InputStream(
                samplerate=self.config.sample_rate,
                channels=1,
                callback=callback,
                blocksize=int(self.config.sample_rate * 0.05),  # 50ms blocks
                dtype=np.float32
            ):
                print("✅ Audio stream active")
                while self.is_recording:
                    time.sleep(0.1)
                    
        except Exception as e:
            print(f"❌ Audio capture error: {e}")
            if self.websocket:
                try:
                    asyncio.run(self.websocket.send_text(json.dumps({
                        "type": "error",
                        "message": f"Audio capture failed: {e}"
                    })))
                except:
                    pass
    
    def _audio_processing_thread(self):
        """Process audio buffer for chunks"""
        while self.is_recording:
            try:
                current_buffer_size = len(self.audio_buffer)
                
                # Process if we have enough new audio (at least 1 second)
                if current_buffer_size > self.processed_samples + self.config.sample_rate:
                    # Process the accumulated audio
                    process_audio = self.audio_buffer.copy()
                    
                    # Get new chunks
                    chunks = self.chunker.process_audio_buffer(process_audio)
                    
                    # Add chunks to queue for transcription
                    for chunk in chunks:
                        if len(chunk.audio_data) > 0:
                            self.chunk_queue.put(chunk)
                            print(f" Queued chunk: {chunk.start_ms}-{chunk.end_ms}ms ({len(chunk.audio_data)/self.config.sample_rate:.1f}s)")
                    
                    self.processed_samples = current_buffer_size
                
                time.sleep(0.1)  # Check every 100ms
                
            except Exception as e:
                print(f"❌ Audio processing error: {e}")
    
    def _transcription_thread(self):
        """Process transcription queue"""
        while self.is_recording:
            try:
                # Get chunk from queue (with timeout)
                try:
                    chunk = self.chunk_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                
                # Transcribe chunk
                start_time = time.time()
                result = self.asr.transcribe_chunk(chunk.audio_data)
                transcription_time = time.time() - start_time
                
                self.chunks_processed += 1
                self.total_transcription_time += transcription_time
                # Record into shared metrics
                try:
                    metrics.record_asr(transcription_time, result.confidence)
                except Exception:
                    pass
                
                # Send result if we got text
                if result.text.strip() and self.websocket:
                    try:
                        # Generate N-best list
                        nbest = self.asr.generate_nbest(chunk.audio_data, n=5)
                        
                        # Process with LLM
                        llm_result = self.llm_processor.process_transcription(result.text)
                        
                        message = {
                            "type": "transcript",
                            "text": result.text,
                            "nbest": nbest,
                            "start_ms": chunk.start_ms,
                            "end_ms": chunk.end_ms,
                            "confidence": result.confidence,
                            "transcription_time": round(transcription_time, 2),
                            "chunk_number": self.chunks_processed,
                            "timestamp": datetime.now().isoformat(),
                            "refined_text": llm_result.text,
                            "domain": llm_result.domain
                        }
                        
                        # Send via WebSocket
                        asyncio.run(self.websocket.send_text(json.dumps(message)))
                        print(f"📤 Sent: '{result.text}' (conf: {result.confidence:.2f}, time: {transcription_time:.1f}s)")
                        
                    except Exception as e:
                        print(f"❌ WebSocket send error: {e}")
                        
                elif not result.text.strip():
                    print(f"🔇 Silent chunk: {chunk.start_ms}-{chunk.end_ms}ms")
                
            except Exception as e:
                print(f"❌ Transcription error: {e}")

# Global agent instance
agent = None

def get_agent():
    global agent
    if agent is None:
        agent = VoiceAgent()
    return agent

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print("🌐 Client connected via WebSocket")
    
    try:
        # Get agent instance
        voice_agent = get_agent()
        
        # Send connection message
        await websocket.send_text(json.dumps({
            "type": "connected",
            "message": "Voice agent ready for streaming",
            "config": {
                "sample_rate": voice_agent.config.sample_rate,
                "frame_ms": voice_agent.config.frame_ms,
                "energy_threshold": voice_agent.config.energy_threshold,
                "min_speech_ms": voice_agent.config.min_speech_ms,
                "min_silence_ms": voice_agent.config.min_silence_ms
            }
        }))
        
        # Start recording
        voice_agent.start_recording(websocket)
        
        # Keep connection alive and handle commands
        while True:
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                message = json.loads(data)
                
                if message.get("command") == "stop":
                    print("🛑 Received stop command")
                    voice_agent.stop_recording()
                    break
                elif message.get("command") == "adjust_threshold":
                    new_threshold = message.get("threshold", 0.005)
                    voice_agent.config.energy_threshold = new_threshold
                    print(f"🔧 Adjusted energy threshold to {new_threshold}")
                    
            except asyncio.TimeoutError:
                continue  # Normal timeout, keep running
                
    except WebSocketDisconnect:
        print("🔌 Client disconnected")
        if agent:
            agent.stop_recording()
    except Exception as e:
        print(f"❌ WebSocket error: {e}")
        if agent:
            agent.stop_recording()

@app.get("/")
def root():
    return {
        "message": "🎤 Voice Agent with Dynamic Chunking", 
        "status": "running",
        "websocket_endpoint": "ws://localhost:8000/ws",
        "test_page": "http://localhost:8000/test"
    }

@app.get("/test", response_class=HTMLResponse)
def test_page():
    """Interactive test page"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Voice Agent - Dynamic Chunking Demo</title>
        <meta charset="utf-8">
        <style>
            body { 
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                margin: 0; padding: 0; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                min-height: 100vh; display: flex; align-items: center; justify-content: center;
            }
            .container { 
                max-width: 1000px; width: 90%; background: white; padding: 40px; 
                border-radius: 20px; box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            }
            h1 { color: #333; text-align: center; margin-bottom: 30px; }
            .controls { text-align: center; margin: 30px 0; }
            button { 
                padding: 15px 30px; margin: 10px; font-size: 16px; border: none; 
                border-radius: 10px; cursor: pointer; font-weight: bold;
                transition: all 0.3s ease;
            }
            button:hover { transform: translateY(-2px); }
            #start { background: linear-gradient(45deg, #4CAF50, #45a049); color: white; }
            #stop { background: linear-gradient(45deg, #f44336, #da190b); color: white; }
            #adjust { background: linear-gradient(45deg, #2196F3, #1976D2); color: white; }
            #status { 
                font-size: 18px; margin: 20px 0; font-weight: bold; text-align: center;
                padding: 15px; border-radius: 10px; background: #f0f0f0;
            }
            .stats { 
                display: flex; justify-content: space-around; margin: 20px 0; 
                background: #f8f9fa; padding: 15px; border-radius: 10px;
            }
            .stat { text-align: center; }
            .stat-value { font-size: 24px; font-weight: bold; color: #007cba; }
            .stat-label { font-size: 12px; color: #666; }
            #transcripts { 
                margin-top: 20px; padding: 20px; background: #f9f9f9; border-radius: 10px; 
                max-height: 500px; overflow-y: auto; border: 1px solid #ddd;
            }
            .transcript { 
                margin: 15px 0; padding: 15px; background: white; border-left: 4px solid #007cba; 
                border-radius: 5px; box-shadow: 0 2px 5px rgba(0,0,0,0.1);
            }
            .transcript-text { font-size: 16px; font-weight: bold; margin-bottom: 8px; }
            .transcript-details { font-size: 12px; color: #666; }
            .nbest { margin-top: 10px; padding: 10px; background: #f0f8ff; border-radius: 5px; }
            .nbest-title { font-size: 12px; font-weight: bold; margin-bottom: 5px; }
            .nbest-item { font-size: 11px; color: #555; margin: 2px 0; }
            .threshold-control { margin: 20px 0; text-align: center; }
            .threshold-control input { width: 200px; margin: 0 10px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎤 Voice Agent with Dynamic Chunking</h1>
            <p style="text-align: center; color: #666; margin-bottom: 30px;">
                Real-time speech recognition using dynamic VAD chunking and Whisper ASR
            </p>
            
            <div class="controls">
                <button id="start">🎤 Start Recording</button>
                <button id="stop">⏹️ Stop Recording</button>
                <button id="adjust">🔧 Adjust Sensitivity</button>
            </div>
            
            <div class="threshold-control">
                <label>Energy Threshold:</label>
                <input type="range" id="threshold" min="0.001" max="0.02" step="0.001" value="0.005">
                <span id="threshold-value">0.005</span>
            </div>
            
            <div id="status">Ready to connect...</div>
            
            <div class="stats">
                <div class="stat">
                    <div class="stat-value" id="chunks-count">0</div>
                    <div class="stat-label">Chunks Processed</div>
                </div>
                <div class="stat">
                    <div class="stat-value" id="avg-confidence">0.0</div>
                    <div class="stat-label">Avg Confidence</div>
                </div>
                <div class="stat">
                    <div class="stat-value" id="avg-time">0.0s</div>
                    <div class="stat-label">Avg Processing Time</div>
                </div>
            </div>
            
            <div id="transcripts">
                <p style="text-align: center; color: #999;">
                    <em>🎯 Transcripts will appear here in real-time...</em><br>
                    <small>Speak clearly into your microphone after clicking "Start Recording"</small>
                </p>
            </div>
        </div>
        
        <script>
            let ws = null;
            let isRecording = false;
            let chunkCount = 0;
            let totalConfidence = 0;
            let totalTime = 0;
            
            const startBtn = document.getElementById('start');
            const stopBtn = document.getElementById('stop');
            const adjustBtn = document.getElementById('adjust');
            const status = document.getElementById('status');
            const transcripts = document.getElementById('transcripts');
            const thresholdSlider = document.getElementById('threshold');
            const thresholdValue = document.getElementById('threshold-value');
            
            // Update threshold display
            thresholdSlider.oninput = function() {
                thresholdValue.textContent = this.value;
            };
            
            startBtn.onclick = function() {
                if (!isRecording) {
                    ws = new WebSocket('ws://localhost:8000/ws');
                    
                    ws.onopen = function() {
                        status.innerHTML = '🔴 Recording... (speak into your microphone)';
                        status.style.background = '#ffebee';
                        isRecording = true;
                        chunkCount = 0;
                        totalConfidence = 0;
                        totalTime = 0;
                    };
                    
                    ws.onmessage = function(event) {
                        const data = JSON.parse(event.data);
                        
                        if (data.type === 'transcript') {
                            chunkCount++;
                            totalConfidence += data.confidence;
                            totalTime += data.transcription_time;
                            
                            // Update stats
                            document.getElementById('chunks-count').textContent = chunkCount;
                            document.getElementById('avg-confidence').textContent = (totalConfidence / chunkCount).toFixed(2);
                            document.getElementById('avg-time').textContent = (totalTime / chunkCount).toFixed(1) + 's';
                            
                            // Add transcript
                            const div = document.createElement('div');
                            div.className = 'transcript';
                            
                            let nbestHtml = '';
                            if (data.nbest && data.nbest.length > 1) {
                                nbestHtml = `
                                    <div class="nbest">
                                        <div class="nbest-title">N-best Hypotheses:</div>
                                        ${data.nbest.map((hyp, i) => `<div class="nbest-item">${i+1}. "${hyp}"</div>`).join('')}
                                    </div>
                                `;
                            }
                            
                            div.innerHTML = `
                                <div class="transcript-text">"${data.text}"</div>
                                <div class="transcript-details">
                                    Chunk #${data.chunk_number} | ${data.start_ms}-${data.end_ms}ms | 
                                    Confidence: ${data.confidence.toFixed(2)} | 
                                    Processing: ${data.transcription_time}s
                                </div>
                                ${nbestHtml}
                            `;
                            
                            transcripts.insertBefore(div, transcripts.firstChild);
                            
                        } else if (data.type === 'connected') {
                            console.log('Connected:', data.message);
                        } else if (data.type === 'error') {
                            status.innerHTML = '❌ Error: ' + data.message;
                            status.style.background = '#ffcdd2';
                        }
                    };
                    
                    ws.onclose = function() {
                        status.innerHTML = `⏹️ Stopped (${chunkCount} chunks processed)`;
                        status.style.background = '#e8f5e8';
                        isRecording = false;
                    };
                    
                    ws.onerror = function(error) {
                        status.innerHTML = '❌ Connection error - check console';
                        status.style.background = '#ffcdd2';
                        console.error('WebSocket error:', error);
                    };
                }
            };
            
            stopBtn.onclick = function() {
                if (ws && isRecording) {
                    ws.send(JSON.stringify({command: 'stop'}));
                    ws.close();
                }
            };
            
            adjustBtn.onclick = function() {
                if (ws && isRecording) {
                    const threshold = parseFloat(thresholdSlider.value);
                    ws.send(JSON.stringify({
                        command: 'adjust_threshold',
                        threshold: threshold
                    }));
                    status.innerHTML = `🔧 Adjusted sensitivity to ${threshold}`;
                }
            };
        </script>
    </body>
    </html>
    """

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Voice Agent service...")
    print("📡 Loading models (this may take a moment)...")
    print("🌐 Will be available at:")
    print("   - API: http://localhost:8000")
    print("   - Test Page: http://localhost:8000/test")
    print("   - WebSocket: ws://localhost:8000/ws")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
