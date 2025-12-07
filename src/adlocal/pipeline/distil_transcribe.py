"""
Distil-Whisper transcriber for faster speech recognition.

This transcriber uses distil-whisper/distil-large-v3, which is 6x faster than
Whisper large-v3 with minimal accuracy loss (<1% WER difference).

Key advantages over faster-whisper:
- Supports Apple Silicon MPS (GPU acceleration on M-series Macs)
- 6x faster inference
- 50% smaller model size
- Standard Transformers API
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch
from transformers import pipeline
from ..core.config import Config
from ..core.logger import LoggerMixin


class DistilWhisperTranscriber(LoggerMixin):
    def __init__(self):
        self.config = Config()
        self.transcript_dir = Path(self.config.get("paths.transcript_dir"))
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_id = self.config.get(
            "models.distil_whisper.model_id", 
            "distil-whisper/distil-large-v3"
        )
        self.device_config = self.config.get("models.distil_whisper.device", "auto")
        
        self.pipe = None
        
        self.logger.info(f"DistilWhisperTranscriber initialized: model={self.model_id}")

    def load_model(self):
        """Load the distil-whisper model using Transformers pipeline"""
        if self.pipe:
            self.logger.debug("Model already loaded, skipping")
            return
            
        self.logger.info(f"Loading distil-whisper model '{self.model_id}'...")
        try:
            # Auto-detect device
            if self.device_config == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                    torch_dtype = torch.float16
                elif torch.backends.mps.is_available():
                    device = "mps"
                    torch_dtype = torch.float32  # MPS doesn't support float16 well
                else:
                    device = "cpu"
                    torch_dtype = torch.float32
            else:
                device = self.device_config
                torch_dtype = torch.float16 if device == "cuda" else torch.float32
            
            self.logger.info(f"Using device: {device}, dtype: {torch_dtype}")
            
            # Create pipeline
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model_id,
                torch_dtype=torch_dtype,
                device=device,
            )
            
            self.logger.info("Model loaded successfully")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise

    def transcribe(self, audio_input: Any) -> Optional[Dict[str, Any]]:
        """Transcribe audio file or numpy array"""
        self.logger.debug(f"Transcribing audio input of type: {type(audio_input).__name__}")
        if not self.pipe:
            self.logger.info("Model not loaded, loading now...")
            self.load_model()

        try:
            # Handle file path
            if isinstance(audio_input, (str, Path)):
                path = Path(audio_input)
                self.logger.info(f"Transcribing: {path.name}")
                transcript_path = self.transcript_dir / (path.stem + ".json")
                
                if transcript_path.exists():
                    self.logger.info(f"Transcript exists: {transcript_path.name}")
                    return json.loads(transcript_path.read_text())
                
                # Transcribe using pipeline
                result = self.pipe(str(path), return_timestamps=True)
                
                # Extract segments if available
                segments = []
                if "chunks" in result:
                    for chunk in result["chunks"]:
                        segments.append({
                            "start": chunk["timestamp"][0] if chunk["timestamp"][0] is not None else 0.0,
                            "end": chunk["timestamp"][1] if chunk["timestamp"][1] is not None else 0.0,
                            "text": chunk["text"]
                        })
                
                data = {
                    "filename": path.stem + ".mp4",  # Use original video extension
                    "text": result["text"].strip(),
                    "segments": segments
                }
                
                transcript_path.write_text(json.dumps(data, indent=2))
                self.logger.info(f"Saved transcript to: {transcript_path.absolute()} (length: {len(data['text'])} chars)")
                return data

            # Handle numpy array (real-time)
            elif isinstance(audio_input, np.ndarray):
                self.logger.debug(f"Transcribing numpy array: shape={audio_input.shape}, dtype={audio_input.dtype}")
                
                # Ensure float32
                if audio_input.dtype != np.float32:
                    self.logger.debug(f"Converting audio from {audio_input.dtype} to float32")
                    audio_input = audio_input.astype(np.float32)
                
                # Transcribe
                result = self.pipe(audio_input, return_timestamps=True)
                
                # Extract segments if available
                segments = []
                if "chunks" in result:
                    for chunk in result["chunks"]:
                        segments.append({
                            "start": chunk["timestamp"][0] if chunk["timestamp"][0] is not None else 0.0,
                            "end": chunk["timestamp"][1] if chunk["timestamp"][1] is not None else 0.0,
                            "text": chunk["text"]
                        })
                
                result_text = result["text"].strip()
                self.logger.debug(f"Real-time transcription complete: {len(result_text)} chars")
                return {
                    "text": result_text,
                    "segments": segments
                }
            
            else:
                self.logger.error(f"Unsupported audio input type: {type(audio_input)}")
                return None
            
        except Exception as e:
            self.logger.error(f"Transcription failed: {e}", exc_info=True)
            return None

    def process_all(self):
        """Process all audio files in temp directory"""
        temp_dir = Path(self.config.get("paths.temp_dir", "temp/audio"))
        self.logger.info(f"Processing all audio files in {temp_dir}")
        audio_files = list(temp_dir.glob("*.wav"))
        self.logger.info(f"Found {len(audio_files)} audio files")
        
        for idx, audio in enumerate(audio_files, 1):
            self.logger.info(f"Processing file {idx}/{len(audio_files)}: {audio.name}")
            self.transcribe(audio)
