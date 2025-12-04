import json
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, Union
import numpy as np
from faster_whisper import WhisperModel
from ..core.config import Config
from ..core.logger import LoggerMixin

class AdTranscriber(LoggerMixin):
    def __init__(self):
        self.config = Config()
        self.temp_dir = Path(self.config.get("paths.temp_dir", "temp/audio"))
        self.transcript_dir = Path(self.config.get("paths.transcript_dir"))
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        
        self.model_size = self.config.get("models.whisper.model_size", "base")
        self.device = self.config.get("models.whisper.device", "mps")
        
        self.model = None
        
        self.logger.info(f"AdTranscriber initialized: model_size={self.model_size}, device={self.device}")

    def load_model(self):
        if self.model:
            self.logger.debug("Model already loaded, skipping")
            return
            
        self.logger.info(f"Loading faster-whisper model '{self.model_size}' on {self.device}...")
        try:
            # faster-whisper uses different device names
            device_name = "cpu" if self.device == "mps" else self.device
            
            # Use INT8 for maximum speed
            compute_type = "int8"
            
            self.model = WhisperModel(
                self.model_size,
                device=device_name,
                compute_type=compute_type
            )
            self.logger.info("Model loaded successfully")
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            raise

    def transcribe(self, audio_input: Any) -> Optional[Dict[str, Any]]:
        """Transcribe audio file or numpy array"""
        self.logger.debug(f"Transcribing audio input of type: {type(audio_input).__name__}")
        if not self.model:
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
                
                # faster-whisper returns a generator
                segments, info = self.model.transcribe(str(path), language="en")
                
                # Collect all segments
                segment_list = []
                full_text = []
                for segment in segments:
                    segment_list.append({
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text
                    })
                    full_text.append(segment.text)
                
                data = {
                   "filename": path.stem + ".mp4",  # Use original video extension, not .wav
                    "text": " ".join(full_text).strip(),
                    "segments": segment_list
                }
                
                transcript_path.write_text(json.dumps(data, indent=2))
                self.logger.info(f"Saved transcript to: {transcript_path.absolute()} (length: {len(data['text'])} chars)")
                return data

            # Handle numpy array (real-time)
            elif isinstance(audio_input, np.ndarray):
                self.logger.debug(f"Transcribing numpy array: shape={audio_input.shape}, dtype={audio_input.dtype}")
                # faster-whisper expects float32
                if audio_input.dtype != np.float32:
                    self.logger.debug(f"Converting audio from {audio_input.dtype} to float32")
                    audio_input = audio_input.astype(np.float32)
                
                # faster-whisper returns a generator
                segments, info = self.model.transcribe(audio_input, language="en")
                
                # Collect segments
                segment_list = []
                full_text = []
                for segment in segments:
                    segment_list.append({
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text
                    })
                    full_text.append(segment.text)
                
                result_text = " ".join(full_text).strip()
                self.logger.debug(f"Real-time transcription complete: {len(result_text)} chars")
                return {
                    "text": result_text,
                    "segments": segment_list
                }
            
            else:
                self.logger.error(f"Unsupported audio input type: {type(audio_input)}")
                return None
            
        except Exception as e:
            self.logger.error(f"Transcription failed: {e}", exc_info=True)
            return None

    def process_all(self):
        self.logger.info(f"Processing all audio files in {self.temp_dir}")
        audio_files = list(self.temp_dir.glob("*.wav"))
        self.logger.info(f"Found {len(audio_files)} audio files")
        
        for idx, audio in enumerate(audio_files, 1):
            self.logger.info(f"Processing file {idx}/{len(audio_files)}: {audio.name}")
            self.transcribe(audio)
