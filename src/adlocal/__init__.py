"""
AdLocal - Real-time Advertisement Targeting System

AdLocal listens to conversations via microphone, transcribes audio using Whisper,
and matches relevant ads using hybrid search (BM25 + semantic embeddings).

Main components:
- core: Configuration and logging utilities
- pipeline: Audio processing, transcription, and embedding generation  
- runtime: Real-time audio capture and ad matching engine
- web: FastAPI server with WebSocket support

Usage:
    # Start web server
    python -m adlocal.web.server
    
    # Or use the runtime engine directly
    from adlocal.runtime.engine import RuntimeEngine
    engine = RuntimeEngine()
    engine.start()
"""

__version__ = "0.1.0"
__author__ = "Yashas Acharya"

# Expose main components for easier imports
from .runtime.engine import RuntimeEngine
from .runtime.capture import AudioCapture
from .pipeline.transcribe import AdTranscriber
from .pipeline.embed import VectorStore
from .core.config import Config
from .core.logger import setup_logger

__all__ = [
    "RuntimeEngine",
    "AudioCapture",
    "AdTranscriber",
    "VectorStore",
    "Config",
    "setup_logger",
]
