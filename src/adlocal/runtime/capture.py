import sounddevice as sd
import numpy as np
import queue
import threading
from typing import Optional
from ..core.config import Config
from ..core.logger import LoggerMixin

class AudioCapture(LoggerMixin):
    def __init__(self):
        self.config = Config()
        self.sample_rate = self.config.get("preprocessing.sample_rate", 16000)
        
        # Use small blocksize for frequent callbacks (0.5s = 8000 samples at 16kHz)
        self.blocksize = 8000
        
        self.audio_queue = queue.Queue()
        self.is_running = False
        self.stream = None
        self._lock = threading.Lock()
        
        self.logger.info(f"AudioCapture initialized with sample_rate={self.sample_rate}, blocksize={self.blocksize}")

    def _callback(self, indata, frames, time, status):
        """Audio callback - runs in a separate thread"""
        if not self.is_running:
            return
        if status:
            self.logger.warning(f"Audio status: {status}")
        try:
            self.audio_queue.put_nowait(indata.copy())
        except queue.Full:
            pass  # Drop frame if queue is full

    def start(self):
        """Start audio capture"""
        self.logger.info("Starting audio capture...")
        
        with self._lock:
            if self.is_running:
                self.logger.warning("Audio capture already running, skipping start")
                return

            try:
                self.stream = sd.InputStream(
                    channels=1,
                    samplerate=self.sample_rate,
                    callback=self._callback,
                    blocksize=self.blocksize
                )
                self.is_running = True
                self.stream.start()
                self.logger.info("Audio capture started")
            except Exception as e:
                self.is_running = False
                self.logger.error(f"Failed to start audio capture: {e}")
                raise

    def stop(self):
        """Stop audio capture"""
        self.logger.info("Stopping audio stream...")
        
        with self._lock:
            # Set flag first to stop callback from queuing more data
            self.is_running = False
            
            # Abort the stream (non-blocking) instead of stop() which blocks
            if self.stream:
                try:
                    self.stream.abort()  # Non-blocking!
                    self.stream.close()  # Release resources!
                    self.logger.info("Stream aborted and closed")
                except Exception as e:
                    self.logger.warning(f"Error stopping stream: {e}")
                self.stream = None
        
        # Clear the queue (safe after abort, outside lock)
        self._clear_queue()
        
        self.logger.info("Audio capture stopped")

    def _clear_queue(self):
        """Clear all pending audio chunks"""
        cleared = 0
        try:
            while True:
                self.audio_queue.get_nowait()
                cleared += 1
        except queue.Empty:
            pass
        if cleared > 0:
            self.logger.info(f"Cleared {cleared} items from audio queue")

    def read(self) -> Optional[np.ndarray]:
        """Read latest audio chunk"""
        if not self.is_running:
            return None
            
        try:
            # Shorter timeout for faster shutdown response
            chunk = self.audio_queue.get(timeout=0.3)
            self.logger.debug(f"Read audio chunk: shape={chunk.shape if chunk is not None else None}")
            return chunk
        except queue.Empty:
            self.logger.debug("Audio queue empty, no data to read")
            return None

    def clear_queue(self):
        """Clear all pending audio chunks (public method)"""
        self.logger.debug("Clearing audio queue")
        self._clear_queue()