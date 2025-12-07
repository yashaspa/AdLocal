import time
import threading
import queue
import numpy as np
from typing import Optional, Callable, Set
from ..core.logger import LoggerMixin
from ..core.config import Config
from ..runtime.capture import AudioCapture
from ..pipeline.embed import VectorStore
from ..pipeline.distil_transcribe import DistilWhisperTranscriber

class RuntimeEngine(LoggerMixin):
    def __init__(self, on_ad_trigger: Optional[Callable[[str], None]] = None):
        self.config = Config()
        self.on_ad_trigger = on_ad_trigger
        
        self.is_running = False
        self.is_paused = False  # Paused while ad is playing
        self.thread = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()  # Set when paused
        
        # Components
        self.capture = AudioCapture()
        self.store = VectorStore()
        
        # Use distil-whisper transcriber (distil-large-v3)
        self.transcriber = DistilWhisperTranscriber()
        self.logger.info("Using DistilWhisperTranscriber (distil-large-v3)")
        
        # Settings
        self.confidence_threshold = self.config.get("runtime.confidence_threshold", 0.7)
        
        # Same-ad prevention: track recently played ads
        self.recently_played: dict[str, float] = {}  # filename -> timestamp
        self.same_ad_cooldown = 120  # Don't play same ad within 2 minutes
        
        # Buffer
        self.buffer_duration = 5
        self.sample_rate = self.capture.sample_rate
        self.buffer_size = int(self.sample_rate * self.buffer_duration)
        
        self.logger.info(f"RuntimeEngine initialized: threshold={self.confidence_threshold}, same_ad_cooldown={self.same_ad_cooldown}s")

    def start(self):
        """Start the runtime loop in a background thread"""
        self.logger.info("RuntimeEngine.start() called")
        if self.is_running:
            if self.thread and self.thread.is_alive():
                self.logger.warning("Runtime engine already running, skipping start")
                return
            else:
                self.logger.warning("is_running was True but thread is dead. Resetting state.")
                self.is_running = False
            
        self.logger.info("Starting Runtime Engine...")
        self.transcriber.load_model()
        self.capture.start()
        
        self.is_running = True
        self.is_paused = False
        self.stop_event.clear()
        self.pause_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.logger.info("Runtime engine started successfully")

    def stop(self):
        """Stop the runtime loop completely"""
        self.logger.info("RuntimeEngine.stop() called")
        if not self.is_running:
            self.logger.warning("Runtime engine not running, skipping stop")
            return
            
        self.logger.info("Stopping Runtime Engine...")
        self.stop_event.set()
        self.pause_event.set()  # Unblock if paused
        self.is_running = False
        self.is_paused = False
        
        # Stop audio capture
        self.capture.stop()
        
        # Wait for thread to finish
        if self.thread and self.thread.is_alive():
            self.logger.info("Waiting for runtime thread to finish...")
            if self.thread != threading.current_thread():
                self.thread.join(timeout=1.0)
            if self.thread.is_alive():
                self.logger.warning("Runtime thread did not stop gracefully")
        
        self.logger.info("Runtime engine stopped successfully")

    def pause(self):
        """Pause listening (while ad is playing)"""
        if not self.is_running:
            return
            
        self.logger.info("[PAUSE] Pausing audio capture while ad plays...")
        self.is_paused = True
        self.pause_event.set()
        
        # Stop the audio stream to prevent buffer buildup
        self.capture.stop()
        self.logger.info("[PAUSE] Audio capture paused")

    def resume(self):
        """Resume listening (after ad finishes)"""
        if not self.is_running:
            return
            
        self.logger.info("[RESUME] Resuming audio capture after ad...")
        self.is_paused = False
        self.pause_event.clear()
        
        # Restart audio capture
        self.capture.start()
        self.logger.info("[RESUME] Audio capture resumed, listening for speech...")

    def _is_meaningful_query(self, text: str, min_content_words: int = 3) -> bool:
        """Check if query has meaningful content (not just filler speech)"""
        FILLER_PATTERNS = {"okay", "so", "yeah", "like", "um", "uh", "fine", "alright", "well", "just"}
        
        words = text.lower().split()
        content_words = [w for w in words if w not in FILLER_PATTERNS and len(w) > 2]
        is_meaningful = len(content_words) >= min_content_words
        self.logger.debug(f"Meaningful check: {len(content_words)} content words, meaningful={is_meaningful}")
        return is_meaningful

    def _is_recently_played(self, filename: str) -> bool:
        """Check if this ad was played recently"""
        if filename not in self.recently_played:
            return False
        
        elapsed = time.time() - self.recently_played[filename]
        if elapsed < self.same_ad_cooldown:
            self.logger.info(f"[SKIP] Same ad played {elapsed:.0f}s ago (cooldown: {self.same_ad_cooldown}s): {filename[:40]}")
            return True
        return False

    def _clean_old_plays(self):
        """Remove old entries from recently_played"""
        now = time.time()
        expired = [f for f, t in self.recently_played.items() if now - t > self.same_ad_cooldown]
        for f in expired:
            del self.recently_played[f]

    def _loop(self):
        self.logger.info("Runtime loop started")
        audio_buffer = []
        current_samples = 0
        
        # State
        pending_ad = None
        
        # Rolling transcript for context accumulation
        rolling_transcript = []
        
        while not self.stop_event.is_set():
            # Check if paused
            if self.is_paused:
                # Wait until resumed or stopped
                time.sleep(0.1)
                continue
            
            # Dynamic Buffer Sizing
            target_duration = 3.25 if pending_ad else 8.0
            buffer_size = int(self.sample_rate * target_duration)

            audio_chunk = self.capture.read()
            if audio_chunk is None:
                if self.stop_event.is_set():
                    self.logger.info("Stop event detected, exiting loop")
                    break
                continue

            # Accumulate
            audio_buffer.append(audio_chunk)
            current_samples += len(audio_chunk)

            if current_samples >= buffer_size:
                current_duration = current_samples / self.sample_rate
                self.logger.info(f"[BUFFER] Accumulated {current_duration:.2f}s of audio ({current_samples} samples)")
                
                # Combine and flatten
                audio_data = np.concatenate(audio_buffer).flatten().astype(np.float32)
                
                # Reset buffer
                audio_buffer = []
                current_samples = 0

                # Transcribe and process
                text = ""
                transcribe_start = time.time()
                
                if pending_ad:
                    buffer_rms = np.sqrt(np.mean(audio_data**2))
                    very_quiet_threshold = 0.005
                    
                    self.logger.info(f"[VAD] Pending ad mode - RMS: {buffer_rms:.4f}")
                    
                    if buffer_rms < very_quiet_threshold:
                        text = ""
                        self.logger.info(f"[VAD] Very quiet, skipping transcription")
                    else:
                        self.logger.info(f"[VAD] Audio detected, transcribing to check...")
                        try:
                            transcript = self.transcriber.transcribe(audio_data)
                            text = transcript['text'].strip() if transcript else ""
                            transcribe_time = time.time() - transcribe_start
                            self.logger.info(f"[TRANSCRIBE] Completed in {transcribe_time:.2f}s")
                        except Exception as e:
                            self.logger.error(f"Transcription error: {e}")
                            text = ""
                else:
                    buffer_rms = np.sqrt(np.mean(audio_data**2))
                    self.logger.info(f"[SEARCH] Transcribing (RMS: {buffer_rms:.4f})...")
                    try:
                        transcript = self.transcriber.transcribe(audio_data)
                        text = transcript['text'].strip() if transcript else ""
                        transcribe_time = time.time() - transcribe_start
                        self.logger.info(f"[TRANSCRIBE] Completed in {transcribe_time:.2f}s")
                    except Exception as e:
                        self.logger.error(f"Transcription error: {e}")
                        text = ""
                
                if text:
                    self.logger.info(f"Heard: {text}")
                    
                    if not self._is_meaningful_query(text, min_content_words=3):
                        self.logger.info(f"[SKIP] Filler speech detected, ignoring: '{text}'")
                        continue
                    
                    rolling_transcript.append(text)
                    
                    MAX_TRANSCRIPT_CHUNKS = 3
                    if len(rolling_transcript) > MAX_TRANSCRIPT_CHUNKS:
                        rolling_transcript = rolling_transcript[-MAX_TRANSCRIPT_CHUNKS:]
                    
                    combined_text = " ".join(rolling_transcript)
                    self.logger.info(f"[CONTEXT] Rolling transcript ({len(rolling_transcript)} chunks): {combined_text[:100]}...")
                    
                    matches = self.store.search(combined_text)
                    if matches:
                        top_match = matches[0]
                        distance = top_match['distance']
                        filename = top_match['metadata']['filename']
                        
                        DISTANCE_THRESHOLD = 0.35
                        
                        if distance > DISTANCE_THRESHOLD:
                            self.logger.info(f"[SKIP] Match too weak: {top_match['metadata'].get('title', 'Unknown')[:40]} (dist: {distance:.2f} > {DISTANCE_THRESHOLD})")
                            continue
                        
                        self._clean_old_plays()
                        if self._is_recently_played(filename):
                            found_alternative = False
                            all_matches = self.store.search(combined_text, n_results=5)
                            for alt_match in all_matches[1:]:
                                alt_filename = alt_match['metadata']['filename']
                                alt_distance = alt_match['distance']
                                if alt_distance < DISTANCE_THRESHOLD and not self._is_recently_played(alt_filename):
                                    self.logger.info(f"[ALT] Using alternative match: {alt_match['metadata'].get('title', alt_filename)[:40]} (dist: {alt_distance:.2f})")
                                    top_match = alt_match
                                    filename = alt_filename
                                    distance = alt_distance
                                    found_alternative = True
                                    break
                            
                            if not found_alternative:
                                self.logger.info(f"[SKIP] No alternative ads available, continuing to listen")
                                continue
                        
                        if distance < self.confidence_threshold:
                            title = top_match['metadata'].get('title', filename)
                            self.logger.info(f"Ad match found: {title[:60]} (dist: {distance:.2f})")
                            
                            pending_ad = filename
                            self.logger.info(f"[PENDING] Now waiting for silence before triggering: {filename}")
                            
                            audio_buffer = []
                            current_samples = 0
                        else:
                            self.logger.info(f"Match ignored: Distance {distance:.2f} >= Config Threshold {self.confidence_threshold}")
                else:
                    if pending_ad:
                        self.logger.info(f"[SILENCE] No speech detected, triggering ad: {pending_ad}")
                        self._trigger_ad(pending_ad)
                        
                        # Reset state
                        pending_ad = None
                        rolling_transcript = []
                        audio_buffer = []
                        current_samples = 0
                        
                        # Engine will be paused by _trigger_ad, loop will wait
                    else:
                        self.logger.debug("[SILENCE] No speech, no pending ad, continuing...")
            
            if self.stop_event.is_set():
                self.logger.info("Stop event detected in main loop, exiting")
                break
            
            time.sleep(0.01)

    def _trigger_ad(self, filename: str):
        """Trigger ad and pause listening"""
        self.logger.info(f"Triggering Ad: {filename}")
        
        # Track this ad as recently played
        self.recently_played[filename] = time.time()
        
        # Pause listening BEFORE triggering callback
        self.pause()
        
        if self.on_ad_trigger:
            try:
                self.on_ad_trigger(filename)
            except Exception as e:
                self.logger.error(f"Error in ad trigger callback: {e}")
        
        self.logger.info(f"Ad triggered, waiting for video to end before resuming...")