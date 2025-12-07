import sys
from pathlib import Path
from ..core.logger import setup_logger
from ..pipeline.extract_audio import AudioExtractor
from ..pipeline.distil_transcribe import DistilWhisperTranscriber
from ..pipeline.embed import VectorStore

def main():
    logger = setup_logger("pipeline")
    logger.info("Starting preprocessing pipeline...")

    # 1. Extract Audio
    logger.info("--- Phase 1: Audio Extraction ---")
    extractor = AudioExtractor()
    extractor.process_all()

    # 2. Transcribe with distil-whisper (distil-large-v3)
    logger.info("--- Phase 2: Transcription ---")
    transcriber = DistilWhisperTranscriber()
    logger.info("Using DistilWhisperTranscriber (distil-large-v3)")
    transcriber.process_all()

    # 3. Embed
    logger.info("--- Phase 3: Embedding ---")
    store = VectorStore()
    store.process_all()

    logger.info("Pipeline completed successfully!")

if __name__ == "__main__":
    main()
