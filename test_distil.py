"""
Quick test script to verify distil-whisper integration.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from adlocal.pipeline.distil_transcribe import DistilWhisperTranscriber
from adlocal.core.config import Config

def test_distil_whisper():
    print("Testing DistilWhisperTranscriber...")
    
    # Create transcriber
    transcriber = DistilWhisperTranscriber()
    
    # Load model
    print("\nLoading model...")
    transcriber.load_model()
    
    # Test with a sample audio file if available
    temp_dir = Path("temp/audio")
    if temp_dir.exists():
        audio_files = list(temp_dir.glob("*.wav"))
        if audio_files:
            print(f"\nTesting with: {audio_files[0].name}")
            result = transcriber.transcribe(audio_files[0])
            if result:
                print(f"\nTranscription: {result['text']}")
                print(f"Segments: {len(result.get('segments', []))}")
            else:
                print("Transcription failed!")
        else:
            print("\nNo audio files found in temp/audio/")
    else:
        print("\nNo temp/audio directory found")
    
    print("\n✅ Test complete!")

if __name__ == "__main__":
    test_distil_whisper()
