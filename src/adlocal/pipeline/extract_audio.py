import subprocess
import imageio_ffmpeg
from pathlib import Path
from typing import Optional
from ..core.config import Config
from ..core.logger import LoggerMixin

class AudioExtractor(LoggerMixin):
    def __init__(self):
        self.config = Config()
        self.media_dir = Path(self.config.get("paths.media_dir"))
        self.temp_dir = Path(self.config.get("paths.temp_dir", "temp/audio"))
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        self.audio_format = self.config.get("preprocessing.audio_format", "wav")
        self.sample_rate = self.config.get("preprocessing.sample_rate", 16000)
        
        self.ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    def extract_audio(self, video_path: Path) -> Optional[Path]:
        """Extract audio from video file using ffmpeg directly"""
        try:
            audio_filename = video_path.stem + f".{self.audio_format}"
            audio_path = self.temp_dir / audio_filename

            if audio_path.exists():
                self.logger.info(f"Audio already extracted: {audio_filename}")
                return audio_path

            self.logger.info(f"Extracting audio from: {video_path.name}")
            
            cmd = [
                self.ffmpeg_exe,
                "-y",
                "-i", str(video_path),
                "-vn",
                "-acodec", "pcm_s16le" if self.audio_format == 'wav' else "copy",
                "-ar", str(self.sample_rate),
                "-ac", "1",
                str(audio_path)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True
            )
            
            if result.returncode != 0:
                self.logger.error(f"FFmpeg failed: {result.stderr}")
                return None

            self.logger.info(f"Saved audio: {audio_filename}")
            return audio_path

        except Exception as e:
            self.logger.error(f"Error extracting audio: {e}")
            return None

    def process_all(self):
        """Process all videos in media directory"""
        videos = list(self.media_dir.glob("*.mp4"))
        videos.extend(self.media_dir.glob("*.mkv"))
        
        self.logger.info(f"Found {len(videos)} videos")
        
        for video in videos:
            self.extract_audio(video)
