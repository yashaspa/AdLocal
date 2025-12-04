import subprocess
import shutil
import time
from pathlib import Path
from typing import Optional
from ..core.config import Config
from ..core.logger import LoggerMixin

class AdPlayer(LoggerMixin):
    def __init__(self):
        self.config = Config()
        self.media_dir = Path(self.config.get("paths.media_dir"))
        self.player_cmd = self._detect_player()

    def _detect_player(self) -> str:
        """Detect available video player"""
        # macOS
        if shutil.which("open"):
            return "open"
        # Linux
        if shutil.which("xdg-open"):
            return "xdg-open"
        # Windows
        if shutil.which("start"):
            return "start"
        # Fallback
        if shutil.which("vlc"):
            return "vlc"
        if shutil.which("mpv"):
            return "mpv"
            
        self.logger.warning("No suitable video player found")
        return ""

    def play(self, filename: str) -> bool:
        """Play video file"""
        video_path = self._find_video(filename)
        if not video_path:
            self.logger.error(f"Video not found: {filename}")
            return False

        if not self.player_cmd:
            self.logger.error("No video player configured")
            return False

        try:
            self.logger.info(f"Playing ad: {video_path.name}")
            
            cmd = [self.player_cmd, str(video_path)]
            
            # macOS 'open' needs -g to not steal focus completely, but we might want focus
            if self.player_cmd == "open":
                cmd.append("-g") 

            subprocess.Popen(cmd)
            return True
            
        except Exception as e:
            self.logger.error(f"Playback error: {e}")
            return False

    def _find_video(self, filename_stem: str) -> Optional[Path]:
        """Find video file by stem (ignoring extension from transcript filename)"""
        # Remove .wav.json or .json suffix if present
        stem = filename_stem.replace(".json", "").replace(".wav", "").replace(".mp3", "")
        
        # Search for video with that stem
        for ext in [".mp4", ".mkv", ".mov"]:
            path = self.media_dir / (stem + ext)
            if path.exists():
                return path
        return None
