"""
Configuration Management for AdLocal

Provides a singleton Config class that manages application settings with 
sensible defaults. Configuration can be overridden by loading a YAML file.

Usage:
    from adlocal.core.config import Config
    
    config = Config()
    sample_rate = config.get("preprocessing.sample_rate", 16000)
"""
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from .device import get_whisper_device

class Config:
    _instance = None
    _config: Dict[str, Any] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(Config, cls).__new__(cls)
            cls._instance._load_defaults()
        return cls._instance

    def _load_defaults(self):
        # Auto-detect best device for the platform
        device = get_whisper_device()
        
        self._config = {
            "paths": {
                "media_dir": "data/media",
                "transcript_dir": "data/transcripts",
                "db_dir": "data/db",
                "logs_dir": "logs"
            },
            "models": {
                "distil_whisper": {
                    "model_id": "distil-whisper/distil-large-v3",
                    "device": "auto"  # auto, cpu, cuda, or mps
                },
                "embedding": {
                    "model_name": "all-MiniLM-L6-v2",
                    "device": device  # Auto-detected
                }
            },
            "preprocessing": {
                "audio_format": "wav",
                "sample_rate": 16000,
                "chunk_duration": 30
            },
            "runtime": {
                "confidence_threshold": 0.8,
                "silence_threshold": 0.05, # RMS amplitude
                "silence_duration": 0.5    # Seconds
            }
        }

    def load(self, config_path: str = "config.yaml"):
        """Load configuration from file, overriding defaults"""
        path = Path(config_path)
        if path.exists():
            try:
                with open(path, 'r') as f:
                    user_config = yaml.safe_load(f)
                    if user_config:
                        self._merge_config(user_config)
            except Exception as e:
                print(f"Warning: Could not load config file: {e}")

    def _merge_config(self, user_config: Dict[str, Any]):
        """Recursively merge dictionary"""
        for key, value in user_config.items():
            if key in self._config and isinstance(self._config[key], dict) and isinstance(value, dict):
                self._config[key].update(value)
            else:
                self._config[key] = value

    def get(self, key: str, default: Any = None) -> Any:
        """Get config value using dot notation (e.g. 'models.whisper.device')"""
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    @property
    def all(self) -> Dict[str, Any]:
        return self._config