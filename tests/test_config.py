"""
Tests for core.config module

Tests configuration loading, defaults, and the singleton pattern.
"""
import pytest
from src.adlocal.core.config import Config


def test_config_loads_defaults():
    """Test that Config loads default values"""
    config = Config()
    assert config.get("preprocessing.sample_rate") == 16000
    assert config.get("models.distil_whisper.model_id") == "distil-whisper/distil-large-v3"


def test_config_get_with_dot_notation():
    """Test Config.get() with nested keys using dot notation"""
    config = Config()
    sample_rate = config.get("preprocessing.sample_rate")
    assert sample_rate == 16000
    assert isinstance(sample_rate, int)


def test_config_get_with_default():
    """Test Config.get() returns default for non-existent keys"""
    config = Config()
    result = config.get("nonexistent.key", "default_value")
    assert result == "default_value"


def test_config_singleton_pattern():
    """Test that Config follows singleton pattern"""
    config1 = Config()
    config2 = Config()
    assert config1 is config2  # Same instance


def test_config_all_property():
    """Test that Config.all returns complete config dict"""
    config = Config()
    all_config = config.all
    assert isinstance(all_config, dict)
    assert "models" in all_config
    assert "preprocessing" in all_config
    assert "paths" in all_config


def test_config_device_is_valid():
    """Test that device detection sets a valid device"""
    config = Config()
    device = config.get("models.distil_whisper.device")
    assert device in ["auto", "cpu", "cuda", "mps"]  # Valid devices
