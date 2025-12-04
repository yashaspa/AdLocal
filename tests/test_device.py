"""
Tests for core.device module

Tests device detection for cross-platform compatibility.
"""
import pytest
from src.adlocal.core.device import detect_device, get_whisper_device


def test_detect_device_returns_valid_device():
    """Test that detect_device returns a valid device string"""
    device = detect_device()
    assert device in ["cpu", "cuda", "mps"]


def test_get_whisper_device_returns_valid_device():
    """Test that get_whisper_device returns cpu or cuda only"""
    device = get_whisper_device()
    # faster-whisper only supports cpu and cuda, not mps
    assert device in ["cpu", "cuda"]


def test_detect_device_on_apple_silicon(mocker):
    """Test device detection on Apple Silicon Macs"""
    mocker.patch('platform.system', return_value='Darwin')
    mocker.patch('platform.machine', return_value='arm64')
    
    device = detect_device()
    assert device == "mps"


def test_get_whisper_device_converts_mps_to_cpu(mocker):
    """Test that get_whisper_device converts mps to cpu"""
    mocker.patch('platform.system', return_value='Darwin')
    mocker.patch('platform.machine', return_value='arm64')
    
    # detect_device should return mps
    device = detect_device()
    assert device == "mps"
    
    # but get_whisper_device should convert to cpu
    whisper_device = get_whisper_device()
    assert whisper_device == "cpu"


def test_detect_device_fallback_to_cpu(mocker):
    """Test that device detection falls back to cpu when no GPU found"""
    mocker.patch('platform.system', return_value='Linux')
    
    # Mock torch to not be available
    mocker.patch.dict('sys.modules', {'torch': None})
    
    device = detect_device()
    assert device == "cpu"
