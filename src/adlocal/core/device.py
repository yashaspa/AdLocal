"""
Device Detection Utilities

Auto-detects the best available compute device for ML models.
Supports: Apple Silicon (mps), NVIDIA GPUs (cuda), and CPU fallback.
"""
import platform
import logging

logger = logging.getLogger(__name__)


def detect_device() -> str:
    """
    Auto-detect the best available device for ML inference.
    
    Returns:
        str: Device name - "mps", "cuda", or "cpu"
    """
    # Check for Apple Silicon (M1/M2/M3)
    if platform.system() == "Darwin":  # macOS
        try:
            import torch
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                logger.info("Detected Apple Silicon - using MPS device")
                return "mps"
        except ImportError:
            pass
        
        # Check processor for Apple Silicon without torch
        try:
            machine = platform.machine()
            if machine == "arm64":
                logger.info("Detected Apple Silicon (arm64) - using MPS device")
                return "mps"
        except:
            pass
    
    # Check for NVIDIA CUDA
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"Detected NVIDIA GPU ({gpu_name}) - using CUDA device")
            return "cuda"
    except ImportError:
        pass
    
    # Fallback to CPU
    logger.info("No GPU detected - using CPU device")
    return "cpu"


def get_whisper_device() -> str:
    """
    Get the appropriate device name for faster-whisper.
    
    faster-whisper uses different naming:
    - "cpu" for CPU
    - "cuda" for NVIDIA GPU
    - Note: MPS is not directly supported, falls back to CPU
    
    Returns:
        str: Device name compatible with faster-whisper
    """
    device = detect_device()
    
    # faster-whisper doesn't support MPS, use CPU on Apple Silicon
    if device == "mps":
        logger.info("faster-whisper doesn't support MPS, using CPU")
        return "cpu"
    
    return device
