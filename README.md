# AdLocal

**AdLocal** is a real-time advertisement targeting system that listens to conversations, transcribes audio, and matches relevant ads using hybrid search (BM25 + semantic embeddings). All processing happens locally on your machine - no data is sent to external servers. 

In simple terms, AdLocal listens to your conversations through your microphone and automatically plays relevant commercials based on what you're talking about. For example, if you mention "I'm hungry for tacos," it might play a Taco Bell ad.

## Features

- **100% Local Inference**: All AI models run on your machine - no cloud APIs, no data sharing, complete privacy
- **Real-time Audio Capture**: Continuous microphone monitoring for conversation detection
- **Speech Transcription**: Uses faster-whisper (optimized Whisper implementation)
- **Hybrid Search**: Combines BM25 keyword matching with semantic embeddings (nomic-embed-text)
- **Ad Matching**: Intelligently matches conversations to relevant advertisements
- **Web Interface**: Clean, modern UI for controlling the system
- **WebSocket Communication**: Real-time updates between backend and frontend

## Architecture

```mermaid
graph LR
    A[Microphone] -->|Continuous| B[Audio Capture]
    B -->|Pause during ad| B
    B --> C[Transcription<br/>Whisper]
    C --> D[Hybrid Search<br/>BM25 + Embeddings]
    D --> E[Ad Matching]
    E -->|Pause mic| F[Web UI<br/>Video Playback]
    F -->|Resume mic| B
    
    G[Ad Videos] --> H[Preprocessing]
    H --> I[Embeddings<br/>nomic-embed-text]
    I --> D
```

### Key Features

- **Continuous Listening**: The engine runs continuously until manually stopped
- **Pause/Resume**: Audio capture automatically pauses during ad playback and resumes when the video ends
- **Same-Ad Prevention**: Won't play the same ad twice within 2 minutes
- **Smart Filtering**: Ignores filler words and requires meaningful speech before matching

### Components

- **Core**: Configuration management and logging
- **Pipeline**: Audio preprocessing, transcription, and embedding generation
- **Runtime**: Real-time audio capture and ad matching engine
- **Web**: FastAPI server with WebSocket support and static UI

## Requirements

- Python 3.11+
- Microphone access
- ~2GB RAM for Whisper model
- ~500MB storage for models (auto-downloaded)

### Platform-Specific Requirements

**macOS:**
- FFmpeg: `brew install ffmpeg`
- No additional setup needed

**Windows:**
- FFmpeg: Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH
- Visual C++ Build Tools may be required for some packages

**Linux (Ubuntu/Debian):**
```bash
sudo apt update
sudo apt install ffmpeg portaudio19-dev python3-dev build-essential
```

**Note**: The system automatically detects the best compute device:
- Apple Silicon Macs → CPU (faster-whisper doesn't support MPS)
- NVIDIA GPU → CUDA (if available)
- Otherwise → CPU

## Installation


### Using uv (Recommended - Fast)

```bash
# Clone the repository
git clone https://github.com/yashaspa/AdLocal.git
cd AdLocal

# Install with uv
uv pip install -e .
```

### Using pip (Alternative)

```bash
# Clone the repository
git clone https://github.com/yourusername/AdLocal.git
cd AdLocal

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .
```


## Data Setup

### 1. Add Advertisement Videos

Place your advertisement video files in `data/media/`:

```bash
data/media/
├── nike_running_shoes_30s.mp4
├── apple_iphone_ad.mp4
└── coca_cola_summer.mp4
```

Supported formats: MP4, MP3, WAV

### 2. Configure Brand Metadata (Optional)

Edit `data/brand_metadata.yaml` to add context for better matching:

```yaml
Nike: "athletic shoes running sports fitness performance"
Apple: "technology smartphone innovation premium devices"
```

### 3. First Run

On first run, the system will automatically:
- Download Whisper model (~140MB)
- Download embedding model (~500MB)
- Process your ads and generate embeddings
- Build search indexes

This may take 5-10 minutes depending on the number of ads.

## Usage

### Start the Web Server

```bash
# From repository root
python -m adlocal.web.server
```


The web interface will be available at `http://localhost:8000`

### Using the Web UI

1. **Click the microphone icon** to start listening
2. **Speak naturally** - the system transcribes in real-time
3. **Relevant ads play automatically** when detected
4. **System continues listening** after each ad - no need to click again
5. **Click the microphone** to stop listening completely

**Note**: The microphone automatically pauses while ads play and resumes when they finish. You can skip ads by dragging the video progress bar to the end.

### Programmatic Usage (Python API)

If you want to use AdLocal in your own Python scripts:

```python
from adlocal.runtime.engine import RuntimeEngine

# Create engine with callback
def on_ad(filename):
    print(f"Ad triggered: {filename}")

engine = RuntimeEngine(on_ad_trigger=on_ad)

# Start listening
engine.start()

# Pause listening (e.g., during ad playback)
engine.pause()

# Resume listening (e.g., after ad finishes)
engine.resume()

# Stop completely when done
engine.stop()
```

## Configuration

Configuration is managed via `adlocal.core.config.Config`. Key settings:

| Setting | Default | Description |
|---------|---------|-------------|
| `preprocessing.sample_rate` | 16000 | Audio sample rate (Hz) |
| `models.whisper.model_size` | "base" | Whisper model: tiny/base/small/medium |
| `models.whisper.device` | auto-detected | Device: cpu/cuda (auto-detected) |
| `runtime.confidence_threshold` | 0.8 | Minimum confidence for ad matching (0-1) |
| `runtime.silence_threshold` | 0.05 | RMS amplitude threshold for silence detection |
| `paths.media_dir` | "data/media" | Advertisement video directory |

## Testing

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest tests/test_config.py
```

## Troubleshooting


**Audio not capturing:**
- Check microphone permissions
- Verify `sounddevice` can access your mic: `python -c "import sounddevice; print(sounddevice.query_devices())"`

**Models not downloading:**
- Check internet connection
- Models download to `~/.cache/huggingface/` and `~/.cache/whisper/`


## Project Structure

```
AdLocal/
├── src/adlocal/
│   ├── core/          # Config and logging
│   ├── pipeline/      # Audio processing and transcription
│   ├── runtime/       # Real-time capture and matching
│   └── web/           # FastAPI server and UI
├── data/
│   ├── media/         # Ad videos (user-provided)
│   ├── embeddings/    # Generated embeddings
│   └── db/            # Vector database
├── pyproject.toml
├── uv.lock
└── README.md
```


## Technology Stack

- **Backend**: Python 3.11, FastAPI, WebSockets
- **Audio**: sounddevice, faster-whisper
- **ML/AI**: sentence-transformers, ChromaDB, rank-bm25
- **Frontend**: Vanilla JS, HTML5, CSS3


## License

Copyright (c) 2025 Yashas Acharya - All Rights Reserved

This software may not be used, copied, modified, or distributed without prior written permission.

## Why I Built This

This project was inspired by a scene from *Succession* where Tom tells Greg they can't use the phrase "We're listening" because [they're *actually* listening](https://www.youtube.com/watch?v=JCQhygMdFr4) to improve user experience. I thought: what if we could do that, but keep everything local?

The idea is to push ad personalization to its highest level while addressing the privacy, which is the biggest concern. By running all AI models locally on your machine, your conversations never leave your device. No data is sent to external servers, no cloud APIs are involved.

This could be useful for streaming services with ad-supported tiers. Instead of generic ads based on demographics or viewing history, it plays ads that respond to what you're actually talking about right here right now but everything stays on your machine.


## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) - Speech recognition
- [faster-whisper](https://github.com/guillaumekln/faster-whisper) - Optimized Whisper implementation
- [sentence-transformers](https://www.sbert.net/) - Semantic embeddings
- [ChromaDB](https://www.trychroma.com/) - Vector database

---


