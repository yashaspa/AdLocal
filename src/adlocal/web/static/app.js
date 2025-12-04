const micBtn = document.getElementById('mic-btn');
const micContainer = document.getElementById('mic-container');
const videoContainer = document.getElementById('video-container');
const videoPlayer = document.getElementById('ad-player');
const statusText = document.getElementById('status');

let isListening = false;
let ws = null;

function connectWebSocket() {
    ws = new WebSocket(`ws://${window.location.host}/ws`);

    ws.onopen = () => {
        console.log("Connected to WebSocket");
        statusText.textContent = "Click mic to start listening";
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.type === 'status') {
            if (data.status === 'listening') {
                isListening = true;
                micContainer.classList.add('listening');
                statusText.textContent = "Listening...";
            } else {
                isListening = false;
                micContainer.classList.remove('listening');
                statusText.textContent = "Click mic to start listening";
            }
        }

        if (data.type === 'ad_triggered') {
            playAd(data.filename);
        }
    };

    ws.onclose = () => {
        console.log("WebSocket closed, reconnecting in 2s...");
        isListening = false;
        micContainer.classList.remove('listening');
        statusText.textContent = "Reconnecting...";
        setTimeout(connectWebSocket, 2000);
    };

    ws.onerror = (error) => {
        console.error("WebSocket error:", error);
    };
}

// Initial connection
connectWebSocket();

micBtn.addEventListener('click', () => {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
        console.log("WebSocket not connected");
        return;
    }

    if (!isListening) {
        ws.send(JSON.stringify({ type: 'START' }));
    } else {
        ws.send(JSON.stringify({ type: 'STOP' }));
    }
});

function resumeListening() {
    console.log("Video ended/skipped, sending RESUME to server");

    // Hide video, show mic
    videoContainer.classList.add('hidden');
    micContainer.classList.remove('hidden');
    statusText.classList.remove('hidden');

    // Tell server to resume listening
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'RESUME' }));
    }
}

function playAd(filename) {
    console.log("Playing ad:", filename);

    // Hide mic, show video
    micContainer.classList.add('hidden');
    statusText.classList.add('hidden');
    videoContainer.classList.remove('hidden');

    // Convert filename to video path
    let videoFile = filename
        .replace('.wav', '.mp4')
        .replace('.json', '.mp4')
        .replace('.mp3', '.mp4');

    // Encode the filename to handle special characters
    videoPlayer.src = `/media/${encodeURIComponent(videoFile)}`;

    videoPlayer.play().catch(err => {
        console.error("Failed to play video:", err);
    });

    // Resume when video ends naturally
    videoPlayer.onended = () => {
        console.log("Video ended naturally");
        resumeListening();
    };

    // Handle video errors
    videoPlayer.onerror = () => {
        console.error("Video error:", videoPlayer.error);
        resumeListening();
    };
}

// Allow skipping by detecting when user seeks to the end
// This fires when the user drags the progress bar
videoPlayer.addEventListener('seeked', () => {
    // Check if user seeked to near the end (within 0.5 seconds)
    if (videoPlayer.currentTime >= videoPlayer.duration - 0.5) {
        console.log("User skipped to end of video");
        // The 'ended' event will fire shortly, which will call resumeListening
    }
});

// Also handle if user pauses and we want to provide a skip button in the future
// For now, just ensure the video container click doesn't interfere
videoContainer.addEventListener('click', (e) => {
    // Don't interfere with video controls
    if (e.target === videoPlayer) {
        return;
    }
});