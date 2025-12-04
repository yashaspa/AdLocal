from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import uvicorn
import asyncio
import signal
import os
import json
from pathlib import Path
from ..runtime.engine import RuntimeEngine
from ..core.logger import setup_logger

logger = setup_logger("web_server")

# Global state
engine: RuntimeEngine = None
active_connections = []
main_loop: asyncio.AbstractEventLoop = None


async def broadcast(message: dict):
    """Broadcast message to all connected websocket clients"""
    logger.debug(f"Broadcasting message to {len(active_connections)} connections: {message.get('type')}")
    disconnected = []
    for connection in active_connections:
        try:
            await connection.send_json(message)
        except Exception as e:
            logger.warning(f"Failed to send message to connection: {e}")
            disconnected.append(connection)
    
    for conn in disconnected:
        if conn in active_connections:
            active_connections.remove(conn)


def on_ad_trigger(filename: str):
    """Callback from engine when ad is triggered."""
    logger.info(f"Ad trigger callback received: {filename}")
    
    if main_loop is None:
        logger.error("Main event loop not available!")
        return
    
    try:
        future = asyncio.run_coroutine_threadsafe(
            broadcast({
                "type": "ad_triggered",
                "filename": filename
            }),
            main_loop
        )
        future.result(timeout=5.0)
        logger.info(f"Successfully broadcast ad trigger: {filename}")
    except Exception as e:
        logger.error(f"Failed to broadcast ad trigger: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events"""
    global engine, main_loop
    
    logger.info("Web server starting up...")
    main_loop = asyncio.get_running_loop()
    
    engine = RuntimeEngine(on_ad_trigger=on_ad_trigger)
    logger.info("Runtime engine initialized successfully")
    
    yield
    
    logger.info("Web server shutting down...")
    if engine:
        logger.info("Stopping runtime engine...")
        engine.stop()
    main_loop = None
    logger.info("Web server shutdown complete")


app = FastAPI(lifespan=lifespan)

# Mount static files
static_dir = Path(__file__).parent / "static"
media_dir = Path("data/media")

from fastapi.responses import FileResponse

app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
app.mount("/media", StaticFiles(directory=str(media_dir)), name="media")


@app.get("/favicon.ico")
async def favicon():
    logger.debug("Favicon requested")
    return FileResponse(static_dir / "mic_minimal.png")


@app.get("/")
async def index():
    """Serve the main index page"""
    return FileResponse(static_dir / "index.html")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    logger.info("New WebSocket connection established")
    await websocket.accept()
    active_connections.append(websocket)
    logger.info(f"Total active connections: {len(active_connections)}")
    
    try:
        while True:
            data = await websocket.receive_text()
            message = json.loads(data)
            
            if message["type"] == "START":
                logger.info("Received START command from client")
                if engine:
                    engine.start()
                    await websocket.send_json({"type": "status", "status": "listening"})
                    logger.info("Sent listening status to client")
            
            elif message["type"] == "STOP":
                logger.info("Received STOP command from client")
                if engine:
                    engine.stop()
                    await websocket.send_json({"type": "status", "status": "stopped"})
                    logger.info("Sent stopped status to client")
            
            elif message["type"] == "RESUME":
                logger.info("Received RESUME command from client (video ended)")
                if engine:
                    engine.resume()
                    await websocket.send_json({"type": "status", "status": "listening"})
                    logger.info("Sent listening status to client after resume")
                    
    except WebSocketDisconnect:
        logger.info("WebSocket connection closed")
        if websocket in active_connections:
            active_connections.remove(websocket)
        logger.info(f"Remaining connections: {len(active_connections)}")
        if engine:
            logger.info("Stopping engine due to disconnect")
            engine.stop()
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        if websocket in active_connections:
            active_connections.remove(websocket)


def start():
    global engine
    
    logger.info("Starting AdLocal web server on http://0.0.0.0:8000")
    
    config = uvicorn.Config(
        app, 
        host="0.0.0.0", 
        port=8000,
        timeout_keep_alive=5,
        loop="asyncio"
    )
    server = uvicorn.Server(config)
    
    def force_exit(signum, frame):
        logger.info(f"Received signal {signum}, forcing shutdown...")
        if engine:
            try:
                engine.stop()
            except Exception as e:
                logger.error(f"Error stopping engine: {e}")
        logger.info("Forcing process exit...")
        os._exit(0)
    
    signal.signal(signal.SIGINT, force_exit)
    signal.signal(signal.SIGTERM, force_exit)
    
    try:
        server.run()
    except Exception as e:
        logger.error(f"Server error: {e}")
    finally:
        if engine:
            try:
                engine.stop()
            except:
                pass


if __name__ == "__main__":
    start()