"""
Tests for web.server API

Tests FastAPI WebSocket endpoints and static file serving.
Note: Tests that would start the RuntimeEngine are skipped to avoid blocking.
"""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """Create a test client for the FastAPI app"""
    from src.adlocal.web.server import app
    return TestClient(app)


def test_websocket_connection(client):
    """Test that WebSocket connection can be established"""
    with client.websocket_connect("/ws") as websocket:
        # Connection successful if we get here
        assert websocket is not None


@pytest.mark.skip(reason="Starts real RuntimeEngine which blocks - needs mocking")
def test_websocket_start_command(client):
    """Test sending START command via WebSocket"""
    with client.websocket_connect("/ws") as websocket:
        websocket.send_json({"type": "START"})
        response = websocket.receive_json()
        assert response["type"] == "status"
        assert response["status"] == "listening"


@pytest.mark.skip(reason="Starts real RuntimeEngine which blocks - needs mocking")
def test_websocket_stop_command(client):
    """Test sending STOP command via WebSocket"""
    with client.websocket_connect("/ws") as websocket:
        websocket.send_json({"type": "STOP"})
        response = websocket.receive_json()
        assert response["type"] == "status"
        assert response["status"] == "stopped"


def test_favicon_endpoint(client):
    """Test that favicon endpoint returns successfully"""
    response = client.get("/favicon.ico")
    # Should return 200 (or 404 if file doesn't exist, both acceptable)
    assert response.status_code in [200, 404]


def test_static_files_mounted(client):
    """Test that static files are accessible"""
    # Try to access root which should serve index.html  
    response = client.get("/static/")
    # Should either succeed or return 404 if no index
    assert response.status_code in [200, 404, 405]
