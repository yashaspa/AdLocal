"""
Shared pytest fixtures for AdLocal tests
"""
import pytest
from pathlib import Path


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create temporary data directory structure for tests"""
    data_dir = tmp_path / "data"
    (data_dir / "media").mkdir(parents=True)
    (data_dir / "transcripts").mkdir(parents=True)
    (data_dir / "db").mkdir(parents=True)
    (data_dir / "embeddings").mkdir(parents=True)
    return data_dir
