"""
Tests for pipeline.embed VectorStore

Tests basic VectorStore functionality with in-memory ChromaDB.
Note: These tests don't require Ollama to be running.
"""
import pytest


def test_vectorstore_initialization():
    """Test that VectorStore can be initialized"""
    # Import here to avoid Ollama dependency issues
    try:
        from src.adlocal.pipeline.embed import VectorStore
        
        store = VectorStore()
        assert store is not None
        assert store.collection is not None
    except ImportError as e:
        pytest.skip(f"VectorStore dependencies not available: {e}")


def test_vectorstore_has_required_attributes():
    """Test that VectorStore has expected attributes"""
    try:
        from src.adlocal.pipeline.embed import VectorStore
        
        store = VectorStore()
        
        # Check for required attributes
        assert hasattr(store, 'collection')
        assert hasattr(store, 'documents_text')
        assert hasattr(store, 'documents_ids')
        assert hasattr(store, 'add_transcript')
        assert hasattr(store, 'search')
    except ImportError as e:
        pytest.skip(f"VectorStore dependencies not available: {e}")
