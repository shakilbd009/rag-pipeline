"""Unit tests for chunking strategies."""

import pytest

from src.chunking.strategies import (
    ChunkingRegistry,
    FixedSizeChunking,
    SemanticChunking,
)


def test_fixed_size_chunking():
    text = "This is a test document. It has multiple sentences. Here is another one."
    chunker = FixedSizeChunking(chunk_size=50, chunk_overlap=10)
    chunks = chunker.chunk(text, source="test")
    
    assert len(chunks) > 0
    assert all(len(c.text) > 0 for c in chunks)
    assert all(c.source == "test" for c in chunks)
    # Check indices are sequential
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_semantic_chunking():
    text = "First sentence here. Second sentence here. Third sentence here. Fourth sentence here."
    chunker = SemanticChunking(max_chunk_size=100, min_chunk_size=20)
    chunks = chunker.chunk(text, source="test")
    
    assert len(chunks) > 0
    assert all(len(c.text) > 0 for c in chunks)


def test_chunking_registry():
    strategies = ChunkingRegistry.list()
    assert "fixed" in strategies
    assert "semantic" in strategies
    
    fixed = ChunkingRegistry.get("fixed")
    assert isinstance(fixed, FixedSizeChunking)
    
    semantic = ChunkingRegistry.get("semantic")
    assert isinstance(semantic, SemanticChunking)


def test_chunking_registry_unknown():
    with pytest.raises(ValueError):
        ChunkingRegistry.get("unknown")
