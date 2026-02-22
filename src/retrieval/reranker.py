"""Reranking with cross-encoders."""

from dataclasses import dataclass
from typing import List

from sentence_transformers import CrossEncoder

from src.chunking.strategies import Chunk
from src.retrieval.vector_store import RetrievedChunk


@dataclass
class RerankedChunk:
    """A chunk after reranking."""
    chunk: Chunk
    original_score: float
    rerank_score: float
    embedding_model: str


class CrossEncoderReranker:
    """Cross-encoder reranker for retrieved chunks."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """Initialize cross-encoder reranker.
        
        Default model is small and fast (~6 layers).
        Options:
        - cross-encoder/ms-marco-MiniLM-L-6-v2: Fast, good quality
        - cross-encoder/ms-marco-MiniLM-L-12-v2: Better quality, slower
        - cross-encoder/ms-marco-electra-base: Best quality, slowest
        """
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            self._model = CrossEncoder(self.model_name)
        return self._model
    
    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 5
    ) -> List[RerankedChunk]:
        """Rerank chunks based on query relevance.
        
        Args:
            query: The search query
            chunks: Retrieved chunks from vector search
            top_k: Number of chunks to return after reranking
        
        Returns:
            Reranked chunks sorted by relevance score
        """
        if not chunks:
            return []
        
        # Prepare query-chunk pairs
        pairs = [(query, rc.chunk.text) for rc in chunks]
        
        # Get cross-encoder scores
        scores = self.model.predict(pairs)
        
        # Create reranked results
        reranked = []
        for rc, score in zip(chunks, scores):
            reranked.append(RerankedChunk(
                chunk=rc.chunk,
                original_score=rc.score,
                rerank_score=float(score),
                embedding_model=rc.embedding_model
            ))
        
        # Sort by rerank score (descending) and return top_k
        reranked.sort(key=lambda x: x.rerank_score, reverse=True)
        return reranked[:top_k]


class NoOpReranker:
    """Pass-through reranker (no reranking)."""
    
    def rerank(
        self,
        query: str,
        chunks: List[RetrievedChunk],
        top_k: int = 5
    ) -> List[RerankedChunk]:
        """Return chunks without reranking."""
        return [
            RerankedChunk(
                chunk=rc.chunk,
                original_score=rc.score,
                rerank_score=rc.score,
                embedding_model=rc.embedding_model
            )
            for rc in chunks[:top_k]
        ]
