"""RAG Pipeline orchestrator."""

import time
from dataclasses import dataclass
from typing import List, Optional

from src.chunking.strategies import Chunk, ChunkingStrategy
from src.embedding.models import EmbeddingModel
from src.generation.llm import GenerationResult, LLMGenerator
from src.retrieval.reranker import RerankedChunk
from src.retrieval.vector_store import RetrievedChunk, WeaviateStore


@dataclass
class RAGResult:
    """Complete result from RAG pipeline."""
    query: str
    answer: str
    retrieved_chunks: List[RetrievedChunk]
    reranked_chunks: List[RerankedChunk]
    generation: GenerationResult
    latency_ms: float
    
    @property
    def p95_latency(self) -> float:
        """Get total latency."""
        return self.latency_ms


class RAGPipeline:
    """End-to-end RAG pipeline."""
    
    def __init__(
        self,
        chunking_strategy: ChunkingStrategy,
        embedding_model: EmbeddingModel,
        vector_store: WeaviateStore,
        reranker,
        generator: LLMGenerator,
        top_k_retrieval: int = 20,
        top_k_rerank: int = 5
    ):
        """Initialize RAG pipeline.
        
        Args:
            chunking_strategy: Strategy for document chunking
            embedding_model: Model for text embeddings
            vector_store: Vector database store
            reranker: Reranker for retrieved chunks
            generator: LLM for answer generation
            top_k_retrieval: Number of chunks to retrieve from vector store
            top_k_rerank: Number of chunks after reranking
        """
        self.chunking_strategy = chunking_strategy
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.reranker = reranker
        self.generator = generator
        self.top_k_retrieval = top_k_retrieval
        self.top_k_rerank = top_k_rerank
    
    def index_document(self, text: str, source: str = "") -> int:
        """Index a document into the pipeline.
        
        Args:
            text: Document text content
            source: Document source identifier
        
        Returns:
            Number of chunks indexed
        """
        # Chunk the document
        chunks = self.chunking_strategy.chunk(text, source)
        
        if not chunks:
            return 0
        
        # Embed chunks
        embeddings = self.embedding_model.embed([c.text for c in chunks])
        
        # Store in vector DB
        self.vector_store.add_chunks(chunks, embeddings)
        
        return len(chunks)
    
    def query(self, query_text: str) -> RAGResult:
        """Query the RAG pipeline.
        
        Args:
            query_text: User query
        
        Returns:
            RAG result with answer and metadata
        """
        start_time = time.time()
        
        # Embed query
        query_embedding = self.embedding_model.embed([query_text])[0]
        
        # Retrieve from vector store
        retrieved = self.vector_store.search(
            query_embedding,
            top_k=self.top_k_retrieval
        )
        
        # Rerank
        reranked = self.reranker.rerank(
            query_text,
            retrieved,
            top_k=self.top_k_rerank
        )
        
        # Generate answer
        generation = self.generator.generate(query_text, reranked)
        
        total_latency_ms = (time.time() - start_time) * 1000
        
        return RAGResult(
            query=query_text,
            answer=generation.answer,
            retrieved_chunks=retrieved,
            reranked_chunks=reranked,
            generation=generation,
            latency_ms=total_latency_ms
        )
    
    def close(self):
        """Close resources."""
        self.vector_store.close()
