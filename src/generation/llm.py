"""LLM generation module."""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from src.retrieval.reranker import RerankedChunk


@dataclass
class GenerationResult:
    """Result from LLM generation."""
    answer: str
    context_used: List[str]
    model: str
    tokens_used: int
    latency_ms: float


class LLMGenerator(ABC):
    """Abstract base class for LLM generators."""
    
    @abstractmethod
    def generate(
        self,
        query: str,
        context_chunks: List[RerankedChunk],
        max_tokens: int = 500
    ) -> GenerationResult:
        """Generate answer from query and context."""
        pass


class OpenAIGenerator(LLMGenerator):
    """OpenAI GPT-4/3.5 generator."""
    
    def __init__(self, model: str = "gpt-4o-mini", api_key: str = None):
        from openai import OpenAI
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var.")
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
    
    def generate(
        self,
        query: str,
        context_chunks: List[RerankedChunk],
        max_tokens: int = 500
    ) -> GenerationResult:
        """Generate answer using OpenAI."""
        import time
        
        # Build context
        context_text = "\n\n".join([
            f"[{i+1}] {rc.chunk.text}"
            for i, rc in enumerate(context_chunks)
        ])
        
        system_prompt = """You are a helpful assistant. Answer the user's question based only on the provided context. 
If the context doesn't contain enough information, say so. Cite sources using [1], [2], etc."""
        
        user_prompt = f"""Context:
{context_text}

Question: {query}

Answer:"""
        
        start_time = time.time()
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.3
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        return GenerationResult(
            answer=response.choices[0].message.content,
            context_used=[rc.chunk.text for rc in context_chunks],
            model=self.model,
            tokens_used=response.usage.total_tokens,
            latency_ms=latency_ms
        )


class LocalGenerator(LLMGenerator):
    """Local LLM generator (placeholder for Ollama, etc.)."""
    
    def __init__(self, model: str = "llama2"):
        self.model = model
        # TODO: Implement with Ollama or similar
        raise NotImplementedError("Local generator not yet implemented. Use OpenAIGenerator.")
    
    def generate(
        self,
        query: str,
        context_chunks: List[RerankedChunk],
        max_tokens: int = 500
    ) -> GenerationResult:
        pass
