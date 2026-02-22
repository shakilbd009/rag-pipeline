"""Embedding model implementations."""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Literal

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class Embedding:
    """An embedding vector with metadata."""
    vector: np.ndarray
    model: str
    dimensions: int


class EmbeddingModel(ABC):
    """Abstract base class for embedding models."""
    
    name: str
    dimensions: int
    
    @abstractmethod
    def embed(self, texts: List[str]) -> List[Embedding]:
        """Embed a list of texts."""
        pass


class OpenAIEmbedding(EmbeddingModel):
    """OpenAI text-embedding-3-small model."""
    
    name = "openai"
    dimensions = 1536
    
    def __init__(self, model: str = "text-embedding-3-small", api_key: str = None):
        from openai import OpenAI
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY env var.")
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        # text-embedding-3-small is 1536, text-embedding-3-large is 3072
        self.dimensions = 1536 if "small" in model else 3072
    
    def embed(self, texts: List[str]) -> List[Embedding]:
        """Embed texts using OpenAI API."""
        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [
            Embedding(
                vector=np.array(item.embedding),
                model=self.name,
                dimensions=self.dimensions
            )
            for item in response.data
        ]


class BGEEmbedding(EmbeddingModel):
    """BAAI/bge-base-en-v1.5 model (local)."""
    
    name = "bge"
    dimensions = 768
    
    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    def embed(self, texts: List[str]) -> List[Embedding]:
        """Embed texts using BGE model."""
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        return [
            Embedding(
                vector=vector,
                model=self.name,
                dimensions=self.dimensions
            )
            for vector in embeddings
        ]


class E5Embedding(EmbeddingModel):
    """intfloat/e5-base-v2 model (local)."""
    
    name = "e5"
    dimensions = 768
    
    def __init__(self, model_name: str = "intfloat/e5-base-v2"):
        self.model_name = model_name
        self._model = None
    
    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model
    
    def embed(self, texts: List[str]) -> List[Embedding]:
        """Embed texts using E5 model."""
        # E5 requires "passage: " prefix for documents
        formatted_texts = [f"passage: {t}" for t in texts]
        embeddings = self.model.encode(formatted_texts, convert_to_numpy=True)
        return [
            Embedding(
                vector=vector,
                model=self.name,
                dimensions=self.dimensions
            )
            for vector in embeddings
        ]


class EmbeddingRegistry:
    """Registry of available embedding models."""
    
    _models = {
        "openai": OpenAIEmbedding,
        "bge": BGEEmbedding,
        "e5": E5Embedding,
    }
    
    @classmethod
    def get(cls, name: str, **kwargs) -> EmbeddingModel:
        """Get an embedding model by name."""
        if name not in cls._models:
            raise ValueError(f"Unknown embedding model: {name}. Available: {list(cls._models.keys())}")
        return cls._models[name](**kwargs)
    
    @classmethod
    def list(cls) -> List[str]:
        """List available model names."""
        return list(cls._models.keys())
