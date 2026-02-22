"""Weaviate vector store integration."""

import os
import uuid
from dataclasses import dataclass
from typing import List, Optional

import weaviate
from weaviate.classes.config import Configure, Property, DataType

from src.chunking.strategies import Chunk
from src.embedding.models import Embedding


@dataclass
class RetrievedChunk:
    """A chunk retrieved from vector search."""
    chunk: Chunk
    score: float
    embedding_model: str


class WeaviateStore:
    """Weaviate vector store for document chunks."""
    
    def __init__(self, host: str = None, port: int = 8080, grpc_port: int = 50051):
        """Initialize Weaviate connection."""
        host = host or os.getenv("WEAVIATE_HOST", "localhost")
        
        self.client = weaviate.connect_to_custom(
            http_host=host,
            http_port=port,
            http_secure=False,
            grpc_host=host,
            grpc_port=grpc_port,
            grpc_secure=False,
        )
        self._collection_name = "DocumentChunk"
    
    def _get_collection(self, embedding_model: str, dimensions: int):
        """Get or create collection for specific embedding model."""
        collection_name = f"{self._collection_name}_{embedding_model}"
        
        # Check if collection exists
        if not self.client.collections.exists(collection_name):
            self.client.collections.create(
                name=collection_name,
                vector_index_config=Configure.VectorIndex.hnsw(
                    dynamic_ef_factor=8,
                    ef=64,
                    ef_construction=128,
                    max_connections=64,
                    quantizer=Configure.VectorIndex.Quantizer.bq()
                ),
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="source", data_type=DataType.TEXT),
                    Property(name="chunk_index", data_type=DataType.INT),
                    Property(name="start_char", data_type=DataType.INT),
                    Property(name="end_char", data_type=DataType.INT),
                ]
            )
        
        return self.client.collections.get(collection_name)
    
    def add_chunks(self, chunks: List[Chunk], embeddings: List[Embedding]) -> None:
        """Add chunks with embeddings to the store."""
        if not chunks or not embeddings:
            return
        
        # Group by embedding model
        model_groups = {}
        for chunk, embedding in zip(chunks, embeddings):
            model = embedding.model
            if model not in model_groups:
                model_groups[model] = {
                    "chunks": [],
                    "embeddings": [],
                    "dimensions": embedding.dimensions
                }
            model_groups[model]["chunks"].append(chunk)
            model_groups[model]["embeddings"].append(embedding)
        
        # Insert each model group
        for model, data in model_groups.items():
            collection = self._get_collection(model, data["dimensions"])
            
            with collection.batch.dynamic() as batch:
                for chunk, embedding in zip(data["chunks"], data["embeddings"]):
                    batch.add_object(
                        properties={
                            "text": chunk.text,
                            "source": chunk.source,
                            "chunk_index": chunk.index,
                            "start_char": chunk.start_char,
                            "end_char": chunk.end_char,
                        },
                        vector=embedding.vector.tolist()
                    )
    
    def search(
        self,
        query_embedding: Embedding,
        top_k: int = 10,
        filters: Optional[dict] = None
    ) -> List[RetrievedChunk]:
        """Search for similar chunks."""
        collection = self._get_collection(
            query_embedding.model,
            query_embedding.dimensions
        )
        
        # Build query
        query = collection.query.near_vector(
            near_vector=query_embedding.vector.tolist(),
            limit=top_k,
            return_metadata=["distance"]
        )
        
        results = []
        for obj in query.objects:
            chunk = Chunk(
                text=obj.properties["text"],
                source=obj.properties["source"],
                index=obj.properties["chunk_index"],
                start_char=obj.properties["start_char"],
                end_char=obj.properties["end_char"]
            )
            # Convert distance to similarity score (1 - normalized_distance)
            distance = obj.metadata.distance
            score = 1.0 - distance
            
            results.append(RetrievedChunk(
                chunk=chunk,
                score=score,
                embedding_model=query_embedding.model
            ))
        
        return results
    
    def count(self, embedding_model: str, dimensions: int) -> int:
        """Count total chunks in collection."""
        collection = self._get_collection(embedding_model, dimensions)
        return collection.aggregate.over_all().total_count
    
    def close(self):
        """Close Weaviate connection."""
        self.client.close()
