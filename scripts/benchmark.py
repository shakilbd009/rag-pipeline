"""Benchmark runner for RAG pipeline comparison."""

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import List

import numpy as np

from src.chunking.strategies import ChunkingRegistry
from src.embedding.models import EmbeddingRegistry
from src.generation.llm import OpenAIGenerator
from src.pipeline import RAGPipeline
from src.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from src.retrieval.vector_store import WeaviateStore


@dataclass
class BenchmarkResult:
    """Result from a single benchmark run."""
    chunking_strategy: str
    embedding_model: str
    use_reranker: bool
    query: str
    latency_ms: float
    answer: str
    num_chunks_retrieved: int
    num_chunks_used: int


def load_test_queries(path: str) -> List[str]:
    """Load test queries from file."""
    with open(path, 'r') as f:
        data = json.load(f)
    return data.get('queries', [])


def run_benchmark(
    chunking_name: str,
    embedding_name: str,
    use_reranker: bool,
    queries: List[str],
    documents: List[str]
) -> List[BenchmarkResult]:
    """Run benchmark with specific configuration."""
    
    # Initialize components
    chunking = ChunkingRegistry.get(chunking_name)
    embedding = EmbeddingRegistry.get(embedding_name)
    vector_store = WeaviateStore()
    reranker = CrossEncoderReranker() if use_reranker else NoOpReranker()
    generator = OpenAIGenerator()
    
    # Create pipeline
    pipeline = RAGPipeline(
        chunking_strategy=chunking,
        embedding_model=embedding,
        vector_store=vector_store,
        reranker=reranker,
        generator=generator,
        top_k_retrieval=20,
        top_k_rerank=5
    )
    
    # Index documents
    print(f"Indexing {len(documents)} documents...")
    for i, doc in enumerate(documents):
        pipeline.index_document(doc, source=f"doc_{i}")
    
    # Run queries
    results = []
    latencies = []
    
    print(f"Running {len(queries)} queries...")
    for query in queries:
        result = pipeline.query(query)
        latencies.append(result.latency_ms)
        
        results.append(BenchmarkResult(
            chunking_strategy=chunking_name,
            embedding_model=embedding_name,
            use_reranker=use_reranker,
            query=query,
            latency_ms=result.latency_ms,
            answer=result.answer,
            num_chunks_retrieved=len(result.retrieved_chunks),
            num_chunks_used=len(result.reranked_chunks)
        ))
    
    # Calculate P95
    p95 = np.percentile(latencies, 95)
    print(f"  P95 latency: {p95:.2f}ms")
    
    pipeline.close()
    return results


def main():
    parser = argparse.ArgumentParser(description="Run RAG benchmark")
    parser.add_argument("--chunking", default="fixed,semantic", help="Chunking strategies")
    parser.add_argument("--embeddings", default="openai", help="Embedding models")
    parser.add_argument("--rerank", action="store_true", help="Use reranker")
    parser.add_argument("--queries", default="data/test_queries.json", help="Test queries file")
    parser.add_argument("--docs", default="data/documents.json", help="Documents file")
    parser.add_argument("--output", default="benchmark_results.json", help="Output file")
    
    args = parser.parse_args()
    
    # Parse strategies
    chunking_strategies = [s.strip() for s in args.chunking.split(",")]
    embedding_models = [m.strip() for m in args.embeddings.split(",")]
    
    # Load test data
    queries = load_test_queries(args.queries) if os.path.exists(args.queries) else [
        "What is retrieval-augmented generation?",
        "How does vector search work?",
    ]
    
    # Sample documents (in practice, load from file)
    documents = [
        "Retrieval-augmented generation (RAG) is a technique that enhances large language models by retrieving relevant information from external knowledge sources.",
        "Vector search uses embeddings to find semantically similar documents in a high-dimensional space.",
    ]
    
    # Run benchmarks
    all_results = []
    
    for chunking in chunking_strategies:
        for embedding in embedding_models:
            print(f"\nBenchmarking: {chunking} + {embedding} (rerank={args.rerank})")
            try:
                results = run_benchmark(
                    chunking, embedding, args.rerank, queries, documents
                )
                all_results.extend(results)
            except Exception as e:
                print(f"  Error: {e}")
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump([asdict(r) for r in all_results], f, indent=2)
    
    print(f"\nResults saved to {args.output}")
    
    # Summary
    print("\n=== Summary ===")
    by_config = {}
    for r in all_results:
        key = f"{r.chunking_strategy} + {r.embedding_model} (rerank={r.use_reranker})"
        if key not in by_config:
            by_config[key] = []
        by_config[key].append(r.latency_ms)
    
    for config, latencies in by_config.items():
        p95 = np.percentile(latencies, 95)
        mean = np.mean(latencies)
        print(f"{config}: mean={mean:.2f}ms, p95={p95:.2f}ms")


if __name__ == "__main__":
    main()
