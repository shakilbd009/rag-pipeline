"""Benchmark runner for RAG pipeline comparison with RAGAS evaluation."""

import argparse
import json
import os
import time
import statistics
from dataclasses import asdict, dataclass
from typing import List, Dict, Any

import numpy as np

from src.chunking.strategies import ChunkingRegistry
from src.embedding.models import EmbeddingRegistry
from src.generation.llm import OpenAIGenerator
from src.pipeline import RAGPipeline
from src.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from src.retrieval.vector_store import WeaviateStore
from src.evaluation import evaluate_pipeline, TEST_QUERIES, get_sample_queries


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
    # RAGAS metrics
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0


def run_benchmark(
    chunking_name: str,
    embedding_name: str,
    use_reranker: bool,
    test_queries: List[Dict[str, Any]],
    documents: List[str]
) -> tuple[List[BenchmarkResult], Dict[str, Any]]:
    """Run benchmark with specific configuration.
    
    Returns:
        Tuple of (benchmark results, evaluation summary)
    """
    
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
    print(f"  Indexing {len(documents)} documents...")
    for i, doc in enumerate(documents):
        pipeline.index_document(doc, source=f"doc_{i}")
    
    # Run evaluation with RAGAS
    print(f"  Running RAGAS evaluation on {len(test_queries)} queries...")
    eval_results = evaluate_pipeline(pipeline, test_queries)
    
    # Build benchmark results from evaluation
    results = []
    latencies = []
    
    for item, eval_result in zip(test_queries, eval_results["results"]):
        query = item["query"]
        
        # Time the query
        start = time.perf_counter()
        response = pipeline.query(query)
        latency_ms = (time.perf_counter() - start) * 1000
        latencies.append(latency_ms)
        
        results.append(BenchmarkResult(
            chunking_strategy=chunking_name,
            embedding_model=embedding_name,
            use_reranker=use_reranker,
            query=query,
            latency_ms=latency_ms,
            answer=response.get("answer", ""),
            num_chunks_retrieved=len(response.get("retrieved_chunks", [])),
            num_chunks_used=len(response.get("reranked_chunks", [])),
            faithfulness=eval_result["faithfulness"],
            answer_relevancy=eval_result["answer_relevancy"],
            context_precision=eval_result["context_precision"],
            context_recall=eval_result["context_recall"]
        ))
    
    # Calculate P95
    p95 = np.percentile(latencies, 95)
    print(f"  P95 latency: {p95:.2f}ms | RAGAS overall: {eval_results['aggregate']['overall']:.3f}")
    
    pipeline.close()
    return results, eval_results["aggregate"]


def print_comparison_table(configs: Dict[str, Dict[str, Any]]):
    """Print formatted comparison table."""
    print("\n" + "="*100)
    print("BENCHMARK COMPARISON")
    print("="*100)
    
    # Header
    header = f"{'Configuration':<50} {'P95 (ms)':<12} {'RAGAS':<10} {'Faith':<8} {'Rel':<8} {'Prec':<8} {'Rec':<8}"
    print(header)
    print("-"*100)
    
    # Rows
    for config_name, data in configs.items():
        metrics = data["ragas"]
        row = (
            f"{config_name:<50} "
            f"{data['p95_latency']:<12.1f} "
            f"{metrics['overall']:<10.3f} "
            f"{metrics['faithfulness']:<8.3f} "
            f"{metrics['answer_relevancy']:<8.3f} "
            f"{metrics['context_precision']:<8.3f} "
            f"{metrics['context_recall']:<8.3f}"
        )
        print(row)
    
    print("="*100)
    
    # Best configs
    best_quality = max(configs.items(), key=lambda x: x[1]["ragas"]["overall"])
    best_speed = min(configs.items(), key=lambda x: x[1]["p95_latency"])
    
    print(f"\nBest Quality: {best_quality[0]} (RAGAS: {best_quality[1]['ragas']['overall']:.3f})")
    print(f"Best Speed:   {best_speed[0]} (P95: {best_speed[1]['p95_latency']:.1f}ms)")


def main():
    parser = argparse.ArgumentParser(description="Run RAG benchmark with RAGAS evaluation")
    parser.add_argument("--chunking", default="fixed,semantic", 
                       help="Chunking strategies (comma-separated)")
    parser.add_argument("--embeddings", default="openai,bge,e5", 
                       help="Embedding models (comma-separated)")
    parser.add_argument("--rerank", action="store_true", 
                       help="Use cross-encoder reranker")
    parser.add_argument("--queries", type=int, default=20,
                       help="Number of test queries to use (default: 20)")
    parser.add_argument("--output", default="benchmark_results.json", 
                       help="Output file")
    
    args = parser.parse_args()
    
    # Parse strategies
    chunking_strategies = [s.strip() for s in args.chunking.split(",")]
    embedding_models = [m.strip() for m in args.embeddings.split(",")]
    
    # Load test queries
    test_queries = get_sample_queries(args.queries)
    print(f"Using {len(test_queries)} test queries")
    
    # Sample documents covering the test query domains
    documents = [
        # AI/ML
        "Retrieval-augmented generation (RAG) enhances large language models by retrieving relevant information from external knowledge sources before generating responses. This reduces hallucinations and grounds answers in factual content.",
        "Vector embeddings map text to dense numerical vectors in high-dimensional space where semantically similar texts have similar vector representations. Models like BERT, GPT, and specialized embedding models create these representations.",
        "BERT uses a bidirectional transformer encoder to understand context from both directions, making it excellent for classification and understanding tasks. GPT uses an autoregressive decoder for text generation.",
        "The attention mechanism in transformers allows models to weigh the importance of different input tokens when processing each token. It uses query, key, and value matrices to compute attention scores.",
        "Few-shot learning provides examples in the prompt to guide LLM behavior without fine-tuning. This leverages the model's pre-trained knowledge to adapt to new tasks quickly.",
        
        # Software
        "SOLID principles guide object-oriented design: Single Responsibility (one reason to change), Open-Closed (open for extension, closed for modification), Liskov Substitution (subtypes must be substitutable), Interface Segregation (client-specific interfaces), and Dependency Inversion (depend on abstractions).",
        "REST APIs use standard HTTP methods and stateless communication with fixed endpoints. GraphQL provides a single endpoint where clients specify exactly what data they need.",
        "Database normalization organizes data to minimize redundancy and improve integrity. First normal form requires atomic values; second normal form eliminates partial dependencies; third normal form eliminates transitive dependencies.",
        "ACID properties ensure reliable database transactions: Atomicity (all or nothing), Consistency (valid state transitions), Isolation (concurrent transactions don't interfere), and Durability (committed data survives failures).",
        "Horizontal scaling adds more machines to handle load and provides better fault tolerance. Vertical scaling adds resources to existing machines but has physical limits.",
        
        # Data Science
        "The bias-variance tradeoff balances model complexity. High bias causes underfitting; high variance causes overfitting. The goal is finding the sweet spot that minimizes total error.",
        "Gradient descent optimizes model parameters by computing the gradient of the loss function and updating parameters in the opposite direction. Learning rate controls step size.",
        "Cross-validation splits data into training and validation sets multiple times to get robust performance estimates and reduce overfitting to specific train/test splits.",
        "Precision measures true positives over all predicted positives. Recall measures true positives over all actual positives. F1 score combines both with harmonic mean.",
        "Regularization adds penalty terms to the loss function to prevent overfitting. L1 regularization encourages sparsity; L2 regularization encourages small weights.",
        
        # Cloud/DevOps
        "Infrastructure as code manages infrastructure through machine-readable definition files, enabling version control, code review, and automated provisioning.",
        "Blue-green deployment maintains two identical production environments. Traffic switches from blue (current) to green (new) for zero-downtime releases with easy rollback.",
        "CI/CD pipelines automate building, testing, and deployment. Continuous Integration automates tests on code changes; Continuous Deployment automatically releases to production.",
        "Microservices decompose applications into independently deployable services with their own data stores. This enables independent scaling and team autonomy but adds operational complexity.",
        "Observability uses logs, metrics, and traces to understand system behavior. Unlike monitoring which tracks known metrics, observability helps debug unknown unknowns.",
    ]
    
    # Run benchmarks for all configurations
    all_results = []
    config_summaries = {}
    
    print("\n" + "="*60)
    print("RUNNING BENCHMARKS")
    print("="*60)
    
    for chunking in chunking_strategies:
        for embedding in embedding_models:
            config_name = f"{chunking} + {embedding} (rerank={args.rerank})"
            print(f"\n[Benchmarking] {config_name}")
            
            try:
                results, eval_summary = run_benchmark(
                    chunking, embedding, args.rerank, test_queries, documents
                )
                all_results.extend(results)
                
                # Calculate P95
                latencies = [r.latency_ms for r in results]
                p95 = np.percentile(latencies, 95)
                
                config_summaries[config_name] = {
                    "p95_latency": p95,
                    "mean_latency": np.mean(latencies),
                    "ragas": eval_summary
                }
                
            except Exception as e:
                print(f"  ERROR: {e}")
                import traceback
                traceback.print_exc()
    
    # Save results
    output_data = {
        "configurations": config_summaries,
        "detailed_results": [asdict(r) for r in all_results],
        "metadata": {
            "chunking_strategies": chunking_strategies,
            "embedding_models": embedding_models,
            "use_reranker": args.rerank,
            "num_queries": len(test_queries)
        }
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to {args.output}")
    
    # Print comparison table
    print_comparison_table(config_summaries)


if __name__ == "__main__":
    main()
