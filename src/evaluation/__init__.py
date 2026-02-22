"""Evaluation module for RAG pipeline.

Provides RAGAS metrics and test query datasets.
"""

from .ragas import RAGASEvaluator, EvaluationResult, evaluate_pipeline
from .queries import TEST_QUERIES, get_queries_by_category, get_queries_by_difficulty, get_sample_queries

__all__ = [
    "RAGASEvaluator",
    "EvaluationResult", 
    "evaluate_pipeline",
    "TEST_QUERIES",
    "get_queries_by_category",
    "get_queries_by_difficulty",
    "get_sample_queries"
]
