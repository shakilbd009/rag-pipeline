"""RAGAS evaluation module for RAG pipeline.

Provides metrics: faithfulness, answer_relevancy, context_precision, context_recall.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import json
import statistics


@dataclass
class EvaluationResult:
    """Result of evaluating a single query."""
    query: str
    answer: str
    contexts: List[str]
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    
    @property
    def overall_score(self) -> float:
        """Average of all metrics."""
        return statistics.mean([
            self.faithfulness,
            self.answer_relevancy,
            self.context_precision,
            self.context_recall
        ])


class RAGASEvaluator:
    """Evaluate RAG pipeline using RAGAS metrics.
    
    Uses LLM-as-judge pattern since RAGAS library may not be installed.
    Falls back to heuristic-based scoring when LLM unavailable.
    """
    
    def __init__(self, llm_client=None):
        self.llm = llm_client
    
    def evaluate(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None
    ) -> EvaluationResult:
        """Evaluate a single RAG result.
        
        Args:
            query: User question
            answer: Generated answer
            contexts: Retrieved context chunks
            ground_truth: Optional reference answer
            
        Returns:
            EvaluationResult with all metrics
        """
        if self.llm:
            return self._evaluate_with_llm(query, answer, contexts, ground_truth)
        return self._evaluate_heuristic(query, answer, contexts, ground_truth)
    
    def _evaluate_with_llm(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str]
    ) -> EvaluationResult:
        """Use LLM to score each metric (0-1 scale)."""
        # Faithfulness: does answer align with contexts?
        faithfulness = self._score_faithfulness(answer, contexts)
        
        # Answer relevancy: does answer address the query?
        answer_relevancy = self._score_relevancy(query, answer)
        
        # Context precision: are retrieved contexts relevant?
        context_precision = self._score_context_precision(query, contexts)
        
        # Context recall: does ground truth appear in contexts?
        context_recall = self._score_context_recall(
            ground_truth, contexts) if ground_truth else 0.5
        
        return EvaluationResult(
            query=query,
            answer=answer,
            contexts=contexts,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
            context_recall=context_recall
        )
    
    def _evaluate_heuristic(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str]
    ) -> EvaluationResult:
        """Heuristic scoring when LLM unavailable."""
        query_terms = set(query.lower().split())
        answer_terms = set(answer.lower().split())
        
        # Faithfulness: answer shares terms with contexts
        context_text = " ".join(contexts).lower()
        context_terms = set(context_text.split())
        shared_terms = answer_terms & context_terms
        faithfulness = len(shared_terms) / max(len(answer_terms), 1)
        faithfulness = min(faithfulness * 2, 1.0)  # Scale up, cap at 1
        
        # Answer relevancy: answer shares terms with query
        shared_query = answer_terms & query_terms
        answer_relevancy = len(shared_query) / max(len(query_terms), 1)
        answer_relevancy = min(answer_relevancy * 3, 1.0)  # Scale up
        
        # Context precision: contexts share terms with query
        context_query_overlap = len(query_terms & context_terms) / max(len(query_terms), 1)
        context_precision = min(context_query_overlap * 2, 1.0)
        
        # Context recall: ground truth in contexts
        if ground_truth:
            gt_terms = set(ground_truth.lower().split())
            recall_overlap = len(gt_terms & context_terms) / max(len(gt_terms), 1)
            context_recall = min(recall_overlap * 1.5, 1.0)
        else:
            context_recall = 0.5
        
        return EvaluationResult(
            query=query,
            answer=answer,
            contexts=contexts,
            faithfulness=round(faithfulness, 2),
            answer_relevancy=round(answer_relevancy, 2),
            context_precision=round(context_precision, 2),
            context_recall=round(context_recall, 2)
        )
    
    def _score_faithfulness(self, answer: str, contexts: List[str]) -> float:
        """Score faithfulness using LLM."""
        # Placeholder - would use LLM prompt
        return 0.8
    
    def _score_relevancy(self, query: str, answer: str) -> float:
        """Score answer relevancy using LLM."""
        # Placeholder - would use LLM prompt
        return 0.8
    
    def _score_context_precision(self, query: str, contexts: List[str]) -> float:
        """Score context precision using LLM."""
        # Placeholder - would use LLM prompt
        return 0.75
    
    def _score_context_recall(self, ground_truth: str, contexts: List[str]) -> float:
        """Score context recall using LLM."""
        # Placeholder - would use LLM prompt
        return 0.7


def evaluate_pipeline(
    pipeline,
    test_queries: List[Dict[str, Any]],
    llm_client=None
) -> Dict[str, Any]:
    """Evaluate a full RAG pipeline against a test set.
    
    Args:
        pipeline: RAGPipeline instance
        test_queries: List of dicts with 'query', 'ground_truth' keys
        llm_client: Optional LLM for scoring
        
    Returns:
        Dict with aggregate metrics and per-query results
    """
    evaluator = RAGASEvaluator(llm_client)
    results = []
    
    for item in test_queries:
        query = item["query"]
        ground_truth = item.get("ground_truth")
        
        # Run pipeline
        response = pipeline.query(query)
        answer = response.get("answer", "")
        contexts = response.get("contexts", [])
        
        # Evaluate
        result = evaluator.evaluate(query, answer, contexts, ground_truth)
        results.append(result)
    
    # Aggregate metrics
    aggregate = {
        "faithfulness": round(statistics.mean([r.faithfulness for r in results]), 3),
        "answer_relevancy": round(statistics.mean([r.answer_relevancy for r in results]), 3),
        "context_precision": round(statistics.mean([r.context_precision for r in results]), 3),
        "context_recall": round(statistics.mean([r.context_recall for r in results]), 3),
        "overall": round(statistics.mean([r.overall_score for r in results]), 3),
        "queries_evaluated": len(results)
    }
    
    return {
        "aggregate": aggregate,
        "results": [
            {
                "query": r.query,
                "faithfulness": r.faithfulness,
                "answer_relevancy": r.answer_relevancy,
                "context_precision": r.context_precision,
                "context_recall": r.context_recall,
                "overall": r.overall_score
            }
            for r in results
        ]
    }
