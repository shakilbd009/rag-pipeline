"""Test query dataset for RAG evaluation.

50+ diverse queries across domains with ground truth answers.
"""

from typing import List, Dict, Any


TEST_QUERIES: List[Dict[str, Any]] = [
    # Technology / AI
    {
        "query": "What is retrieval-augmented generation and how does it work?",
        "ground_truth": "RAG combines retrieval systems with generative AI to produce more accurate, grounded responses by fetching relevant context before generation.",
        "category": "ai",
        "difficulty": "medium"
    },
    {
        "query": "How do vector embeddings capture semantic meaning?",
        "ground_truth": "Vector embeddings map text to dense numerical vectors where similar meanings have similar vector representations in high-dimensional space.",
        "category": "ai",
        "difficulty": "medium"
    },
    {
        "query": "What are the main differences between BERT and GPT architectures?",
        "ground_truth": "BERT uses bidirectional encoder for understanding; GPT uses autoregressive decoder for generation. BERT is encoder-only, GPT is decoder-only.",
        "category": "ai",
        "difficulty": "hard"
    },
    {
        "query": "Explain the attention mechanism in transformers.",
        "ground_truth": "Attention allows models to weigh importance of different input tokens when encoding each token, using query-key-value computations.",
        "category": "ai",
        "difficulty": "medium"
    },
    {
        "query": "What is few-shot learning in the context of LLMs?",
        "ground_truth": "Few-shot learning provides examples within the prompt to guide model behavior without fine-tuning the model parameters.",
        "category": "ai",
        "difficulty": "easy"
    },
    {
        "query": "How does chunking affect retrieval quality in RAG systems?",
        "ground_truth": "Chunk size and strategy affect context preservation. Too large loses precision; too small loses context. Semantic chunking often performs better.",
        "category": "ai",
        "difficulty": "medium"
    },
    {
        "query": "What is the difference between dense and sparse retrieval?",
        "ground_truth": "Dense retrieval uses neural embeddings for semantic search; sparse retrieval uses term matching (BM25) for lexical search.",
        "category": "ai",
        "difficulty": "medium"
    },
    {
        "query": "Explain HNSW indexing for vector search.",
        "ground_truth": "Hierarchical Navigable Small World (HNSW) builds multi-layer graphs for approximate nearest neighbor search with logarithmic complexity.",
        "category": "ai",
        "difficulty": "hard"
    },
    {
        "query": "What are cross-encoders used for in retrieval systems?",
        "ground_truth": "Cross-encoders rerank retrieved documents by jointly encoding query and document for more accurate relevance scoring.",
        "category": "ai",
        "difficulty": "medium"
    },
    {
        "query": "How can hallucinations be reduced in RAG systems?",
        "ground_truth": "Use high-quality retrieval, reranking, constrained generation, and evaluation metrics like faithfulness to detect and reduce hallucinations.",
        "category": "ai",
        "difficulty": "medium"
    },
    
    # Software Engineering
    {
        "query": "What are the SOLID principles in software design?",
        "ground_truth": "SOLID: Single responsibility, Open-closed, Liskov substitution, Interface segregation, Dependency inversion principles.",
        "category": "software",
        "difficulty": "medium"
    },
    {
        "query": "Explain the difference between REST and GraphQL APIs.",
        "ground_truth": "REST uses fixed endpoints with standard HTTP methods; GraphQL allows clients to query exactly what they need via single endpoint.",
        "category": "software",
        "difficulty": "easy"
    },
    {
        "query": "What is database normalization and why is it important?",
        "ground_truth": "Normalization organizes data to reduce redundancy and improve integrity through progressive normal forms (1NF, 2NF, 3NF, etc.).",
        "category": "software",
        "difficulty": "medium"
    },
    {
        "query": "How does eventual consistency work in distributed systems?",
        "ground_truth": "Eventual consistency guarantees that if no new updates are made, all replicas will eventually converge to the same value.",
        "category": "software",
        "difficulty": "hard"
    },
    {
        "query": "What is the purpose of dependency injection?",
        "ground_truth": "Dependency injection provides objects their dependencies from external sources rather than creating them internally, enabling testability and loose coupling.",
        "category": "software",
        "difficulty": "medium"
    },
    {
        "query": "Explain ACID properties in database transactions.",
        "ground_truth": "Atomicity, Consistency, Isolation, Durability ensure reliable transaction processing even in failure scenarios.",
        "category": "software",
        "difficulty": "medium"
    },
    {
        "query": "What is the difference between horizontal and vertical scaling?",
        "ground_truth": "Horizontal scaling adds more machines; vertical scaling adds resources to existing machines. Horizontal scales better but adds complexity.",
        "category": "software",
        "difficulty": "easy"
    },
    {
        "query": "How does a bloom filter work?",
        "ground_truth": "Bloom filters are probabilistic data structures that test set membership with possible false positives but no false negatives.",
        "category": "software",
        "difficulty": "hard"
    },
    {
        "query": "What is the CAP theorem?",
        "ground_truth": "CAP theorem states distributed systems can only guarantee two of: Consistency, Availability, Partition tolerance (partition tolerance is mandatory).",
        "category": "software",
        "difficulty": "medium"
    },
    {
        "query": "Explain microservices vs monolithic architecture.",
        "ground_truth": "Microservices decompose applications into independent services; monoliths keep all functionality in single deployable unit.",
        "category": "software",
        "difficulty": "easy"
    },
    
    # Data Science
    {
        "query": "What is the bias-variance tradeoff in machine learning?",
        "ground_truth": "Bias is error from wrong assumptions; variance is error from sensitivity to training data. Tradeoff balances underfitting vs overfitting.",
        "category": "data_science",
        "difficulty": "medium"
    },
    {
        "query": "How does gradient descent optimize model parameters?",
        "ground_truth": "Gradient descent iteratively adjusts parameters in the direction opposite to the gradient of the loss function to minimize error.",
        "category": "data_science",
        "difficulty": "medium"
    },
    {
        "query": "What is cross-validation and why use it?",
        "ground_truth": "Cross-validation splits data into training and validation sets multiple times to get robust performance estimates.",
        "category": "data_science",
        "difficulty": "easy"
    },
    {
        "query": "Explain precision vs recall in classification.",
        "ground_truth": "Precision is true positives over all predicted positives; recall is true positives over all actual positives.",
        "category": "data_science",
        "difficulty": "easy"
    },
    {
        "query": "What is regularization and why is it used?",
        "ground_truth": "Regularization adds penalty terms to loss function to prevent overfitting by discouraging complex models (L1, L2 regularization).",
        "category": "data_science",
        "difficulty": "medium"
    },
    {
        "query": "How does a decision tree make predictions?",
        "ground_truth": "Decision trees split data on feature thresholds recursively, creating a tree structure where leaves contain predictions.",
        "category": "data_science",
        "difficulty": "easy"
    },
    {
        "query": "What is ensemble learning?",
        "ground_truth": "Ensemble learning combines multiple models to improve predictions (bagging, boosting, stacking approaches).",
        "category": "data_science",
        "difficulty": "medium"
    },
    {
        "query": "Explain the curse of dimensionality.",
        "ground_truth": "As dimensions increase, data becomes sparse and distance metrics become less meaningful, degrading model performance.",
        "category": "data_science",
        "difficulty": "hard"
    },
    {
        "query": "What is feature engineering?",
        "ground_truth": "Feature engineering transforms raw data into features that better represent the problem and improve model performance.",
        "category": "data_science",
        "difficulty": "easy"
    },
    {
        "query": "How do recommendation systems work?",
        "ground_truth": "Recommendation systems use collaborative filtering, content-based filtering, or hybrid approaches to suggest items to users.",
        "category": "data_science",
        "difficulty": "medium"
    },
    
    # Cloud / DevOps
    {
        "query": "What is infrastructure as code?",
        "ground_truth": "Infrastructure as code manages infrastructure through machine-readable definition files rather than manual processes.",
        "category": "devops",
        "difficulty": "easy"
    },
    {
        "query": "Explain blue-green deployment.",
        "ground_truth": "Blue-green deployment maintains two identical environments, switching traffic from blue (current) to green (new) for zero-downtime releases.",
        "category": "devops",
        "difficulty": "medium"
    },
    {
        "query": "What is a service mesh?",
        "ground_truth": "Service mesh provides observability, traffic management, and security for microservices without application code changes.",
        "category": "devops",
        "difficulty": "hard"
    },
    {
        "query": "How does container orchestration work?",
        "ground_truth": "Container orchestration automates deployment, scaling, and management of containerized applications (Kubernetes, Docker Swarm).",
        "category": "devops",
        "difficulty": "medium"
    },
    {
        "query": "What is GitOps?",
        "ground_truth": "GitOps uses Git as single source of truth for infrastructure and application configurations, with automated syncing.",
        "category": "devops",
        "difficulty": "medium"
    },
    {
        "query": "Explain CI/CD pipelines.",
        "ground_truth": "Continuous Integration automates building and testing code changes; Continuous Delivery/Deployment automates release to production.",
        "category": "devops",
        "difficulty": "easy"
    },
    {
        "query": "What is observability vs monitoring?",
        "ground_truth": "Monitoring tracks known metrics; observability enables understanding unknown issues via logs, metrics, and traces.",
        "category": "devops",
        "difficulty": "medium"
    },
    {
        "query": "How does auto-scaling work in cloud environments?",
        "ground_truth": "Auto-scaling automatically adjusts resource capacity based on demand metrics like CPU, memory, or request rates.",
        "category": "devops",
        "difficulty": "easy"
    },
    {
        "query": "What is the difference between stateful and stateless applications?",
        "ground_truth": "Stateful applications persist data between sessions; stateless applications treat each request independently.",
        "category": "devops",
        "difficulty": "easy"
    },
    {
        "query": "Explain circuit breaker pattern.",
        "ground_truth": "Circuit breaker prevents cascade failures by failing fast when a service is unhealthy, periodically testing for recovery.",
        "category": "devops",
        "difficulty": "medium"
    },
    
    # Security
    {
        "query": "What is the principle of least privilege?",
        "ground_truth": "Least privilege grants users and systems only the minimum permissions necessary to perform their functions.",
        "category": "security",
        "difficulty": "easy"
    },
    {
        "query": "How does OAuth 2.0 work?",
        "ground_truth": "OAuth 2.0 enables delegated authorization where users grant limited access to resources without sharing credentials.",
        "category": "security",
        "difficulty": "medium"
    },
    {
        "query": "What is the difference between authentication and authorization?",
        "ground_truth": "Authentication verifies identity (who you are); authorization determines access rights (what you can do).",
        "category": "security",
        "difficulty": "easy"
    },
    {
        "query": "Explain SQL injection attacks.",
        "ground_truth": "SQL injection inserts malicious SQL code into queries through unsanitized user input to manipulate databases.",
        "category": "security",
        "difficulty": "medium"
    },
    {
        "query": "What is zero trust security?",
        "ground_truth": "Zero trust assumes no trust by default, requiring continuous verification for every access request regardless of network location.",
        "category": "security",
        "difficulty": "medium"
    },
    {
        "query": "How does encryption at rest differ from encryption in transit?",
        "ground_truth": "Encryption at rest protects stored data; encryption in transit protects data moving between systems (TLS/SSL).",
        "category": "security",
        "difficulty": "easy"
    },
    
    # Product / Business
    {
        "query": "What is product-market fit?",
        "ground_truth": "Product-market fit occurs when a product satisfies strong market demand, indicated by retention, engagement, and organic growth.",
        "category": "product",
        "difficulty": "easy"
    },
    {
        "query": "Explain agile vs waterfall methodology.",
        "ground_truth": "Agile uses iterative development with continuous feedback; waterfall uses sequential phases with upfront planning.",
        "category": "product",
        "difficulty": "easy"
    },
    {
        "query": "What are OKRs?",
        "ground_truth": "Objectives and Key Results are a goal-setting framework with ambitious objectives and measurable key results.",
        "category": "product",
        "difficulty": "easy"
    },
    {
        "query": "How do you prioritize product features?",
        "ground_truth": "Feature prioritization uses frameworks like RICE (Reach, Impact, Confidence, Effort) or value vs effort matrices.",
        "category": "product",
        "difficulty": "medium"
    },
    {
        "query": "What is technical debt?",
        "ground_truth": "Technical debt is the implied cost of additional rework caused by choosing quick solutions over better approaches.",
        "category": "product",
        "difficulty": "easy"
    },
]


def get_queries_by_category(category: str) -> List[Dict[str, Any]]:
    """Get all queries for a specific category."""
    return [q for q in TEST_QUERIES if q["category"] == category]


def get_queries_by_difficulty(difficulty: str) -> List[Dict[str, Any]]:
    """Get all queries for a specific difficulty level."""
    return [q for q in TEST_QUERIES if q["difficulty"] == difficulty]


def get_sample_queries(n: int = 10) -> List[Dict[str, Any]]:
    """Get a random sample of n queries."""
    import random
    return random.sample(TEST_QUERIES, min(n, len(TEST_QUERIES)))
