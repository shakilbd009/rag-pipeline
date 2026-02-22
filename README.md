# RAG Pipeline

Production-grade Retrieval-Augmented Generation pipeline with comparative benchmarking.

## Architecture

```
ingestion → chunking → embedding → retrieval → generation
                ↓           ↓            ↓
          [fixed|     [OpenAI|      [reranker]
           semantic]   BGE|E5]
```

## Components

- **Ingestion**: Document loaders (PDF, TXT, Markdown)
- **Chunking**: Fixed-size and semantic chunking strategies
- **Embedding**: OpenAI, BGE, E5 model comparison
- **Vector DB**: Weaviate with HNSW index
- **Reranking**: Cross-encoder reranking
- **Generation**: OpenAI GPT-4 / local alternatives
- **Evaluation**: RAGAS metrics on 50+ query test set

## Performance Target

- P95 latency: < 500ms (retrieval + generation)

## Project Structure

```
rag-pipeline/
├── src/
│   ├── ingestion/      # Document loading
│   ├── chunking/       # Chunking strategies
│   ├── embedding/      # Embedding models
│   ├── retrieval/      # Vector search + reranking
│   ├── generation/     # LLM generation
│   └── evaluation/     # RAGAS evaluation
├── tests/              # Unit & integration tests
├── data/               # Test datasets
├── notebooks/          # Benchmark analysis
└── scripts/            # Run benchmarks
```

## Quick Start

```bash
pip install -r requirements.txt
python -m src.ingestion.load --dir ./docs
python -m src.benchmark.run --chunking fixed,semantic --embeddings openai,bge,e5
```

## License

MIT
