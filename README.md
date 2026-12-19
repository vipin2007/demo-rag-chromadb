# demo-rag-chromadb

A simple RAG demo project using ChromaDB, LangChain, LangGraph, and free local HuggingFace embeddings (`BAAI/bge-small-en-v1.5`).

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. Run the one-time ingestion script to split sample documents, compute embeddings, and persist them to `./chroma_db` (collection `demo_docs`):

```bash
python scripts/ingest.py
```

2. Use the LangGraph retriever node `retrieve_context(state)` in `src/demo_rag/retriever.py` to query `./chroma_db` with `similarity_search(query, k=3)`.
