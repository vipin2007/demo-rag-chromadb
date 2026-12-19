# Local RAG Demo Guide (ChromaDB + LangChain + Streamlit)

Quick reference for setting up, adding documents, running, inspecting, and updating this repository.

## 1. Project Folder Structure
- `data/`: Put your `.pdf` and `.md` files here
- `chroma_db/`: Auto-generated local vector DB (gitignored)
- `scripts/ingest.py`: Script to chunk & index docs from `data/`
- `src/demo_rag/retriever.py`: LangGraph `retrieve_context(state)` node
- `app.py`: Streamlit chat UI with source citations
- `requirements.txt`: Python dependencies
- `.gitignore`: Ignores `chroma_db/`, `__pycache__`, etc.
- `README.md`: Short repo overview
- `GUIDE.md`: This guide

## 2. Where to Put Your Files
- Knowledge base files (`.pdf`, `.md`) -> `data/`
- Ingestion / indexing logic -> `scripts/ingest.py`
- Retrieval node for LangGraph -> `src/demo_rag/retriever.py`
- Chat UI -> `app.py`

*(Do not commit `chroma_db/` - it is ignored by `.gitignore` and rebuilt locally.)*

## 3. Commands: What to Run & When

First-time setup:
``powershell
git clone [https://github.com/vipin2007/demo-rag-chromadb.git](https://github.com/vipin2007/demo-rag-chromadb.git)
cd demo-rag-chromadb
pip install -r requirements.txt
pip install streamlit langchain-community pypdf
``

Whenever you add, edit, or remove files in `data/`:
``powershell
python scripts/ingest.py
``

To start the local demo UI:
``powershell
python -m streamlit run app.py
``

To inspect ChromaDB:
``powershell
explorer .\chroma_db
dir .\chroma_db
python -c "import chromadb; c=chromadb.PersistentClient('./chroma_db').get_collection('demo_docs'); print('Total chunks:', c.count()); print(c.peek())"
``

## 4. Commit & Push Updates to GitHub
``powershell
git status
git add .
git commit -m "Add GUIDE.md, Streamlit UI, and data/ folder ingestion"
git push origin main
``

## 5. Quick Notes
- **Chunking Strategy:** Uses `RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)`.
- **Embeddings:** Uses free local HuggingFace model `BAAI/bge-small-en-v1.5`.
- **Retrieval Mode:** `app.py` currently performs pure semantic retrieval (top `k=3` chunks with source metadata).
