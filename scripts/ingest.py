from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def main():
    docs = [
        Document(
            page_content=(
                "ChromaDB is an open-source vector database designed for storing "
                "and querying embeddings efficiently in AI applications."
            ),
            metadata={"source": "chromadb_intro.txt"},
        ),
        Document(
            page_content=(
                "LangChain and LangGraph help developers build stateful, modular "
                "retrieval-augmented generation (RAG) workflows with LLMs."
            ),
            metadata={"source": "langgraph_overview.txt"},
        ),
        Document(
            page_content=(
                "BAAI/bge-small-en-v1.5 is a lightweight, high-performing local "
                "embedding model available through HuggingFace."
            ),
            metadata={"source": "embeddings_notes.txt"},
        ),
    ]

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db",
        collection_name="demo_docs",
    )
    print(f"Ingested {len(chunks)} chunks into ./chroma_db (collection: demo_docs).")


if __name__ == "__main__":
    main()
