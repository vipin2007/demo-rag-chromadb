from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def retrieve_context(state: dict) -> dict:
    query = state.get("query", "")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    vector_store = Chroma(
        persist_directory="./chroma_db",
        collection_name="demo_docs",
        embedding_function=embeddings,
    )
    docs = vector_store.similarity_search(query, k=3)
    return {
        "retrieved_docs": [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
            }
            for doc in docs
        ]
    }
