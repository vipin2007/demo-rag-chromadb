from pathlib import Path
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("data")
PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "demo_docs"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def load_documents(data_dir: Path):
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created {data_dir}/ folder. Add .pdf or .md files and re-run.")
        return []

    docs = []

    # Load all Markdown files
    md_loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs.extend(md_loader.load())

    # Load all PDF files
    pdf_loader = DirectoryLoader(
        str(data_dir),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
    )
    docs.extend(pdf_loader.load())

    # Clean up metadata so 'source' shows just the relative filename
    for doc in docs:
        source_path = doc.metadata.get("source", "")
        if source_path:
            doc.metadata["source"] = Path(source_path).name

    return docs


def main():
    raw_docs = load_documents(DATA_DIR)
    if not raw_docs:
        print("No .pdf or .md files found in ./data/. Add files and try again.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(raw_docs)

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # Reset collection cleanly so re-running doesn't duplicate chunks
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )
    vector_store.reset_collection()

    vector_store.add_documents(chunks)
    print(
        f"Ingested {len(chunks)} chunks from {len(raw_docs)} document(s)/page(s) "
        f"into {PERSIST_DIR} (collection: {COLLECTION_NAME})."
    )


if __name__ == "__main__":
    main()
