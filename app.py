import os

# 1) Load PDF
from langchain_community.document_loaders import PyPDFLoader

# 2) Split text into chunks
try:
    # Newer package split
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    # Fallback for some older installs
    from langchain.text_splitter import RecursiveCharacterTextSplitter

# 3) Embeddings (free + local Hugging Face model)
try:
    # Newer package split
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    # Fallback for some older installs
    from langchain_community.embeddings import HuggingFaceEmbeddings

# 4) Vector DB
from langchain_community.vectorstores import Chroma


def build_or_load_vector_db(pdf_path: str, db_dir: str = "chroma_db") -> Chroma:
    """
    Create the Chroma DB from the PDF if it does not exist yet.
    If it exists, load it directly for faster startup.
    """
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    if os.path.exists(db_dir) and os.listdir(db_dir):
        print("Loading existing Chroma database...")
        vector_db = Chroma(persist_directory=db_dir, embedding_function=embeddings)
        return vector_db

    print("Creating new Chroma database from PDF...")
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    chunks = text_splitter.split_documents(documents)

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=db_dir,
    )

    return vector_db


def ask_question(vector_db: Chroma, question: str, k: int = 3) -> None:
    """
    Retrieve the most relevant chunks and print them.
    This is a beginner-friendly RAG retrieval step.
    """
    results = vector_db.similarity_search_with_score(question, k=k)

    if not results:
        print("\nNo relevant results found.")
        return

    print("\nTop relevant chunks:\n")
    for i, (doc, score) in enumerate(results, start=1):
        print(f"--- Result {i} | score: {score:.4f} ---")
        print(doc.page_content.strip())
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "unknown")
        print(f"\n(source: {source}, page: {page})\n")


if __name__ == "__main__":
    PDF_FILE = "test.pdf"  # Put your PDF in the same folder as app.py

    if not os.path.exists(PDF_FILE):
        raise FileNotFoundError(
            f"'{PDF_FILE}' not found. Put test.pdf in this folder: {os.getcwd()}"
        )

    db = build_or_load_vector_db(PDF_FILE)
    user_question = input("\nAsk a question about your PDF: ")
    ask_question(db, user_question)
