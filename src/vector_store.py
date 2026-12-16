
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from src.document_loader import load_pdf_documents
from src.text_chunker import split_documents


VECTOR_DB_PATH = "vectorstore/faiss_index"


# Step 1: Load embedding model
def get_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# Step 2: Create a new FAISS database
def create_vector_store(chunks):

    embedding_model = get_embedding_model()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embedding_model
    )

    vector_store.save_local(VECTOR_DB_PATH)

    print("\nFAISS database created and saved!")

    return vector_store


# Step 3: Load existing FAISS database
def load_vector_store():

    embedding_model = get_embedding_model()

    if not Path(VECTOR_DB_PATH).exists():
        raise FileNotFoundError(
            "FAISS database not found. Create it first."
        )

    vector_store = FAISS.load_local(
        VECTOR_DB_PATH,
        embedding_model,
        allow_dangerous_deserialization=True
    )

    print("\nFAISS database loaded successfully!")

    return vector_store


# Step 4: Add new chunks to existing FAISS database
def add_documents_to_vector_store(chunks):

    if not chunks:
        raise ValueError("No document chunks provided.")

    vector_store = load_vector_store()

    vector_store.add_documents(chunks)

    vector_store.save_local(VECTOR_DB_PATH)

    print("\nNew documents added successfully!")

    return vector_store


# Step 5: Process new documents and add them to FAISS
def process_and_add_documents(documents):

    # Split documents into chunks
    chunks = split_documents(documents)

    print("\nTotal new chunks:", len(chunks))

    if not chunks:
        raise ValueError(
            "No readable text found in the uploaded PDFs."
        )

    # Add chunks to existing database
    vector_store = add_documents_to_vector_store(chunks)

    return vector_store


# Step 6: Test existing database
if __name__ == "__main__":

    if not Path(VECTOR_DB_PATH).exists():

        documents = load_pdf_documents("data/documents")

        chunks = split_documents(documents)

        print("\nTotal chunks:", len(chunks))

        vector_store = create_vector_store(chunks)

    else:

        vector_store = load_vector_store()

    question = "How many annual paid leave days do employees receive?"

    results = vector_store.similarity_search(
        question,
        k=2
    )

    print("\nSearch Results:")

    for result in results:

        print("\nContent:")
        print(result.page_content)

        print("\nPage:", result.metadata.get("page_label"))
