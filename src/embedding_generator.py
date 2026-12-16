
from langchain_huggingface import HuggingFaceEmbeddings
from src.document_loader import load_pdf_documents
from src.text_chunker import split_documents


def generate_embeddings(chunks):

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    texts = [chunk.page_content for chunk in chunks]

    embeddings = embedding_model.embed_documents(texts)

    return embeddings


if __name__ == "__main__":

    # Step 1: Load PDF documents
    documents = load_pdf_documents("data/documents")

    # Step 2: Create chunks
    chunks = split_documents(documents)

    print("\nTotal chunks:", len(chunks))

    # Step 3: Generate embeddings
    embeddings = generate_embeddings(chunks)

    print("\nTotal embeddings generated:", len(embeddings))

    print("\nEmbedding shape:")
    print(len(embeddings), len(embeddings[0]))

    print("\nFirst embedding (first 10 numbers):")
    print(embeddings[0][:10])
