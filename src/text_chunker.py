
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------
# CHUNKING CONFIGURATION
# ---------------------------------

CHUNK_SIZE = 700
CHUNK_OVERLAP = 150


# ---------------------------------
# SPLIT DOCUMENTS INTO CHUNKS
# ---------------------------------

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


# ---------------------------------
# TEST CHUNKING
# ---------------------------------

if __name__ == "__main__":

    from src.document_loader import load_pdf_documents

    documents = load_pdf_documents("data/documents")

    chunks = split_documents(documents)

    print("\n========== CHUNKING RESULTS ==========")

    print("Total documents:", len(documents))

    print("Total chunks:", len(chunks))

    print("\nFirst chunk:")

    if chunks:
        print(chunks[0].page_content)

        print("\nFirst chunk metadata:")
        print(chunks[0].metadata)

    print("\nChunk size:", CHUNK_SIZE)

    print("Chunk overlap:", CHUNK_OVERLAP)
