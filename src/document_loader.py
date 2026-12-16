
from pathlib import Path
from io import BytesIO

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from pypdf import PdfReader

from src.text_cleaner import clean_text


def load_pdf_documents(folder_path):
    documents = []

    pdf_files = Path(folder_path).glob("*.pdf")

    for pdf_file in pdf_files:
        print(f"Loading: {pdf_file.name}")

        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()

        for page in pages:
            page.page_content = clean_text(page.page_content)

        documents.extend(pages)

    return documents


def load_uploaded_pdf_bytes(file_bytes, filename):
    documents = []

    pdf_reader = PdfReader(BytesIO(file_bytes))

    for page_number, page in enumerate(pdf_reader.pages):
        page_text = page.extract_text() or ""
        cleaned_text = clean_text(page_text)

        if cleaned_text:
            document = Document(
                page_content=cleaned_text,
                metadata={
                    "source": filename,
                    "page": page_number,
                    "page_label": str(page_number + 1)
                }
            )

            documents.append(document)

    return documents


def load_uploaded_pdf(uploaded_file):
    return load_uploaded_pdf_bytes(
        uploaded_file.getvalue(),
        uploaded_file.name
    )


if __name__ == "__main__":
    docs = load_pdf_documents("data/documents")

    print("Total pages extracted:", len(docs))

    if docs:
        print(docs[0].page_content[:500])
        print(docs[0].metadata)
    else:
        print("No PDF documents found.")
