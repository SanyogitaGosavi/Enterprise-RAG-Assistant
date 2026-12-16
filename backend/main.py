
import hashlib
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel

from src.rag_pipeline import ask_question
from src.vector_store import (
    load_vector_store,
    process_and_add_documents
)
from src.document_loader import load_uploaded_pdf_bytes


# ---------------------------------
# STEP 1: FASTAPI CONFIGURATION
# ---------------------------------

app = FastAPI(
    title="Enterprise RAG Assistant API",
    description="API for asking questions and uploading company documents",
    version="1.0.0"
)

vector_store = None

HASH_FILE = Path("vectorstore/uploaded_files.json")


# ---------------------------------
# STEP 2: UPLOAD HASH MANAGEMENT
# ---------------------------------

def load_uploaded_hashes():

    if not HASH_FILE.exists():
        return set()

    try:
        with open(HASH_FILE, "r", encoding="utf-8") as file:
            return set(json.load(file))

    except (json.JSONDecodeError, OSError):
        raise RuntimeError(
            "Could not read uploaded_files.json. "
            "Please check the file before uploading."
        )


def save_uploaded_hashes(hashes):

    HASH_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(HASH_FILE, "w", encoding="utf-8") as file:
        json.dump(
            sorted(hashes),
            file,
            indent=4
        )


def calculate_file_hash(file_bytes):

    return hashlib.sha256(file_bytes).hexdigest()


# ---------------------------------
# STEP 3: VECTOR STORE MANAGEMENT
# ---------------------------------

def get_vector_store():

    global vector_store

    if vector_store is None:
        vector_store = load_vector_store()

    return vector_store


# ---------------------------------
# STEP 4: REQUEST MODEL
# ---------------------------------

class QuestionRequest(BaseModel):
    question: str


# ---------------------------------
# STEP 5: HOME ENDPOINT
# ---------------------------------

@app.get("/")
def home():

    return {
        "message": "Enterprise RAG Assistant API is running!"
    }


# ---------------------------------
# STEP 6: ASK QUESTION ENDPOINT
# ---------------------------------

@app.post("/ask")
def ask(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:

        db = get_vector_store()

        answer, documents = ask_question(
            question,
            db
        )

        # Create unique source citations.
        sources = []
        seen_sources = set()

        for doc in documents:

            source = {
                "file": doc.metadata.get(
                    "source",
                    "Unknown"
                ),
                "page": doc.metadata.get(
                    "page",
                    0
                ) + 1
            }

            source_key = (
                source["file"],
                source["page"]
            )

            if source_key not in seen_sources:

                seen_sources.add(source_key)
                sources.append(source)

        return {
            "question": question,
            "answer": answer,
            "sources": sources
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ---------------------------------
# STEP 7: PDF UPLOAD ENDPOINT
# ---------------------------------

@app.post("/upload")
async def upload_pdfs(
    files: list[UploadFile] = File(...)
):

    global vector_store

    if not files:

        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF."
        )

    all_documents = []

    uploaded_filenames = []
    skipped_files = []

    new_hashes = set()

    try:

        uploaded_hashes = load_uploaded_hashes()

        for file in files:

            filename = file.filename or "unknown.pdf"

            # Check PDF extension.
            if not filename.lower().endswith(".pdf"):

                raise HTTPException(
                    status_code=400,
                    detail=f"{filename} is not a PDF file."
                )

            # Read uploaded PDF.
            file_bytes = await file.read()

            if not file_bytes:

                raise HTTPException(
                    status_code=400,
                    detail=f"{filename} is empty."
                )

            # Calculate SHA-256 hash.
            file_hash = calculate_file_hash(file_bytes)

            # Skip duplicate PDFs.
            if (
                file_hash in uploaded_hashes
                or file_hash in new_hashes
            ):

                skipped_files.append(filename)
                continue

            # Extract PDF pages.
            documents = load_uploaded_pdf_bytes(
                file_bytes,
                filename
            )

            if not documents:

                raise HTTPException(
                    status_code=400,
                    detail=f"No readable text found in {filename}."
                )

            all_documents.extend(documents)

            uploaded_filenames.append(filename)

            new_hashes.add(file_hash)

        # Add only new documents to FAISS.
        if all_documents:

            get_vector_store()

            process_and_add_documents(
                all_documents
            )

            # Reload updated FAISS database.
            vector_store = load_vector_store()

            # Save hashes after successful indexing.
            uploaded_hashes.update(new_hashes)

            save_uploaded_hashes(
                uploaded_hashes
            )

        return {
            "message": "PDF upload process completed.",
            "uploaded_files": uploaded_filenames,
            "skipped_duplicate_files": skipped_files,
            "total_pages_processed": len(all_documents)
        }

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:

        for file in files:
            await file.close()
