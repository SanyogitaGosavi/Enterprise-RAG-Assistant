
# Enterprise Multi-Document RAG Assistant

An AI-powered question-answering system that retrieves information from multiple PDF documents and generates context-grounded answers using Retrieval-Augmented Generation (RAG).

## Project Features

- Multi-document PDF processing
- Dynamic PDF upload
- Text cleaning and chunking
- Sentence Transformer embeddings
- FAISS vector database
- Hybrid search using FAISS and BM25
- Cross-Encoder reranking
- Llama 3.2 local LLM integration through Ollama
- Context-grounded answer generation
- Source and page information
- SHA256-based duplicate document detection
- FastAPI backend
- Streamlit frontend
- Custom RAG evaluation framework

## Technology Stack

- Python
- LangChain
- Llama 3.2
- Ollama
- Sentence Transformers
- FAISS
- BM25
- Cross-Encoder
- FastAPI
- Streamlit

## RAG Workflow

1. Load PDF documents.
2. Extract and clean text.
3. Split text into chunks.
4. Generate embeddings.
5. Store embeddings in FAISS.
6. Retrieve relevant chunks using hybrid search.
7. Rerank retrieved chunks.
8. Prepare relevant context.
9. Generate answers using the LLM.

## Project Structure

```text
Enterprise-RAG-Assistant/
├── backend/
├── data/
│   └── documents/
├── evaluation/
├── frontend/
├── src/
├── .gitignore
├── test_chunks.py
└── test_upload.py