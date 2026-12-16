
from rank_bm25 import BM25Okapi


# ---------------------------------
# STEP 1: CREATE BM25 SEARCH MODEL
# ---------------------------------

def create_bm25_search(vector_store):

    # Get all documents stored in FAISS
    documents = list(
        vector_store.docstore._dict.values()
    )

    if not documents:
        raise ValueError("No documents found in FAISS.")

    # Convert document text into lowercase words
    tokenized_documents = [
        doc.page_content.lower().split()
        for doc in documents
    ]

    # Create BM25 model
    bm25_model = BM25Okapi(tokenized_documents)

    return bm25_model, documents


# ---------------------------------
# STEP 2: BM25 KEYWORD SEARCH
# ---------------------------------

def bm25_search(question, bm25_model, documents, k=5):

    tokenized_question = question.lower().split()

    scores = bm25_model.get_scores(tokenized_question)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices[:k]:

        if scores[index] > 0:
            results.append(documents[index])

    return results


# ---------------------------------
# STEP 3: COMBINE BM25 + FAISS
# USING RECIPROCAL RANK FUSION
# ---------------------------------

def hybrid_search(question, vector_store, k=5):

    # Create BM25 model
    bm25_model, documents = create_bm25_search(
        vector_store
    )

    # Get BM25 results
    bm25_results = bm25_search(
        question,
        bm25_model,
        documents,
        k=k
    )

    # Get FAISS semantic search results
    faiss_results = vector_store.similarity_search(
        question,
        k=k
    )

    # Store combined ranking scores
    combined_scores = {}
    document_lookup = {}

    # Add BM25 ranking
    for rank, doc in enumerate(bm25_results, start=1):

        key = (
            doc.metadata.get("source", ""),
            doc.metadata.get("page", 0),
            doc.page_content
        )

        combined_scores[key] = (
            combined_scores.get(key, 0) + 1 / (60 + rank)
        )

        document_lookup[key] = doc

    # Add FAISS ranking
    for rank, doc in enumerate(faiss_results, start=1):

        key = (
            doc.metadata.get("source", ""),
            doc.metadata.get("page", 0),
            doc.page_content
        )

        combined_scores[key] = (
            combined_scores.get(key, 0) + 1 / (60 + rank)
        )

        document_lookup[key] = doc

    # Sort by combined ranking score
    ranked_keys = sorted(
        combined_scores,
        key=lambda key: combined_scores[key],
        reverse=True
    )

    # Return top combined documents
    final_results = [
        document_lookup[key]
        for key in ranked_keys[:k]
    ]

    return final_results


# ---------------------------------
# STEP 4: TEST HYBRID SEARCH
# ---------------------------------

if __name__ == "__main__":

    from src.vector_store import load_vector_store

    print("\nLoading FAISS database...")

    vector_store = load_vector_store()

    question = "What is the company password policy?"

    print("\nQuestion:", question)

    results = hybrid_search(
        question,
        vector_store,
        k=5
    )

    print("\n========== HYBRID SEARCH RESULTS ==========")

    for index, doc in enumerate(results, start=1):

        print(f"\nResult {index}")

        print("Content:")
        print(doc.page_content[:300])

        print("Source:", doc.metadata.get("source", "Unknown"))

        print(
            "Page:",
            doc.metadata.get("page", 0) + 1
        )

    print("\nHybrid search testing completed!")
