
from sentence_transformers import CrossEncoder


# ---------------------------------
# STEP 1: LOAD RERANKING MODEL
# ---------------------------------

reranker_model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


# ---------------------------------
# STEP 2: RERANK DOCUMENTS
# ---------------------------------

def rerank_documents(question, documents):

    if not documents:
        return []

    # Create question and document pairs
    pairs = [
        (question, doc.page_content)
        for doc in documents
    ]

    # Calculate relevance scores
    scores = reranker_model.predict(pairs)

    # Combine documents with scores
    ranked_documents = list(zip(documents, scores))

    # Sort highest relevance score first
    ranked_documents.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return ranked_documents


# ---------------------------------
# STEP 3: TEST RERANKER
# ---------------------------------

if __name__ == "__main__":

    question = "What is the company password policy?"

    sample_documents = [
        "Employees must use unique and strong passwords.",
        "Employees should install only IT-approved software.",
        "Employees should report phishing emails."
    ]

    pairs = [
        (question, document)
        for document in sample_documents
    ]

    scores = reranker_model.predict(pairs)

    # Combine documents and scores
    results = list(zip(sample_documents, scores))

    # Sort by relevance
    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    print("\nReranking Test Results:")

    for document, score in results:

        print("\nScore:", round(float(score), 4))
        print("Document:", document)
