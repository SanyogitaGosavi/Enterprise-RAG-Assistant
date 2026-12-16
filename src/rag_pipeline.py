
from langchain_ollama import ChatOllama

from src.vector_store import load_vector_store
from src.hybrid_search import hybrid_search
from src.reranker import rerank_documents


# ==================================================
# CONFIGURATION
# ==================================================

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0,
    num_predict=220,
    num_ctx=4096
)

SIMILARITY_THRESHOLD = 1.2
RETRIEVAL_COUNT = 10
FINAL_CHUNK_COUNT = 5
MAX_CONTEXT_CHARACTERS = 5000

NOT_FOUND_MESSAGE = (
    "I could not find this information in the uploaded documents."
)


# ==================================================
# DOCUMENT HELPERS
# ==================================================

def get_document_key(doc):
    """Create a unique key for each document chunk."""

    return (
        doc.metadata.get("source", ""),
        doc.metadata.get("page", ""),
        doc.page_content.strip()
    )


def organize_documents(documents):
    """Remove duplicate chunks while preserving order."""

    unique_documents = []
    seen_keys = set()

    for doc in documents:
        key = get_document_key(doc)

        if key not in seen_keys:
            unique_documents.append(doc)
            seen_keys.add(key)

    return unique_documents


# ==================================================
# RELEVANT CHUNK SELECTION
# ==================================================

def filter_reranked_documents(ranked_documents, question):
    """
    Select the highest-ranked chunks and add a relevant
    supporting chunk when it contains useful topic details.
    """

    if not ranked_documents:
        return []

    # Start with the highest-ranked chunks.
    selected_documents = [
        doc
        for doc, score in ranked_documents[:FINAL_CHUNK_COUNT]
    ]

    question_lower = question.lower()

    # Topic terms help avoid missing important supporting details.
    topic_keywords = {
        "phishing": [
            "phishing",
            "suspicious email",
            "suspicious links",
            "sender's address",
            "unexpected emails"
        ],
        "lost_device": [
            "lost device",
            "lost company device",
            "laptop is lost",
            "laptop is stolen",
            "lost, stolen, or damaged"
        ],
        "software": [
            "software installation",
            "approved software",
            "software approved",
            "new software"
        ],
        "support_ticket": [
            "support ticket",
            "error message",
            "time the issue occurred",
            "affected device or application"
        ],
        "file_storage": [
            "company files",
            "storage locations",
            "file-sharing services",
            "approved systems"
        ]
    }

    selected_topic = None

    for topic, keywords in topic_keywords.items():
        if any(keyword in question_lower for keyword in keywords):
            selected_topic = topic
            break

    # Look beyond the initial selection for a missing topic chunk.
    if selected_topic:

        topic_terms = topic_keywords[selected_topic]

        selected_keys = {
            get_document_key(doc)
            for doc in selected_documents
        }

        for doc, score in ranked_documents[FINAL_CHUNK_COUNT:]:

            content = doc.page_content.lower()

            contains_topic = any(
                term in content for term in topic_terms
            )

            if (
                contains_topic
                and get_document_key(doc) not in selected_keys
            ):
                selected_documents.append(doc)
                break

    return organize_documents(selected_documents)


# ==================================================
# CONTEXT PREPARATION
# ==================================================

def prepare_context(documents):
    """Prepare source-labelled context for the LLM."""

    context_parts = []
    total_characters = 0

    for doc in documents:

        source = doc.metadata.get(
            "source", "Unknown source"
        )

        page = doc.metadata.get(
            "page", "Unknown page"
        )

        if isinstance(page, int):
            display_page = page + 1
        else:
            display_page = page

        content = doc.page_content.strip()

        chunk_text = (
            f"Source: {source}\n"
            f"Page: {display_page}\n"
            f"Policy text:\n{content}"
        )

        remaining = MAX_CONTEXT_CHARACTERS - total_characters

        if remaining <= 0:
            break

        if len(chunk_text) > remaining:

            if remaining > 200:
                context_parts.append(chunk_text[:remaining])

            break

        context_parts.append(chunk_text)
        total_characters += len(chunk_text)

    return "\n\n".join(context_parts)


# ==================================================
# GROUNDED ANSWER GENERATION
# ==================================================

def generate_grounded_answer(question, context):
    """
    Generate a complete answer using only retrieved
    policy information.
    """

    prompt = f"""
You are an accurate Enterprise HR and IT Policy Assistant.

Your task is to answer the employee's question using ONLY
the supplied policy context.

STRICT RULES:

1. Use only facts explicitly supported by the policy context.
2. Answer the exact question asked.
3. Identify every distinct instruction that directly
   answers the employee's question.
4. Include all relevant actions, warnings, conditions,
   and restrictions found in the context.
5. Never omit an important instruction that directly
   answers the question.
6. Use numbered points when multiple actions are required.
7. Preserve the original meaning of each policy instruction.
8. Do not invent procedures, recommendations, examples,
   reasons, or explanations.
9. Do not use outside knowledge.
10. Do not include unrelated policy information.
11. If the context does not contain enough information
    to answer, respond exactly:
    "{NOT_FOUND_MESSAGE}"
12. Keep the answer clear, direct and easy to understand.

COMPLETENESS CHECK:

Before writing your final answer:
- Identify all relevant instructions in the context.
- Check that each relevant instruction is included.
- Make sure no important action or warning is missing.
- Only include information supported by the context.

POLICY CONTEXT:

{context}

EMPLOYEE QUESTION:

{question}

FINAL ANSWER:
"""

    response = llm.invoke(prompt)

    answer = response.content.strip()

    if not answer:
        return NOT_FOUND_MESSAGE

    return answer


# ==================================================
# MAIN RAG PIPELINE
# ==================================================

def ask_question(question, vector_store):

    print("\n========== RAG PIPELINE STARTED ==========")
    print("User Question:", question)

    if not question or not question.strip():
        return "Please enter a valid question.", []

    # ----------------------------------------------
    # STEP 1: FAISS SIMILARITY SEARCH
    # ----------------------------------------------

    print("\nRunning FAISS similarity search...")

    faiss_results = vector_store.similarity_search_with_score(
        question,
        k=RETRIEVAL_COUNT
    )

    if not faiss_results:
        print("No documents retrieved.")
        return NOT_FOUND_MESSAGE, []

    best_score = float(faiss_results[0][1])

    print(f"Best FAISS Score: {best_score:.4f}")
    print(f"Similarity Threshold: {SIMILARITY_THRESHOLD}")

    # FAISS L2 distance: lower score means closer match.
    if best_score >= SIMILARITY_THRESHOLD:
        print("No sufficiently relevant documents found.")
        return NOT_FOUND_MESSAGE, []

    print("FAISS relevance check passed.")

    # ----------------------------------------------
    # STEP 2: HYBRID SEARCH
    # ----------------------------------------------

    print("\nRunning BM25 + FAISS Hybrid Search...")

    retrieved_documents = hybrid_search(
        question,
        vector_store,
        k=RETRIEVAL_COUNT
    )

    if not retrieved_documents:
        print("Hybrid search returned no documents.")
        return NOT_FOUND_MESSAGE, []

    # ----------------------------------------------
    # STEP 3: REMOVE DUPLICATES
    # ----------------------------------------------

    unique_documents = organize_documents(
        retrieved_documents
    )

    print("Unique Retrieved Chunks:", len(unique_documents))

    # ----------------------------------------------
    # STEP 4: CROSS-ENCODER RERANKING
    # ----------------------------------------------

    print("\nReranking search results...")

    ranked_documents = rerank_documents(
        question,
        unique_documents
    )

    if not ranked_documents:
        print("Reranking returned no documents.")
        return NOT_FOUND_MESSAGE, []

    print("\n========== RERANKING DETAILS ==========")

    for index, (doc, score) in enumerate(
        ranked_documents[:RETRIEVAL_COUNT],
        start=1
    ):

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        if isinstance(page, int):
            page += 1

        print(f"\nResult {index}")
        print(f"Score: {score}")
        print(f"Source: {source}")
        print(f"Page: {page}")
        print("Content:", doc.page_content[:400])

    # ----------------------------------------------
    # STEP 5: SELECT RELEVANT CHUNKS
    # ----------------------------------------------

    print("\nSelecting relevant chunks...")

    final_documents = filter_reranked_documents(
        ranked_documents,
        question
    )

    if not final_documents:
        print("No relevant chunks selected.")
        return NOT_FOUND_MESSAGE, []

    print("Selected Relevant Chunks:", len(final_documents))

    # ----------------------------------------------
    # STEP 6: PREPARE CONTEXT
    # ----------------------------------------------

    context = prepare_context(final_documents)

    print("\nContext Characters:", len(context))
    print("\n========== CONTEXT SENT TO LLM ==========")
    print(context)
    print("\n=========================================")

    if not context.strip():
        return NOT_FOUND_MESSAGE, []

    # ----------------------------------------------
    # STEP 7: GENERATE GROUNDED ANSWER
    # ----------------------------------------------

    print("\nGenerating final answer...")

    try:
        answer = generate_grounded_answer(
            question,
            context
        )

    except Exception as error:
        print("\nLLM Generation Error:", error)
        raise

    print("\nRAG PIPELINE COMPLETED.")

    return answer, final_documents


# ==================================================
# TERMINAL CHATBOT
# ==================================================

if __name__ == "__main__":

    print("\nLoading FAISS vector store...")

    vector_store = load_vector_store()

    if vector_store is None:
        print("Vector store could not be loaded.")
        raise SystemExit(1)

    print("\nEnterprise RAG Assistant is ready!")
    print("Type 'exit' to stop the chatbot.")

    while True:

        question = input("\nAsk your question: ").strip()

        if question.lower() in ["exit", "quit", "stop"]:
            print("\nChatbot stopped.")
            break

        if not question:
            print("Please enter a question.")
            continue

        answer, sources = ask_question(
            question,
            vector_store
        )

        print("\nAnswer:")
        print(answer)

        print("\nSources:")

        if sources:

            for doc in sources:

                source = doc.metadata.get(
                    "source", "Unknown source"
                )

                page = doc.metadata.get(
                    "page", "Unknown page"
                )

                if isinstance(page, int):
                    page += 1

                print(f"- {source}, Page {page}")

        else:
            print("No sources available.")
