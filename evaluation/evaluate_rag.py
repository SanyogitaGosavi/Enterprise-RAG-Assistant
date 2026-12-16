
import json
import sys
import argparse
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer, util


# ==========================================
# STEP 1: PROJECT PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.vector_store import load_vector_store
from src.rag_pipeline import ask_question


# ==========================================
# STEP 2: COMMAND-LINE OPTIONS
# ==========================================

parser = argparse.ArgumentParser(
    description="Evaluate the Enterprise RAG system"
)

parser.add_argument(
    "--faithfulness",
    action="store_true",
    help="Enable source-based faithfulness evaluation"
)

args = parser.parse_args()


# ==========================================
# STEP 3: LOAD TEST DATA
# ==========================================

TEST_FILE = PROJECT_ROOT / "evaluation" / "test_questions.json"

with open(TEST_FILE, "r", encoding="utf-8") as file:
    test_questions = json.load(file)


# ==========================================
# STEP 4: LOAD VECTOR DATABASE
# ==========================================

print("\nLoading FAISS database...")

vector_store = load_vector_store()

if vector_store is None:
    raise RuntimeError("FAISS vector database could not be loaded.")

print("FAISS database loaded successfully!")


# ==========================================
# STEP 5: LOAD SEMANTIC MODEL
# ==========================================

print("\nLoading semantic evaluation model...")

evaluation_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Semantic model loaded successfully!")


# ==========================================
# STEP 6: COMMON TEXT HELPERS
# ==========================================

NOT_FOUND_MESSAGE = (
    "I could not find this information in the uploaded documents."
)


def normalize_text(text):

    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)

    return text.strip()


def split_answer_into_parts(answer):

    parts = re.split(
        r"[\n•*]+|(?<=[.!?])\s+",
        answer
    )

    cleaned_parts = []

    for part in parts:

        part = part.strip()

        if not part:
            continue

        # Ignore known answer-formatting boilerplate.
        if re.fullmatch(
            r"here is the final answer\s*:?",
            part,
            flags=re.IGNORECASE
        ):
            continue

        # Ignore standalone source-location references.
        if re.fullmatch(
            r"these instructions are found in policy text section\s+\d+\.?",
            part,
            flags=re.IGNORECASE
        ):
            continue

        # Remove introductory source attribution.
        # Example:
        # According to Section 5, employees should...
        part = re.sub(
            r"^(?:according to|based on|as stated in|"
            r"as mentioned in)\s+[^,;:]+[,;:]\s*",
            "",
            part,
            flags=re.IGNORECASE
        )

        # Ignore standalone attribution statements.
        attribution_only = re.match(
            r"^(?:according to|based on|as stated in|"
            r"as mentioned in|source:|reference:)\b",
            part,
            re.IGNORECASE
        )

        if attribution_only:
            continue

        if part.strip():
            cleaned_parts.append(part.strip())

    return cleaned_parts


def split_source_into_sentences(sources):

    sentences = []

    for doc in sources:

        content = doc.page_content.strip()

        source = doc.metadata.get(
            "source",
            "Unknown source"
        )

        page = doc.metadata.get("page")

        if isinstance(page, int):
            page += 1

        source_sentences = re.split(
            r"(?<=[.!?])\s+|\n+",
            content
        )

        for sentence in source_sentences:

            sentence = sentence.strip()

            if len(sentence.split()) >= 4:

                sentences.append({
                    "text": sentence,
                    "source": source,
                    "page": page
                })

    return sentences


# ==========================================
# STEP 7: SEMANTIC SIMILARITY HELPER
# ==========================================

def get_best_similarity_score(text, comparison_parts):

    if not comparison_parts:
        return 0.0

    text_embedding = evaluation_model.encode(
        text,
        convert_to_tensor=True
    )

    comparison_embeddings = evaluation_model.encode(
        comparison_parts,
        convert_to_tensor=True
    )

    scores = util.cos_sim(
        text_embedding,
        comparison_embeddings
    )[0]

    return scores.max().item()


# ==========================================
# STEP 8: LEXICAL EVIDENCE HELPER
# ==========================================

def get_lexical_evidence_score(claim, source_text):

    stop_words = {
        "the", "a", "an", "is", "are", "was", "were",
        "be", "been", "being", "to", "of", "in", "on",
        "at", "for", "and", "or", "but", "with", "by",
        "their", "they", "them", "this", "that", "it",
        "should", "must", "can", "could", "would",
        "will", "may", "might", "employee", "employees"
    }

    claim_words = {
        word for word in normalize_text(claim).split()
        if word not in stop_words
    }

    source_words = {
        word for word in normalize_text(source_text).split()
    }

    if not claim_words:
        return 0.0

    matched_words = claim_words.intersection(source_words)

    return len(matched_words) / len(claim_words)


# ==========================================
# STEP 9: CONTRADICTION CHECK
# ==========================================

def check_contradictions(answer, source_text):

    answer_lower = normalize_text(answer)
    source_lower = normalize_text(source_text)

    contradictions = []

    # --------------------------------------
    # CHECK 1: PASSWORD CONTRADICTION
    # --------------------------------------

    password_prohibition_exists = (
        "never include your password" in source_lower
        or "never include password" in source_lower
        or "passwords and authentication codes must never be shared"
        in source_lower
    )

    if password_prohibition_exists:

        answer_sentences = re.split(
            r"[\n.!?]+",
            answer_lower
        )

        for sentence in answer_sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            negative_instruction = re.search(
                r"\b(?:do not|don't|never|must not|mustn't|"
                r"should not|shouldn't|cannot|can't|avoid)\b"
                r".{0,60}\b(?:include|provide|share|send|submit)\b"
                r".{0,60}\b(?:passwords?|login credentials)\b",
                sentence
            )

            if negative_instruction:
                continue

            affirmative_instruction = re.search(
                r"\b(?:must|should|need to|have to|required to|"
                r"are required to)\b"
                r".{0,60}\b(?:include|provide|share|send|submit)\b"
                r".{0,60}\b(?:passwords?|login credentials)\b",
                sentence
            )

            if affirmative_instruction:

                contradictions.append(
                    "Answer instructs employees to include or share "
                    "passwords, but the source prohibits this."
                )

                break

    # --------------------------------------
    # CHECK 2: SOFTWARE CONTRADICTION
    # --------------------------------------

    software_prohibition_exists = (
        "install only software approved" in source_lower
        or "avoid installing unapproved applications" in source_lower
        or "do not use unlicensed or unauthorized applications"
        in source_lower
    )

    if software_prohibition_exists:

        software_contradiction_patterns = [

            r"\b(?:employees|users)\b.{0,40}"
            r"\b(?:can|may|are allowed to)\b.{0,40}"
            r"\binstall any software\b",

            r"\b(?:employees|users)\b.{0,40}"
            r"\b(?:can|may|are allowed to)\b.{0,40}"
            r"\binstall unapproved software\b",

            r"\binstall unapproved software\b",

            r"\binstall unauthorized software\b",

            r"\bno approval is required\b.{0,40}"
            r"\binstall software\b"
        ]

        for pattern in software_contradiction_patterns:

            if re.search(pattern, answer_lower):

                contradictions.append(
                    "Answer permits unapproved software, "
                    "but the source restricts software installation."
                )

                break

    return contradictions


# ==========================================
# STEP 10: SOURCE-BASED FAITHFULNESS
# ==========================================

def check_faithfulness(answer, sources):

    if normalize_text(answer) == normalize_text(NOT_FOUND_MESSAGE):

        return (
            "NOT APPLICABLE",
            "The system abstained because supporting information was not found."
        )

    if not sources:

        return (
            "REVIEW REQUIRED",
            "No source documents are available for checking."
        )

    answer_parts = split_answer_into_parts(answer)

    source_sentences = split_source_into_sentences(sources)

    if not answer_parts or not source_sentences:

        return (
            "REVIEW REQUIRED",
            "Could not extract sufficient answer or source statements."
        )

    source_text = "\n".join(
        item["text"] for item in source_sentences
    )

    # --------------------------------------
    # CHECK 1: DIRECT CONTRADICTIONS
    # --------------------------------------

    contradictions = check_contradictions(
        answer,
        source_text
    )

    if contradictions:

        return (
            "NOT SUPPORTED",
            "Contradiction detected: " + "; ".join(contradictions)
        )

    # --------------------------------------
    # CHECK 2: CLAIM-LEVEL EVIDENCE
    # --------------------------------------

    source_texts = [
        item["text"] for item in source_sentences
    ]

    unsupported_claims = []
    review_claims = []

    SUPPORTED_THRESHOLD = 0.55
    REVIEW_THRESHOLD = 0.40
    LEXICAL_SUPPORT_THRESHOLD = 0.65

    for claim in answer_parts:

        # Preserve the original minimum length rule.
        if len(claim.split()) < 3:
            continue

        semantic_score = get_best_similarity_score(
            claim,
            source_texts
        )

        lexical_score = max(
            get_lexical_evidence_score(claim, source)
            for source in source_texts
        )

        print(f"\nFaithfulness claim: {claim}")
        print(f"Best source similarity: {semantic_score:.4f}")
        print(f"Lexical evidence score: {lexical_score:.4f}")

        # Strong semantic evidence or word overlap.
        if (
            semantic_score >= SUPPORTED_THRESHOLD
            or lexical_score >= LEXICAL_SUPPORT_THRESHOLD
        ):
            continue

        if (
            semantic_score < REVIEW_THRESHOLD
            and lexical_score < 0.30
        ):

            unsupported_claims.append(claim)

        else:

            review_claims.append(claim)

    # --------------------------------------
    # CHECK 3: FINAL FAITHFULNESS VERDICT
    # --------------------------------------

    if unsupported_claims:

        reason = (
            "The following claims do not have sufficient "
            "evidence in the retrieved source text: "
            + " | ".join(unsupported_claims)
        )

        return "NOT SUPPORTED", reason

    if review_claims:

        reason = (
            "Some claims need manual review because their "
            "source support is uncertain: "
            + " | ".join(review_claims)
        )

        return "REVIEW REQUIRED", reason

    return (
        "SUPPORTED",
        "All checked answer statements have sufficient "
        "semantic or lexical evidence in the retrieved sources. "
        "No configured contradiction rule was triggered."
    )


# ==========================================
# STEP 11: KEYWORD CHECK
# ==========================================

def check_keywords(answer, required_keywords):

    if not required_keywords:
        return True, []

    answer_lower = normalize_text(answer)

    answer_parts = split_answer_into_parts(answer)

    missing_keywords = []

    KEYWORD_THRESHOLD = 0.45

    for keyword in required_keywords:

        keyword_lower = normalize_text(keyword)

        if keyword_lower in answer_lower:
            continue

        score = get_best_similarity_score(
            keyword,
            answer_parts
        )

        if score < KEYWORD_THRESHOLD:

            missing_keywords.append(keyword)

    return len(missing_keywords) == 0, missing_keywords


# ==========================================
# STEP 12: COMPLETENESS CHECK
# ==========================================

def check_completeness(answer, required_points):

    if not required_points:
        return "NOT CONFIGURED", []

    answer_parts = split_answer_into_parts(answer)

    if not answer_parts:
        return "FAIL", required_points

    missing_points = []

    COMPLETENESS_THRESHOLD = 0.45

    for point in required_points:

        best_score = get_best_similarity_score(
            point,
            answer_parts
        )

        print(
            f"\nCompleteness score for '{point}': "
            f"{best_score:.4f}"
        )

        if best_score < COMPLETENESS_THRESHOLD:

            missing_points.append(point)

    if missing_points:
        return "FAIL", missing_points

    return "PASS", []


# ==========================================
# STEP 13: MAIN EVALUATION
# ==========================================

def main():

    print("\n========== RAG EVALUATION ==========")

    if args.faithfulness:

        print("Faithfulness evaluation: ENABLED")

    else:

        print("Faithfulness evaluation: DISABLED")
        print("Running lightweight evaluation mode.")

    passed = 0
    failed = 0

    review_required = 0
    faithfulness_not_supported = 0
    faithfulness_supported = 0
    faithfulness_not_applicable = 0

    SIMILARITY_THRESHOLD = 0.60

    total = len(test_questions)

    # ======================================
    # RUN EVERY TEST
    # ======================================

    for index, test in enumerate(test_questions, start=1):

        question = test["question"]
        expected_answer = test["expected_answer"]

        required_keywords = test.get(
            "required_keywords",
            []
        )

        required_points = test.get(
            "required_points",
            []
        )

        print("\n===================================")
        print(f"TEST {index}")
        print("===================================")

        print("\nQuestion:", question)

        # ----------------------------------
        # STEP 14: GENERATE RAG ANSWER
        # ----------------------------------

        actual_answer, sources = ask_question(
            question,
            vector_store
        )

        print("\nExpected Answer:")
        print(expected_answer)

        print("\nActual Answer:")
        print(actual_answer)

        # ----------------------------------
        # STEP 15: KEYWORD CHECK
        # ----------------------------------

        keyword_pass, missing_keywords = check_keywords(
            actual_answer,
            required_keywords
        )

        print(
            "\nKeyword Check:",
            "PASS" if keyword_pass else "FAIL"
        )

        if missing_keywords:
            print("Missing Keywords:", missing_keywords)

        # ----------------------------------
        # STEP 16: SEMANTIC SIMILARITY
        # ----------------------------------

        expected_embedding = evaluation_model.encode(
            expected_answer,
            convert_to_tensor=True
        )

        actual_embedding = evaluation_model.encode(
            actual_answer,
            convert_to_tensor=True
        )

        similarity_score = util.cos_sim(
            expected_embedding,
            actual_embedding
        ).item()

        semantic_pass = (
            similarity_score >= SIMILARITY_THRESHOLD
        )

        print(
            "\nSemantic Similarity:",
            round(similarity_score, 4)
        )

        print(
            "Semantic Check:",
            "PASS" if semantic_pass else "FAIL"
        )

        # ----------------------------------
        # STEP 17: COMPLETENESS CHECK
        # ----------------------------------

        completeness_result, missing_points = (
            check_completeness(
                actual_answer,
                required_points
            )
        )

        print(
            "\nCompleteness Check:",
            completeness_result
        )

        if missing_points:

            print("Missing Important Points:")

            for point in missing_points:
                print("-", point)

        # ----------------------------------
        # STEP 18: FAITHFULNESS CHECK
        # ----------------------------------

        if args.faithfulness:

            faithfulness_result, faithfulness_reason = (
                check_faithfulness(
                    actual_answer,
                    sources
                )
            )

            print(
                "\nFaithfulness Diagnostic:",
                faithfulness_result
            )

            print("Reason:", faithfulness_reason)

            if faithfulness_result == "REVIEW REQUIRED":
                review_required += 1

            elif faithfulness_result == "NOT SUPPORTED":
                faithfulness_not_supported += 1

            elif faithfulness_result == "SUPPORTED":
                faithfulness_supported += 1

            elif faithfulness_result == "NOT APPLICABLE":
                faithfulness_not_applicable += 1

        else:

            faithfulness_result = "SKIPPED"

            print("\nFaithfulness Diagnostic: SKIPPED")

        # ----------------------------------
        # STEP 19: FINAL TEST RESULT
        # ----------------------------------

        completeness_pass = (
            completeness_result in [
                "PASS",
                "NOT CONFIGURED"
            ]
        )

        faithfulness_pass = (
            not args.faithfulness
            or faithfulness_result in [
                "SUPPORTED",
                "NOT APPLICABLE"
            ]
        )

        if (
            keyword_pass
            and semantic_pass
            and completeness_pass
            and faithfulness_pass
        ):

            print("\nResult: PASS")
            passed += 1

        else:

            print("\nResult: FAIL")
            failed += 1

    # ======================================
    # STEP 20: FINAL SUMMARY
    # ======================================

    pass_percentage = (
        (passed / total) * 100
        if total > 0 else 0
    )

    print("\n========== FINAL EVALUATION ==========")

    print("Total Tests:", total)
    print("Passed:", passed)
    print("Failed:", failed)

    print(f"Pass Percentage: {pass_percentage:.2f}%")

    if args.faithfulness:

        print("\nFaithfulness Summary:")
        print("Supported:", faithfulness_supported)
        print("Not Supported:", faithfulness_not_supported)
        print("Review Required:", review_required)
        print("Not Applicable:", faithfulness_not_applicable)

    else:

        print("\nFaithfulness: Not evaluated")

    print("\nEvaluation Completed!")

    print("\nEvaluation Metrics:")
    print("1. Keyword Check")
    print("2. Semantic Similarity")
    print("3. Completeness Check")
    print("4. Source-based Faithfulness Check")

    print("\nImportant Notes:")

    print(
        "PASS requires keyword, semantic, configured completeness "
        "and, when enabled, faithfulness checks."
    )

    print(
        "NOT SUPPORTED fails the test. "
        "REVIEW REQUIRED also fails the test for safety."
    )

    print(
        "Semantic similarity is approximate. "
        "Review borderline results manually."
    )

    print(
        "Faithfulness similarity and lexical overlap are "
        "evidence-matching diagnostics, not guaranteed "
        "logical entailment tests."
    )


# ==========================================
# STEP 21: RUN PROGRAM
# ==========================================

if __name__ == "__main__":
    main()
