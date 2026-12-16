
from src.vector_store import load_vector_store


# Load existing FAISS database
vector_store = load_vector_store()

# Get all stored document chunks
documents = list(
    vector_store.docstore._dict.values()
)

print("\n========== IT POLICY CHUNKS ==========")

for index, doc in enumerate(documents, start=1):

    source = doc.metadata.get("source", "")

    if "IT_Policy" in source:

        print(f"\nCHUNK {index}")

        print("Page:", doc.metadata.get("page", 0) + 1)

        print("Content:")
        print(doc.page_content)

        print("-" * 60)

print("\nInspection completed!")
