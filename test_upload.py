
from pathlib import Path

from src.document_loader import load_uploaded_pdf


# Select an existing sample PDF
pdf_path = Path("data/documents/Sample_Company_IT_Policy.pdf")


# Simulate a Streamlit uploaded file
class TestUploadedFile:

    def __init__(self, file_path):
        self.name = file_path.name
        self._content = file_path.read_bytes()

    def getvalue(self):
        return self._content


uploaded_file = TestUploadedFile(pdf_path)

# Load uploaded PDF
documents = load_uploaded_pdf(uploaded_file)

print("\nTotal pages extracted:", len(documents))

for document in documents:

    print("\nFile:", document.metadata["source"])
    print("Page:", document.metadata["page_label"])
    print("Content:")
    print(document.page_content[:300])
