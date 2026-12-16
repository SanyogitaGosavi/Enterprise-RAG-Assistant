
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Enterprise RAG Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Enterprise AI Knowledge Assistant")

st.write(
    "Upload company documents and ask questions using AI."
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Check FastAPI connection
try:
    response = requests.get(
        f"{API_URL}/",
        timeout=5
    )

    response.raise_for_status()

    st.sidebar.success("Backend connected!")

except requests.RequestException:
    st.sidebar.error("Backend is not connected.")

    st.error(
        "Please start the FastAPI server first."
    )

    st.stop()

# PDF Upload Section
st.sidebar.header("📄 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    st.sidebar.write(
        f"Selected PDFs: {len(uploaded_files)}"
    )

    if st.sidebar.button("Add to Knowledge Base"):

        files_to_upload = [
            (
                "files",
                (
                    file.name,
                    file.getvalue(),
                    "application/pdf"
                )
            )
            for file in uploaded_files
        ]

        with st.spinner("Processing uploaded PDFs..."):

            try:
                response = requests.post(
                    f"{API_URL}/upload",
                    files=files_to_upload,
                    timeout=300
                )

                response.raise_for_status()

                result = response.json()

                st.sidebar.success(
                    result["message"]
                )

                if result.get("uploaded_files"):

                    st.sidebar.write("Successfully uploaded:")

                    for filename in result["uploaded_files"]:
                        st.sidebar.write(f"📄 {filename}")

                if result.get("skipped_duplicate_files"):

                    st.sidebar.warning("Duplicate PDFs skipped:")

                    for filename in result["skipped_duplicate_files"]:
                        st.sidebar.write(f"📄 {filename}")

                st.sidebar.write(
                    "Pages processed: "
                    f"{result.get('total_pages_processed', 0)}"
                )

            except requests.RequestException as e:

                st.sidebar.error(
                    f"Upload failed: {e}"
                )

                if e.response is not None:
                    st.sidebar.error(e.response.text)

# Chat Section
st.subheader("💬 Chat with Your Documents")

# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        if (
            message["role"] == "assistant"
            and message.get("sources")
        ):

            with st.expander("View Sources"):

                for source in message["sources"]:

                    st.write(
                        f"📄 {source['file']} "
                        f"- Page {source['page']}"
                    )

# Chat Input
question = st.chat_input(
    "Ask a question about your documents..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:
                response = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": question
                    },
                    timeout=300
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]

                sources = result.get("sources", [])

                st.write(answer)

                if sources:

                    with st.expander("View Sources"):

                        for source in sources:

                            st.write(
                                f"📄 {source['file']} "
                                f"- Page {source['page']}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.RequestException as e:

                st.error(
                    f"Could not get an answer: {e}"
                )

                if e.response is not None:
                    st.error(e.response.text)