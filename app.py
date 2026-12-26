import hashlib

import streamlit as st

from document_loader import extract_pdf, chunk_pages
from vector_store import VectorStore
from rag_pipeline import generate_answer, rewrite_question
from workflows.agent_graph import agent_graph

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="EnterpriseMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("EnterpriseMind AI")
st.subheader("Intelligent Multi-Document RAG Assistant")

st.write(
    "Upload multiple PDF documents and ask questions "
    "using Retrieval-Augmented Generation."
)


# --------------------------------------------------
# 2. SESSION STATE INITIALIZATION
# --------------------------------------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "document_id" not in st.session_state:
    st.session_state.document_id = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------------------------
# 3. SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("Document Management")

    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.divider()

    st.subheader("Application Features")

    st.markdown(
        """
        - Multiple PDF support
        - Semantic search
        - FAISS vector database
        - Groq LLM integration
        - Conversational memory
        - Source citations
        """
    )

    st.divider()

    if st.button("Clear Chat History"):
        st.session_state.chat_history = []
        st.success("Conversation cleared.")


# --------------------------------------------------
# 4. DOCUMENT PROCESSING
# --------------------------------------------------

if uploaded_files:

    files_data = [
        (file.name, file.getvalue())
        for file in uploaded_files
    ]

    # Create a unique ID for the uploaded document set.
    # Including lengths avoids ambiguity between files.

    document_hash = hashlib.sha256()

    for filename, file_bytes in files_data:
        name_bytes = filename.encode("utf-8")

        document_hash.update(len(name_bytes).to_bytes(8, "big"))
        document_hash.update(name_bytes)

        document_hash.update(len(file_bytes).to_bytes(8, "big"))
        document_hash.update(file_bytes)

    document_id = document_hash.hexdigest()

    if st.session_state.document_id != document_id:

        st.session_state.vector_store = None
        st.session_state.document_id = None
        st.session_state.chat_history = []

        with st.spinner("Processing uploaded documents..."):

            try:

                all_chunks = []

                for filename, file_bytes in files_data:

                    pages = extract_pdf(file_bytes)

                    chunks = chunk_pages(pages)

                    for chunk in chunks:
                        chunk["filename"] = filename

                    all_chunks.extend(chunks)

                if not all_chunks:
                    raise ValueError(
                        "No readable text found in the PDFs. "
                        "Scanned documents may require OCR."
                    )

                store = VectorStore()

                store.build(all_chunks)

                st.session_state.vector_store = store
                st.session_state.document_id = document_id

                st.success(
                    f"Successfully processed "
                    f"{len(uploaded_files)} PDF document(s) "
                    f"into {len(all_chunks)} chunks."
                )

            except Exception as error:

                st.error(
                    f"Document processing failed: {error}"
                )

    else:

        st.success(
            f"{len(uploaded_files)} document(s) ready for questions."
        )

else:

    st.session_state.vector_store = None
    st.session_state.document_id = None
    st.session_state.chat_history = []

    st.info(
        "Upload one or more PDF documents from the sidebar "
        "to start asking questions."
    )


# --------------------------------------------------
# 5. CHAT INTERFACE
# --------------------------------------------------

st.markdown("## Chat with Your Documents")

# Display previous conversation messages.

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.write(message["content"])

        # Display saved citations for assistant responses.

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("View Sources"):

                    for i, source in enumerate(sources, start=1):

                        st.markdown(
                            f"**Source {i}: "
                            f"{source.get('filename', 'Unknown')} "
                            f"(Page {source['page']})**"
                        )

                        st.write(source["text"])

                        st.caption(
                            f"Similarity score: "
                            f"{source['score']:.3f}"
                        )


# --------------------------------------------------
# 6. USER QUESTION INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your uploaded PDFs",
    disabled=st.session_state.vector_store is None
)


# --------------------------------------------------
# 7. CONVERSATIONAL RAG PIPELINE
# --------------------------------------------------

if question:

    # Show user message.

    with st.chat_message("user"):
        st.write(question)

    # Generate AI response.

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                # Step 1: Rewrite follow-up questions
                standalone_question = rewrite_question(
                    question,
                    st.session_state.chat_history
                )

                # Step 2: Execute LangGraph workflow
                result = agent_graph.invoke({
                    "question": standalone_question,
                    "vector_store": st.session_state.vector_store
                })

                # Step 3: Extract the AI answer and sources
                answer = result["answer"]
                results = result.get("sources", [])

                # Step 4: Display the answer
                st.write(answer)

                # Step 5: Display source citations.

                if results:

                    with st.expander("View Sources"):

                        for i, result in enumerate(
                            results,
                            start=1
                        ):

                            st.markdown(
                                f"**Source {i}: "
                                f"{result.get('filename', 'Unknown')} "
                                f"(Page {result['page']})**"
                            )

                            st.write(result["text"])

                            st.caption(
                                f"Similarity score: "
                                f"{result['score']:.3f}"
                            )

                # Step 6: Save conversation history.

                st.session_state.chat_history.extend(
                    [
                        {
                            "role": "user",
                            "content": question
                        },
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": results
                        }
                    ]
                )

            except Exception as error:

                st.error(
                    f"Answer generation failed: {error}"
                )


# --------------------------------------------------
# 8. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "EnterpriseMind AI | "
    "Built with Python, Streamlit, FAISS, "
    "Sentence Transformers and Groq"
)