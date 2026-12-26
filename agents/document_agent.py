from rag_pipeline import generate_answer


def document_agent(question, vector_store):
    """
    Retrieve information from uploaded PDFs
    and generate a grounded answer.
    """

    if vector_store is None:
        return {
            "answer": "Please upload PDF documents first.",
            "sources": []
        }

    results = vector_store.search(question, top_k=4)

    if not results:
        return {
            "answer": "No relevant document information found.",
            "sources": []
        }

    answer = generate_answer(question, results)

    return {
        "answer": answer,
        "sources": results
    }