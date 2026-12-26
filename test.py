from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app, sessions


client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_query_validation():
    response = client.post(
        "/query",
        json={"question": ""}
    )

    assert response.status_code == 422


def test_missing_session():
    response = client.post(
        "/query",
        json={
            "question": "Summarize the document",
            "session_id": "nonexistent-session"
        }
    )

    assert response.status_code == 404


def test_sql_query():
    with patch("backend.main.agent_graph.invoke") as mock_graph:

        mock_graph.return_value = {
            "answer": "Total sales revenue: ₹148,500.00",
            "route": "sql",
            "sources": []
        }

        response = client.post(
            "/query",
            json={
                "question": "What is total revenue?"
            }
        )

        assert response.status_code == 200
        assert response.json()["route"] == "sql"


def test_document_query():
    session_id = "test-session"

    sessions[session_id] = object()

    try:
        with patch("backend.main.agent_graph.invoke") as mock_graph:

            mock_graph.return_value = {
                "answer": "Document summary",
                "route": "document",
                "sources": [
                    {
                        "filename": "sample.pdf",
                        "page": 1,
                        "text": "Example document text",
                        "score": 0.95
                    }
                ]
            }

            response = client.post(
                "/query",
                json={
                    "question": "Summarize the document",
                    "session_id": session_id
                }
            )

            assert response.status_code == 200
            assert response.json()["route"] == "document"
            assert len(response.json()["sources"]) == 1

    finally:
        sessions.pop(session_id, None)


def test_invalid_upload():
    response = client.post(
        "/upload",
        files={
            "file": (
                "example.txt",
                b"This is not a PDF",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400