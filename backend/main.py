from uuid import uuid4
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

from document_loader import extract_pdf, chunk_pages
from vector_store import VectorStore
from workflows.agent_graph import agent_graph
import logging

logger = logging.getLogger(__name__)

app = FastAPI(
    title="EnterpriseMind AI API",
    description="Agentic AI platform for document and SQL analytics",
    version="1.1.0"
)
@app.get("/")
def home():
    return {
        "project": "EnterpriseMind AI 2.0",
        "status": "running",
        "description": (
            "Agentic AI platform with RAG, "
            "LangGraph, SQL analytics and FastAPI"
        ),
        "api_documentation": "/docs",
        "health_check": "/health"
    }



# In-memory session storage.
# Suitable for local development, not production.
sessions = {}
sessions_lock = Lock()

MAX_FILE_SIZE = 20 * 1024 * 1024


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = None


class QueryResponse(BaseModel):
    answer: str
    route: str
    sources: list[dict]


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "EnterpriseMind AI"
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported."
        )

    file_bytes = await file.read(MAX_FILE_SIZE + 1)

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF exceeds the 20 MB limit."
        )

    try:
        pages = extract_pdf(file_bytes)
        chunks = chunk_pages(pages)

        if not chunks:
            raise ValueError("No readable text found.")

        for chunk in chunks:
            chunk["filename"] = file.filename

        store = VectorStore()
        store.build(chunks)

        session_id = str(uuid4())

        with sessions_lock:
            sessions[session_id] = store

        return {
            "session_id": session_id,
            "filename": file.filename,
            "chunks": len(chunks),
            "message": "PDF processed successfully."
        }

    except Exception as error:
        logger.exception("PDF processing failed")

        raise HTTPException(
            status_code=400,
            detail="Could not process the PDF."
        ) from error

    finally:
        await file.close()


@app.post("/query", response_model=QueryResponse)
def query_ai(request: QueryRequest):

    vector_store = None

    if request.session_id:
        with sessions_lock:
            vector_store = sessions.get(request.session_id)

        if vector_store is None:
            raise HTTPException(
                status_code=404,
                detail="Session not found. Upload the PDF again."
            )

    try:
        result = agent_graph.invoke({
            "question": request.question,
            "vector_store": vector_store
        })

        return QueryResponse(
            answer=result["answer"],
            route=result["route"],
            sources=result.get("sources", [])
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="AI query processing failed."
        ) from error