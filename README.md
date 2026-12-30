# EnterpriseMind AI 2.0

**Agentic Enterprise Intelligence Platform | RAG + LangGraph + SQL Analytics + FastAPI + MLOps**

EnterpriseMind AI 2.0 is a portfolio-oriented AI application that answers questions over uploaded PDF documents, runs predefined read-only analytics against a sales database, and combines both sources for grounded business analysis. It includes a Streamlit interface, FastAPI endpoints, LangGraph-based routing, automated tests, Docker packaging, GitHub Actions CI, and MLflow evaluation experiments.

> **Project status:** Functional local prototype, not a production-ready enterprise service. Evaluation data and sales records used in the demonstrations are synthetic.

## Why this project?

Business users often need information scattered across reports and structured databases. Traditional document chatbots cannot directly answer database questions, while standalone SQL dashboards cannot explain figures using narrative report evidence. EnterpriseMind AI explores a combined workflow for these tasks.

### Key capabilities

- **Multi-document RAG in Streamlit:** Upload several text-based PDFs, chunk and embed their content, retrieve relevant passages with FAISS, and ask follow-up questions using session-based conversation history.
- **Agent routing with LangGraph:** Route questions to `document`, `sql`, or `hybrid` branches.
- **Document agent:** Retrieve PDF passages and generate an answer with source references.
- **SQL analytics agent:** Execute supported predefined, read-only queries over a demonstration SQLite sales database (currently total revenue and highest-revenue product). This is **not** unrestricted natural-language-to-SQL.
- **Hybrid analysis agent:** Combine document evidence and SQL results in a single LLM-generated comparison.
- **FastAPI backend:** Health checks, PDF upload, and session-aware queries, with interactive OpenAPI documentation.
- **Retrieval experimentation:** Compare FAISS semantic search against BM25 + reciprocal rank fusion (RRF) in a separate experimental retriever.
- **Evaluation and MLOps:** Log routing, retrieval, keyword coverage, LLM-judged groundedness, and reliability checks to MLflow.
- **Engineering workflow:** Pytest API contract tests, Docker containerization, and GitHub Actions CI validation.

## Architecture

1. A user uploads PDFs through Streamlit or the FastAPI `/upload` endpoint.
2. PyMuPDF extracts text; chunks are embedded with Sentence Transformers and indexed in FAISS.
3. A question enters the LangGraph router, which chooses `document`, `sql`, or `hybrid`.
4. The **document** branch retrieves evidence and calls a Groq-hosted Qwen model.
5. The **sql** branch runs supported read-only SQLite analytics queries.
6. The **hybrid** branch gathers both results and asks the model to synthesize a grounded comparison.
7. The answer and available PDF source passages are returned to the interface or API client.
8. Separate evaluation scripts measure system behavior and log results to MLflow.

**Current implementation note:** The hybrid agent invokes its component agents sequentially. SQL query selection is rule-based. The experimental BM25/RRF retriever is evaluated separately and is not the default production document retriever.

## Technology stack

| Layer | Tools |
|---|---|
| Language | Python 3.11, SQL |
| UI | Streamlit |
| API | FastAPI, Uvicorn, Pydantic |
| LLM | Qwen via Groq API |
| Orchestration | LangGraph |
| Document processing | PyMuPDF |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector search | FAISS |
| Retrieval experiments | `rank-bm25`, reciprocal rank fusion |
| Database | SQLite, SQLAlchemy |
| Evaluation | MLflow, custom Python evaluation scripts |
| Testing | Pytest, HTTPX / FastAPI TestClient |
| Packaging and CI | Docker, GitHub Actions |

## Project layout

```text
EnterpriseMind-AI/
├── agents/
│   ├── router.py
│   ├── document_agent.py
│   ├── sql_agent.py
│   ├── hybrid_agent.py
│   └── analysis_agent.py
├── backend/
│   └── main.py
├── database/
│   ├── setup_db.py
│   └── sales.db                # generated locally; not committed
├── workflows/
│   └── agent_graph.py
├── evaluation/
│   ├── create_dataset.py
│   ├── evaluate.py
│   ├── evaluate_rag_advanced.py
│   ├── compare_retrievers.py
│   ├── evaluate_answers.py
│   ├── evaluate_groundedness.py
│   ├── evaluate_reliability.py
│   └── *.json
├── evaluation_pdfs/          # local synthetic test PDFs (optional)
├── tests/
│   └── test_api.py
├── app.py
├── document_loader.py
├── vector_store.py
├── hybrid_retriever.py
├── rag_pipeline.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .github/workflows/ci.yml
└── README.md
```

Some scripts or data files may be excluded from Git depending on local `.gitignore` settings. Check the repository tree if a command refers to a file that is not checked in.

## Getting started (Windows + Miniconda + VS Code)

### Prerequisites

- Python 3.11 through Miniconda
- Git and VS Code
- A Groq API key and internet access for hosted inference
- Docker Desktop (optional, for container deployment)

### 1. Clone and enter the repository

```powershell
git clone https://github.com/puvirajan1513/EnterpriseMind-AI.git
cd EnterpriseMind-AI
```

If your repository is under a different GitHub account, replace the clone URL.

### 2. Create or activate the Conda environment

```powershell
conda create -n enterprisemind python=3.11 -y
conda activate enterprisemind
python -m pip install -r requirements.txt
```

If `enterprisemind` already exists, only activate it. Select that interpreter in VS Code using **Python: Select Interpreter**.

### 3. Configure environment variables

Create `.env` in the repository root:

```dotenv
GROQ_API_KEY=replace_with_your_own_key
GROQ_MODEL=qwen/qwen3.8-27b
```

Use a chat-capable model ID actually available to your Groq account. Do not commit `.env` or paste API keys into issues or screenshots.

### 4. Initialize the synthetic demonstration database

```powershell
python database/setup_db.py
```

The sample database contains fictional sales records. In the original demo dataset, total sales revenue is **INR 148,500**; your result may differ if the database has been modified.

### 5. Start the Streamlit UI

```powershell
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (often `http://localhost:8501` or `http://localhost:8502`). Upload text-based PDFs and ask questions. Scanned PDFs require OCR, which is not part of this version.

### 6. Start FastAPI

In a separate terminal:

```powershell
conda activate enterprisemind
python -m uvicorn backend.main:app --reload --port 8000
```

Open [FastAPI Swagger documentation](http://127.0.0.1:8000/docs).

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check service availability |
| `POST` | `/upload` | Upload and index a text-based PDF; return a session ID |
| `POST` | `/query` | Route a question, optionally using an uploaded-document session |

### Upload a PDF

In Swagger UI, select **POST /upload**, choose a PDF, and execute. A successful response includes a `session_id`, filename, and chunk count.

### Ask a document question

Send a JSON body to **POST /query**:

```json
{
  "question": "Summarize the uploaded document.",
  "session_id": "use-the-session-id-returned-by-upload"
}
```

### Ask a SQL question

```json
{
  "question": "What is the total sales revenue in the database?"
}
```

### Ask a hybrid question

```json
{
  "question": "Compare the sales database revenue with the uploaded financial report.",
  "session_id": "use-the-session-id-returned-by-upload"
}
```

Responses include `answer`, `route`, and `sources`. Document and hybrid requests require a valid upload session. Sessions are held **in process memory** and are lost when the API restarts; the API currently handles one PDF per upload session.

## Docker deployment (local)

Start Docker Desktop. From the project root:

```powershell
docker build -t enterprisemind-ai .
docker run --rm -p 8000:8000 --env-file .env enterprisemind-ai
```

Open [Swagger UI](http://127.0.0.1:8000/docs) and test `/health`, `/upload`, and `/query`. Stop any locally running FastAPI process on port 8000 first.

**Database note:** If `sales.db` is excluded from Git or the Docker build context, initialize the demonstration database inside the container or mount a persistent database before testing SQL queries. The current Dockerfile does not automatically initialize it.

**Model note:** The embedding model may download on first use. Docker requires internet access for that initial download and for Groq inference.

## Automated testing and CI

Run the API tests locally:

```powershell
python -m pytest tests/ -v
```

**Observed local result:** 6 tests passed. Most API workflow tests use mocks, so this validates endpoint behavior rather than RAG factual accuracy.

GitHub Actions runs a Python test job and a Docker image build job on pushes and pull requests. Both jobs were reported passing during project development. This pipeline **validates** the build; it does not publish or deploy a production image.

## Evaluation and MLflow

The project uses a **synthetic corpus of 168 chunks** generated from three educational PDFs. Evaluation results are preliminary, and question sets are small. Automatically generated keyword-based relevance labels can bias retrieval scores.

### Observed development results

| Experiment | Metric | Observed result | Scope / limitation |
|---|---|---:|---|
| Router baseline | Routing accuracy | 100% | 3 questions only |
| Router baseline | Average router latency | 530.5 ms | Small local test |
| FAISS retrieval | Precision@3 | 100% | 8 keyword-labeled questions |
| FAISS retrieval | Recall@3 | 46.25% | 8 keyword-labeled questions |
| FAISS retrieval | Recall@5 | 77.08% | 8 keyword-labeled questions |
| Retriever comparison | FAISS vs hybrid quality | Same measured precision/recall | 8 questions; no demonstrated hybrid advantage |
| Retriever comparison | Average retrieval latency | FAISS 8.1 ms; hybrid 8.5 ms | Single experimental comparison |
| Answer keyword evaluation | Average keyword coverage | 53.33% | 5 questions; **not** factual accuracy |
| Answer keyword evaluation | Average answer latency | 815.6 ms | 5 questions |
| LLM-judged groundedness | Average judge score | 95% | 5 questions; not independently verified accuracy |
| Reliability baseline | Abstention detection | 100% | 3 unanswerable questions |
| Reliability baseline | Answerable response rate | 100% | 2 answerable questions |
| Reliability baseline | Citation-number validity | 100% | Checks existence of references, not factual support |
| Reliability baseline | Numerical heuristic pass rate | 100% | 2 non-abstaining answers; does not verify calculations |
| Reliability baseline | Average latency | 624 ms | 5 questions |

**Interpretation:** These are development checks on synthetic material, not production accuracy claims. In particular, a 100% citation-validity score means citation numbers pointed to retrieved sources, **not** that every claim was correctly supported. The numerical heuristic can pass answers that make no substantive numeric claims.

### Run evaluations

```powershell
python -m evaluation.evaluate
python -m evaluation.evaluate_rag_advanced
python -m evaluation.compare_retrievers
python -m evaluation.evaluate_answers
python -m evaluation.evaluate_groundedness
python -m evaluation.evaluate_reliability
```

Some evaluation commands require `evaluation/rag_corpus.json`, `evaluation/rag_questions.json`, `evaluation/answer_test_cases.json`, or `evaluation/reliability_test_cases.json`. Generate or supply those files before running the corresponding experiment.

Start the MLflow UI:

```powershell
mlflow ui --port 5000
```

Open [MLflow locally](http://127.0.0.1:5000) to inspect experiments, metrics, and logged JSON results. MLflow tracking is local by default.

## Demonstration checklist

For a short project walkthrough, show:

1. Uploading a PDF and asking a source-grounded question in Streamlit.
2. A follow-up question using conversation history.
3. A sales revenue question routed to the SQL agent.
4. A hybrid comparison combining report evidence and database analytics.
5. The FastAPI `/docs` page and a successful `/upload` → `/query` request.
6. A passing GitHub Actions workflow and MLflow evaluation metrics.

Add screenshots or a demo recording only after capturing them from the actual running application. Avoid including secrets or private customer information.

## Security and known limitations

- **Prototype only:** No production-grade authentication, authorization, or per-user document access control.
- **Session isolation:** API sessions are in memory, have no expiration policy, and should not be treated as secure multi-tenant storage.
- **SQL scope:** Only predefined read-only sales queries are supported. No unrestricted SQL generation or general database exploration.
- **Input processing:** Text-based PDFs only; no OCR for scanned documents.
- **Data handling:** Uploaded documents may contain sensitive information. Use non-confidential demonstration data; do not expose this service publicly without security controls.
- **Prompt injection:** Retrieved document text is untrusted. Prompt instructions alone are not a complete defense.
- **Evaluation:** Small synthetic question sets, keyword-derived labels, and LLM-judge bias limit generalizability.
- **Deployment:** Docker is validated locally; no managed cloud deployment is claimed.
- **Hybrid search:** BM25/RRF exists as an experiment; FAISS remains the default document retriever.

## Future improvements

- Larger, manually labeled evaluation datasets with unanswerable and adversarial cases.
- Claim-level evidence verification, human-reviewed answer correctness, and citation support scoring.
- Authentication, document-level authorization, rate limiting, upload quotas, and session expiration.
- Shared persistent vector/database storage and PostgreSQL integration.
- More robust SQL tooling with schema allowlists, read-only roles, validation, and query limits.
- Retrieval reranking and a controlled hybrid-retrieval comparison on harder questions.
- Structured logging, monitoring, secrets management, and cloud deployment.

## Author

**Puvirajan**  
AI/ML Engineer aspirant | Python, RAG, Agentic AI, FastAPI, MLOps

---

*EnterpriseMind AI 2.0 is a learning and portfolio project. All example financial records and evaluation documents described here are synthetic.*
