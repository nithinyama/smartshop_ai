# SmartShop AI

SmartShop AI is a FastAPI-based shopping assistant that uses retrieval-augmented generation, PostgreSQL product data, Pinecone vector search, OpenAI embeddings and chat models, and a LangGraph multi-agent workflow. It provides product recommendations, comparisons, review summaries, inventory details, and store-policy guidance through a browser interface and REST API.

## Architecture

```text
Browser (static/index.html)
        |
        v
FastAPI API (app/main.py, app/api.py)
        |
        v
LangGraph workflow (app/agents.py)
        |-- Product recommendation agent
        |-- Review/report agent
        |
        +--> RAG chain (app/rag.py)
        |      +--> Pinecone retrieval (app/retriever.py)
        |
        +--> PostgreSQL tools (app/tools.py, app/db.py)
```

- **FastAPI:** Hosts the REST API and the static browser application.
- **LangGraph:** Coordinates the recommendation and report-writing agents, including bounded retry and conversational context handling.
- **RAG:** Supplies catalog and supporting context to the recommendation workflow.
- **Pinecone:** Stores vector embeddings for semantic product retrieval.
- **PostgreSQL:** Stores products, reviews, and store policies through SQLAlchemy.
- **LangSmith:** Supports dataset creation and evaluation of agent responses.

## Project Structure

| Path | Purpose |
|---|---|
| `app/main.py` | Application setup, middleware, logging, CORS, and static UI mounting |
| `app/api.py` | REST endpoints for chat queries and health information |
| `app/agents.py` | LangGraph workflow, specialist agents, context, and report quality routing |
| `app/rag.py` | Prompt, OpenAI chat model, and RAG chain initialization |
| `app/retriever.py` | Pinecone index setup, embeddings, chunking, and semantic retrieval |
| `app/tools.py` | LangChain tools exposing RAG, database products, reviews, and policies |
| `app/db.py` | Validated PostgreSQL query functions |
| `app/db_session.py` | SQLAlchemy engine and transaction-scoped session management |
| `app/models.py` | Pydantic models for application data validation |
| `static/index.html` | Browser-based chat interface |
| `tests/` | Integration tests for agents, PostgreSQL, and Pinecone retrieval |
| `eval/` | LangSmith dataset creation and agent evaluation |
| `data/` | Product, review, and policy source datasets |

## Prerequisites

- Python 3.11 or later
- PostgreSQL database
- Pinecone account and API key
- OpenAI API key
- Optional: LangSmith API key for evaluation

## Environment Variables

Create a `.env` file in the project root.

```dotenv
OPENAI_API_KEY=your-openai-key
OPENAI_CHAT_MODEL=gpt-4o-mini
PINECONE_API_KEY=your-pinecone-key
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

# Preferred PostgreSQL configuration
DATABASE_URL=postgresql+psycopg2://user:password@host:5432/database

# Or configure the individual database variables
DB_HOST=localhost
DB_PORT=5432
DB_NAME=smartshop
DB_USER=postgres
DB_PWD=your-password
DB_SSLMODE=require
DB_SSLROOTCERT=/absolute/path/to/certificate.pem
DB_CONNECT_TIMEOUT=10
DB_POOL_SIZE=5
DB_MAX_OVERFLOW=10
DB_POOL_RECYCLE=1800

CORS_ORIGINS=http://localhost:7860,http://127.0.0.1:7860
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=your-langsmith-project
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Locally

```bash
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
```

Open `http://127.0.0.1:7860/static/` in a browser.

Interactive API documentation is available at:

- Swagger UI: `http://127.0.0.1:7860/docs`
- OpenAPI JSON: `http://127.0.0.1:7860/openapi.json`

## API

### `POST /query`

Request:

```json
{
  "query": "Recommend a wireless speaker for outdoor use",
  "session_id": "optional-session-id"
}
```

Response:

```json
{
  "response": "Markdown-formatted SmartShop report",
  "session_id": "session-id"
}
```

The `session_id` maintains conversation context. When omitted, the API generates a unique session ID.

### `GET /`

Returns a basic service welcome message.

## Workflow Behavior

1. The API validates and logs the query.
2. Conversation history is retained in memory and summarized after the configured context limit.
3. The recommendation agent uses RAG and database tools to collect relevant product evidence.
4. The review/report agent creates a structured Markdown report.
5. A lightweight quality check validates product data, report sections, and no-match handling.
6. Unsatisfactory reports can be retried up to two times.

## Testing

```bash
pytest tests
```

The tests cover live database access, Pinecone retrieval, and the multi-agent workflow. Valid external service credentials are required for integration tests.

## LangSmith Evaluation

Create the evaluation dataset:

```bash
python eval/create_langsmith_dataset.py
```

Run the evaluation:

```bash
python eval/evaluate_langsmith.py
```

## Docker

Build and run the service:

```bash
docker build -f DockerFile -t smartshop-ai .
docker run --env-file .env -p 7860:7860 smartshop-ai
```

The container starts Uvicorn on port `7860` and serves the API and static application.

## Operational Notes

- Conversation history and workflow memory are in-process and are not persisted across restarts.
- Database and vector-index credentials must be available when the related components are initialized.
- Use production-specific CORS origins for deployed environments.
- Application logs are written to standard output and `smart_shop_ai.log`.
