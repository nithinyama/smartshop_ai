# SmartShop AI

> **An AI-powered conversational shopping assistant for product discovery, comparisons, customer-review insights, and store-policy guidance.**

SmartShop AI combines a browser-based chat interface, a FastAPI service, a LangGraph multi-agent workflow, OpenAI language models, retrieval-augmented generation (RAG), Pinecone vector search, and PostgreSQL product data.

This README documents the implementation in this repository. Where the original problem statement describes a capability more broadly than the current code implements it, the distinction is called out in **Current implementation and scope**.

## Contents

- [Project goal](#project-goal)
- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Request lifecycle](#request-lifecycle)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Data model](#data-model)
- [Configuration](#configuration)
- [Run locally](#run-locally)
- [REST API](#rest-api)
- [Testing](#testing)
- [LangSmith evaluation](#langsmith-evaluation)
- [Docker](#docker)
- [Deployment notes](#deployment-notes)
- [Current implementation and scope](#current-implementation-and-scope)
- [Security and operational considerations](#security-and-operational-considerations)
- [Possible next steps](#possible-next-steps)

## Project goal

The project addresses this problem:

> Develop an AI-powered e-commerce assistant that enhances shopping experiences through product recommendations, price comparisons, and customer review summarization. The system should feature an AI-driven recommendation engine, sentiment-based review summarization, real-time price comparison, and store policy automation, all accessible via a conversational AI interface.

SmartShop AI provides a conversational entry point for shopping questions. It gathers evidence from product, review, and policy data sources, then uses specialist AI components to produce a concise Markdown response.

## Capabilities

| Capability | How it is implemented |
|---|---|
| Conversational shopping interface | `static/index.html` sends a question and session ID to the FastAPI `/query` endpoint. |
| Product discovery and recommendations | A LangGraph recommendation specialist uses the `process_user_query` RAG tool and product lookup tools. |
| Product detail and availability lookup | `get_product_details` reads price, stock, rating, category, brand, and description from PostgreSQL. |
| Product comparisons | The recommendation agent can retrieve multiple products; the report agent formats comparisons in a Markdown table. |
| Customer review insights | `get_reviews` retrieves review text and ratings; the report-writing LLM synthesizes review sentiment, pros, and cons when supported by the returned reviews. |
| Store policy assistance | `get_store_policies` retrieves returns, warranty, shipping, price-match, exchange, and repair policy records from PostgreSQL. |
| Context-aware follow-up questions | Conversation history and LangGraph checkpoint memory are associated with a session/thread ID. Older turns are summarized when the history threshold is exceeded. |
| Response quality check | A lightweight report assessor checks for key sections and no-match handling, and can route the workflow back for another attempt. |
| Tracing and evaluation | LangSmith tracing is applied to `run_query`; separate scripts create and run a small evaluation dataset. |

## Architecture

### High-level system architecture

```mermaid
flowchart TB
    U[Shopper] --> UI[Browser chat UI<br/>static/index.html]
    UI -->|POST /query<br/>query + session_id| API[FastAPI<br/>app/main.py + app/api.py]

    API -->|run_query| LG[LangGraph workflow<br/>app/agents.py]

    subgraph WF[Multi-agent workflow]
      direction TB
      REC[Product recommendation agent<br/>LangChain ReAct agent]
      REP[Review summarization<br/>and report-writing chain]
      QA[Report quality assessment<br/>and retry routing]
      REC -->|recommendation evidence| REP
      REP --> QA
      QA -->|retry if needed<br/>bounded retries| REC
      QA -->|accepted report| OUT[Final Markdown response]
    end

    LG --> REC
    REC --> T[LangChain tools<br/>app/tools.py]
    T --> RAG[RAG chain<br/>app/rag.py]
    RAG --> EMB[OpenAI embeddings<br/>text-embedding-3-small]
    EMB --> VDB[(Pinecone vector index)]
    T --> DBL[Database access layer<br/>app/db.py + db_session.py]
    DBL --> PG[(PostgreSQL<br/>products / reviews / store_policies)]
    REP --> LLM[OpenAI chat model<br/>default: gpt-4o-mini]
    RAG --> LLM
    OUT --> API
    API -->|response + session_id| UI

    LG -. tracing .-> LS[LangSmith]
    EVAL[Evaluation scripts] -. evaluate runs .-> LS
```

### Component responsibilities

| Component | Responsibility |
|---|---|
| Browser UI | Collects shopper questions, creates/reuses a browser session ID, displays the assistant response, and renders supported Markdown. |
| FastAPI application | Configures CORS and logging, mounts the static UI, and exposes the REST endpoints. |
| API router | Validates request payloads, creates a session ID when one is not supplied, invokes the workflow, and returns the response. |
| LangGraph workflow | Orchestrates recommendation and report-writing nodes, tracks workflow state, assesses the report, and performs bounded retries. |
| Recommendation agent | Uses tools to retrieve product evidence, reviews, and store policies relevant to the question. |
| Report-writing chain | Converts recommendation-agent evidence into a structured Markdown response. |
| RAG chain | Combines retrieved vector context, a grounded prompt, and the configured OpenAI chat model. |
| Pinecone retriever | Embeds the query and retrieves the nearest matching text chunks from the configured vector index. |
| PostgreSQL access layer | Loads and validates product, review, and policy records using SQLAlchemy sessions. |
| LangSmith | Captures traces and supports repeatable dataset-based evaluation. |

### Agent workflow

```mermaid
flowchart TD
    S([Start: user query]) --> C[Prepare session context]
    C --> R[Recommendation agent]
    R --> TOOLS[Use tools as required:<br/>RAG search / product details / reviews / policies]
    TOOLS --> E[Collect recommendation evidence]
    E --> W[Review summarization and report writer]
    W --> A[Assess generated report]
    A -->|Satisfied| F([Return final report])
    A -->|Needs improvement and retry count within limit| R
    A -->|Retry limit reached| F
```

The workflow state includes the user query, thread ID, recommendation text, final report, current agent, retry count, review status, review feedback, and conversation summary.

## Request lifecycle

1. The shopper enters a question in the browser UI.
2. The UI sends `POST /query` with the question and its session ID.
3. FastAPI validates the query (1–500 characters after trimming) and creates a session ID if needed.
4. `run_query()` prepares conversation context and invokes the compiled LangGraph workflow.
5. The recommendation agent selects the relevant tools:
   - `process_user_query` invokes the RAG chain.
   - `get_product_details` retrieves structured product and stock information.
   - `get_reviews` retrieves reviews for selected product IDs.
   - `get_store_policies` retrieves store policy records.
6. The report-writing chain produces a structured Markdown response using the recommendation evidence.
7. `assess_report()` checks the report. If it needs improvement, the graph can route back to the recommendation node, up to the configured retry limit.
8. FastAPI returns the report and session ID to the browser.

## Technology stack

| Area | Technology |
|---|---|
| Frontend | HTML, CSS, vanilla JavaScript |
| Backend API | Python, FastAPI, Uvicorn, Pydantic |
| Agent orchestration | LangGraph |
| Agent tools and chains | LangChain |
| Language model | OpenAI Chat Completions via `langchain-openai` (default model: `gpt-4o-mini`) |
| Embeddings | OpenAI `text-embedding-3-small` (1536 dimensions) |
| Vector retrieval | Pinecone |
| Structured data | PostgreSQL |
| Database access | SQLAlchemy, psycopg2 |
| Tracing and evaluation | LangSmith |
| Containerization | Docker |

## Repository structure

```text
snartshop_ai/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app, CORS, logging, static UI
│   ├── api.py                  # /query and / endpoints
│   ├── agents.py               # LangGraph workflow and specialist agents
│   ├── tools.py                # LangChain tools exposed to the agent
│   ├── rag.py                  # RAG prompt, LLM, and chain
│   ├── retriever.py            # OpenAI embeddings and Pinecone retrieval
│   ├── db.py                   # PostgreSQL data access and validation
│   ├── db_session.py           # SQLAlchemy engine and session lifecycle
│   └── models.py               # Pydantic data models
├── data/
│   ├── products.csv            # Product sample/source data
│   ├── reviews.csv             # Customer review sample/source data
│   └── store_policies.csv      # Store policy sample/source data
├── static/
│   └── index.html              # Browser chat interface
├── tests/
│   ├── test_agents.py          # Multi-agent workflow integration test
│   ├── test_db.py              # PostgreSQL integration test
│   └── test_retriever.py       # Pinecone retrieval integration test
├── eval/
│   ├── create_langsmith_dataset.py
│   └── evaluate_langsmith.py
├── requirements.txt
├── DockerFile
└── README.md
```

## Data model

The application uses three PostgreSQL data areas.

### Products

The application reads these product fields:

| Field | Description |
|---|---|
| `id` | Product identifier |
| `name` | Product name |
| `brand` | Brand |
| `category` | Product category |
| `price` | Listed catalog price |
| `description` | Product description/features |
| `stock` | Inventory quantity |
| `rating` | Product rating |

### Reviews

| Field | Description |
|---|---|
| `product_id` | Related product identifier |
| `rating` | Review rating |
| `text` | Written customer feedback |
| `date` | Review date |

### Store policies

| Field | Description |
|---|---|
| `policy_type` | Policy category, such as returns, warranty, shipping, or price matching |
| `description` | Policy description |
| `conditions` | Conditions and eligibility details |
| `timeframe` | Policy timeframe in days, where applicable |

The CSV files in `data/` provide sample/source records. The runtime database functions query PostgreSQL; the repository does not include an automatic CSV-to-PostgreSQL import or schema-migration command. Ensure the database tables and data are provisioned before running database-backed features.

## Configuration

### Prerequisites

- Python 3.11+
- PostgreSQL database with the expected tables and columns
- OpenAI API key
- Pinecone API key and a configured index
- Optional LangSmith API key for tracing/evaluation

### Environment variables

Create a `.env` file in the repository root. Do not commit this file.

```dotenv
# OpenAI
OPENAI_API_KEY=replace-with-your-key
OPENAI_CHAT_MODEL=gpt-4o-mini

# Pinecone
PINECONE_API_KEY=replace-with-your-key
PINECONE_CLOUD=aws
PINECONE_REGION=us-east-1

# PostgreSQL: preferred connection form
DATABASE_URL=postgresql+psycopg2://USER:PASSWORD@HOST:5432/DATABASE

# Optional LangSmith tracing/evaluation
LANGSMITH_API_KEY=replace-with-your-key
LANGSMITH_PROJECT=smartshop-ai

# Comma-separated browser origins allowed by FastAPI
CORS_ORIGINS=http://localhost:7860,http://127.0.0.1:7860
```

The code also supports individual database settings (`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PWD`, `DB_SSLMODE`, `DB_SSLROOTCERT`, `DB_CONNECT_TIMEOUT`, `DB_POOL_SIZE`, `DB_MAX_OVERFLOW`, and `DB_POOL_RECYCLE`). The `DATABASE_URL` path is the simplest configuration for local development. If using the individual settings, configure the SSL certificate URL/path and connection-pool values required by `app/db_session.py`.

**Pinecone index note:** `app/retriever.py` currently uses the index name `text-embedding-3-small` and expects 1536-dimensional vectors. The index must exist or be creatable with the configured Pinecone account. The repository contains retrieval logic but no dedicated vector-ingestion/upsert script; populate the index with product/context chunks and `chunk_text` metadata before expecting useful semantic retrieval results.

## Run locally

From the repository root:

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment

Create `.env` using the template above and provide valid service credentials and database connection settings.

### 4. Start the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
```

Open the browser UI at:

- `http://127.0.0.1:7860/static/`

API documentation:

- Swagger UI: `http://127.0.0.1:7860/docs`
- OpenAPI schema: `http://127.0.0.1:7860/openapi.json`

The application initializes its OpenAI chat model during module import, so a valid `OPENAI_API_KEY` is needed when the service starts. PostgreSQL and Pinecone are accessed when their corresponding tools/retrieval paths are invoked.

## REST API

### `POST /query`

Runs the conversational shopping workflow.

**Request body**

```json
{
  "query": "Recommend a wireless speaker with strong customer reviews under $200",
  "session_id": "optional-client-session-id"
}
```

- `query`: required string, 1–500 characters.
- `session_id`: optional string. If omitted or blank, the API generates an `api-session-...` identifier.

**Successful response**

```json
{
  "response": "## Recommended Product: ...",
  "session_id": "api-session-generated-or-client-provided"
}
```

The `response` value contains Markdown text. Reuse the returned `session_id` for follow-up questions to preserve the conversation thread.

**Validation and errors**

- Invalid or blank query: FastAPI returns a validation/client error.
- Workflow exception: the endpoint returns HTTP 500 with an error detail.

### `GET /`

Returns a basic welcome message:

```json
{
  "message": "Welcome to SmartShop AI!"
}
```

## Testing

Run the tests from the repository root:

```bash
pytest tests
```

The tests currently exercise live integrations rather than isolated mocks:

| Test | What it checks | External dependency |
|---|---|---|
| `test_agents.py` | Runs a recommendation query through the multi-agent workflow and checks for a non-empty report. | OpenAI, PostgreSQL, Pinecone as required by the agent path |
| `test_db.py` | Connects to PostgreSQL and loads product records. | PostgreSQL |
| `test_retriever.py` | Runs a semantic query and checks for non-empty Pinecone context. | OpenAI embeddings, Pinecone |

Provide the required credentials, database tables, and vector index before running these integration tests.

## LangSmith evaluation

The repository includes a small evaluation workflow.

### Create the dataset

```bash
python eval/create_langsmith_dataset.py
```

The dataset is named `smartshop-agent-evaluation_v2` and contains scenarios for:
- Looking up a known product fact.
- Handling an unknown product ID.
- Retaining context across follow-up questions.

### Run the evaluation

```bash
python eval/evaluate_langsmith.py
```

The evaluation runs the SmartShop workflow against the dataset and applies:
- A scenario-specific evaluator for expected facts and context retention.
- A GPT-4o-mini evaluator for relevance and factual grounding.

The scripts require the relevant OpenAI and LangSmith credentials. Results are recorded in LangSmith.

## Docker

Build the image from the repository root:

```bash
docker build -f DockerFile -t smartshop-ai .
```

Run it with an environment file:

```bash
docker run --rm --env-file .env -p 7860:7860 smartshop-ai
```

The supplied `DockerFile` uses Python 3.11 slim, installs `requirements.txt`, copies `app/`, `data/`, and `static/`, and starts Uvicorn on port `7860`.

## Deployment notes

The frontend is a static HTML/JavaScript page and can be hosted separately from the FastAPI service. The browser code selects a local API URL for `localhost` and otherwise uses the Render API URL currently configured in `static/index.html`. Update that URL when deploying to a different backend.

For a separate frontend host:

1. Deploy `static/index.html` (or the static site directory) to the chosen static hosting provider.
2. Deploy the FastAPI service using the supplied Dockerfile or a Python/Uvicorn start command.
3. Set backend environment variables in the hosting provider's secret/environment configuration.
4. Set `CORS_ORIGINS` to the exact frontend origin(s), including scheme.
5. Confirm the backend can reach PostgreSQL and Pinecone.
6. Verify `GET /`, `POST /query`, and the browser UI end to end.

The checked-in frontend currently contains a specific hosted API URL. Treat it as a deployment setting, not a universal default.

## Current implementation and scope

The project statement includes real-time price comparison and sentiment-based review summarization. The delivered source implements a useful foundation for these experiences, with the following boundaries:

- **Price comparison:** The agent can compare prices returned by the PostgreSQL product catalog. The code shown does not integrate with external retailer websites, retailer APIs, or live price feeds. Therefore, the current implementation should be described as catalog-based price comparison, not verified real-time market-wide price comparison.
- **Review sentiment:** The review tool fetches stored review ratings and text, and the report-writing LLM summarizes the available feedback. There is no separate trained sentiment-classification model or explicit sentiment-scoring pipeline in the delivered code.
- **Policy automation:** The assistant retrieves and explains policy records. It does not execute returns, refunds, exchanges, claims, or other transactional actions.
- **RAG indexing:** Query embedding and Pinecone retrieval are implemented. A repeatable data-ingestion/upsert pipeline is not present in the repository.
- **Conversation memory:** Conversation history and LangGraph checkpoint memory are in process. They are not durable across application restarts and are not shared automatically across multiple backend instances.
- **Data loading:** CSV examples are included, but runtime data access is through PostgreSQL. Database creation, migrations, and CSV import are not automated by the supplied code.

These distinctions help keep project documentation and demonstrations aligned with what the current code actually does.

## Security and operational considerations

- Keep `.env`, API keys, database credentials, and certificates out of source control and distribution archives.
- Rotate any credential that may have been included in a shared ZIP or committed to Git history.
- Do not expose raw internal exception details to public API clients in production; return a generic error and log diagnostic details server-side.
- Restrict CORS to known frontend origins.
- Use managed secret storage in deployed environments.
- Add database schema migrations, health/readiness checks, request rate limits, and durable session storage before production use.
- Review SQL query behavior and add automated tests with isolated test data before production rollout.
- Configure log retention and avoid logging sensitive user content or credentials.

## Possible next steps

1. Add a database schema/migration and CSV import utility.
2. Add a Pinecone ingestion command that chunks product descriptions/reviews/policies, creates embeddings, and upserts metadata.
3. Integrate authorized retailer APIs or price feeds for genuinely current external price comparisons.
4. Add explicit review sentiment labels/scores and tests for positive, neutral, and negative review cases.
5. Persist conversation/session state in a shared durable store for multi-instance deployments.
6. Add unit tests with mocked OpenAI, Pinecone, and PostgreSQL dependencies, alongside the current integration tests.
7. Add structured API error responses, readiness checks, and deployment-specific configuration.

---

*Documentation generated from the repository source files and existing project README. Update this document whenever implementation details or deployment endpoints change.*