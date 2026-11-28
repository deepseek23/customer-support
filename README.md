# Aster & Row Support Agent

A RAG customer-support agent with hybrid policy retrieval, structured order lookup, conversation memory, and measurable evaluation. Built for a fictional ecommerce business, this project demonstrates how to connect an LLM to business data and investigate its behavior with MLflow.

[Watch the demo](https://youtu.be/rnA_0aJmVXE?si=TCdk_hXwRO_j6Zpk) · [Evaluation results](evaluation/results.json) · [MLflow setup](MLFLOW.md)

## Engineering highlights

- **Grounded answers:** BM25 keyword search and Chroma semantic retrieval combine active policy passages before inference.
- **Controlled tools:** `order_lookup` exposes customer-safe fields from mock orders, including cancellation-window and terminal-status logic.
- **Multi-turn conversations:** LangGraph checkpoints preserve context through a stable `thread_id`.
- **Provider choice:** chat runs through OpenRouter or the direct Google Gemini API.
- **Evaluation and tracing:** deterministic behavioral assertions plus MLflow runs and LangChain/LangGraph traces.
- **Independent services:** FastAPI backend in Docker; Streamlit frontend runs separately.

## Architecture

![Architecture diagram](architecture-diagram.png)

Editable source: [Excalidraw](architecture.excalidraw). Static version: [SVG](architecture-diagram.svg).

1. Input security checks validate the message.
2. BM25 and Chroma retrieve active knowledge-base passages with equal ensemble weights.
3. Passages are formatted with source metadata and injected into the user context.
4. The agent uses conversation memory and calls `order_lookup` when needed.
5. Output checks validate the answer before the API returns it with the conversation ID.

Retrieval happens before the agent tool loop. Order lookup reads mock business data; the agent does not perform real refunds, cancellations, or account changes.

## Measured evaluation results

The latest saved report contains **15 visible cases: 13 passed, 2 failed (86.7%)**. Six additional custom cases are available for a full run. These measurements describe this evaluation snapshot, not production accuracy.

| Category | Passed | Total |
| --- | ---: | ---: |
| Retrieval | 2 | 2 |
| Groundedness | 3 | 5 |
| Tool use | 5 | 5 |
| Privacy | 2 | 2 |
| Multi-turn | 1 | 1 |
| **Overall** | **13** | **15** |

The failures are documented in [results.json](evaluation/results.json): `final-sale-damaged-exception` omitted a required citation, and `unsupported-country` produced an unexpected handoff recommendation. Assertions check citations, concepts, tool arguments, privacy, and follow-up behavior without an LLM judge. Phrase matching can penalize otherwise reasonable wording.

### MLflow performance snapshot

Inspected from the local MLflow database and saved report. The database is excluded from Git; rerun the evaluation to generate your own experiment.

| Measurement | Observed value | Scope |
| --- | ---: | --- |
| Run ID | `7393c704c91845df9e95afe12314d885` | Completed evaluation |
| Provider / model | `google_genai` / `gemini-3.5-flash-lite` | Direct Gemini API |
| Pass rate | 86.7% | 13 / 15 visible cases |
| Mean case latency | 2.84 s | Includes multi-turn cases |
| Median case latency | 2.16 s | Per case |
| P95 case latency | 7.93 s | Nearest-rank percentile; 15 cases |
| Minimum / maximum | 1.38 s / 7.93 s | Per case |
| Evaluation run duration | 126.72 s | Includes inter-case delays and tracking overhead |
| Input tokens | 55,891 | Recorded chat usage |
| Output tokens | 994 | Recorded chat usage |
| Total tokens | 56,885 | 16 model traces reporting usage |
| Average input tokens per model request | 3,493.19 | 55,891 input tokens / 16 model traces |
| Average output tokens per model request | 62.13 | 994 output tokens / 16 model traces |
| Average total tokens per model request | 3,555.31 | 56,885 total tokens / 16 model traces |
| Trace count | 32 | All have `OK` status |
| Dashboard-reported model cost | **$0.019252 USD** | `gemini-3.5-flash-lite`; supplied dashboard screenshot, November 21–28 |

A successful trace means an operation completed; an evaluation pass means its answer met the assertions. Token totals cover chat usage reported by the integration, and do not establish embedding usage or total billed usage. Per-request token figures are averages across model calls, not individual customer messages or evaluation cases: a conversation turn can make multiple model calls when tools are used.

The supplied cost dashboard reports **$0.019252 USD** (approximately **1.93 US cents**), attributed entirely to `gemini-3.5-flash-lite`, with the increase shown on November 28. This is the dashboard total for the displayed period; the screenshot does not establish that all usage belongs exclusively to the 15-case evaluation run. Embedding costs are not shown in this model breakdown. The current evaluation CLI does not automatically persist a dollar-cost metric.

## Local setup

Use **Python 3.12**, Git, and optionally Docker Desktop with Linux containers. Run commands from the repository root. Live chat and evaluations require credentials and access to the selected model.

### 1. Install dependencies

```powershell
git clone https://github.com/deepseek23/ai-agent-test.git
cd ai-agent-test
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

For macOS/Linux, activate with `source .venv/bin/activate` and copy with `cp .env.example .env`.

### 2. Choose a chat provider

For OpenRouter, configure `.env`:

```dotenv
CHAT_PROVIDER=openrouter
CHAT_MODEL=google/gemma-4-31b-it:free
OPENROUTER_API_KEY=your_openrouter_key
GOOGLE_API_KEY=your_google_key
```

For direct Gemini, replace the chat settings:

```dotenv
CHAT_PROVIDER=google_genai
CHAT_MODEL=gemini-3.5-flash-lite
GOOGLE_API_KEY=your_google_key
```

Choose a model available to your account. OpenRouter chat uses its own key; direct Gemini chat uses the Google key. The existing Gemini embedding index also requires Google credentials when chat runs through OpenRouter. Keep `.env` private.

### 3. Prepare the index

The persisted vector index belongs at `src/chroma_langchain_db`. If missing, or after knowledge-base changes, build it before starting the API:

```powershell
python -m src.ingest --force
```

Stop processes using Chroma before rebuilding. Changing `EMBEDDING_MODEL` requires rebuilding the index with that same embedding model.

### 4. Start the backend

Python:

```powershell
python -m src.api
```

API: http://localhost:8000 · Interactive docs: http://localhost:8000/docs

Or use Docker:

```powershell
docker compose up -d --build
docker compose logs -f backend
```

Docker API: http://localhost:9000 · Interactive docs: http://localhost:9000/docs

Compose injects `.env` at runtime and maps host port `9000` to container port `8000`, avoiding Windows reservations encountered on port `8000`. After editing `.env`, use `docker compose up -d --force-recreate`. Stop with `docker compose down`.

### 5. Start Streamlit

Set `API_BASE_URL` at the top of `app.py` to your local backend. The current file may point to the hosted demo.

```python
API_BASE_URL = "http://localhost:9000"  # Docker
# API_BASE_URL = "http://localhost:8000"  # Python
```

In a second terminal with the Python environment activated:

```powershell
streamlit run app.py
```

Open http://localhost:8501. The backend Docker image excludes the frontend, tests, notebooks, evaluation datasets, logs, and `.env`.

## API example

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check backend initialization |
| `POST /chat` | Send a message and optional conversation ID |
| `GET /docs` | Explore the OpenAPI interface |

PowerShell request against Docker:

```powershell
Invoke-RestMethod http://localhost:9000/health
$body = @{ message = "What is the return window for TrailPlus members?"; include_trace = $true } | ConvertTo-Json
$reply = Invoke-RestMethod -Method Post -Uri http://localhost:9000/chat -ContentType "application/json" -Body $body
$reply
```

Responses contain `response`, `thread_id`, and optional `trace`. Reuse the returned `thread_id` for follow-ups.

## Testing and MLflow

Use the local Python environment; evaluations are excluded from the lean backend image.

```powershell
# Assertion tests without live model calls
python -m pytest src/tests/test_evaluation_assertions.py -v

# Evaluate 15 visible cases
python -m src.tests.run_evaluation --visible-only

# Evaluate visible and custom cases
python -m src.tests.run_evaluation
```

Live evaluations call the chat and embedding providers. The report is written to `evaluation/results.json`; exit code `1` means at least one case failed. `EVAL_CASE_DELAY` controls the pause between cases (default: six seconds).

Start MLflow from the same directory:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://localhost:5000 and select **aster-row-agent-evals**. Compare `passed`, `failed`, and `pass_rate`, inspect model parameters, and open the `evaluation/results.json` artifact. The Traces view shows retrieval, model execution, tools, and provider usage metadata where available.

MLflow is enabled by the evaluation CLI; normal API requests do not currently enable it. The latency and token totals shown above were calculated from saved report/trace data, rather than logged as additional aggregate run metrics. Set `MLFLOW_TRACKING_URI` or `MLFLOW_EXPERIMENT_NAME` to override the defaults. Local traces can contain messages and retrieved content.

## Code map

| Component | Location |
| --- | --- |
| FastAPI / Uvicorn | `src/api.py` |
| LangChain / LangGraph orchestration | `src/agent.py`, `src/llm.py` |
| Model and environment settings | `src/config.py` |
| BM25 + Chroma retrieval | `src/retriever.py` |
| Markdown ingestion and metadata | `src/ingest.py` |
| Restricted mock order lookup | `src/tools/order_lookup.py` |
| Input/output security checks | `src/security.py` |
| Assertions and evaluation runner | `src/evaluation/`, `src/tests/` |
| MLflow evaluation entry point | `src/tests/run_evaluation.py` |
| Streamlit interface | `app.py` |
| Policy and order datasets | `knowledge-base/`, `data/` |
| Container setup | `Dockerfile`, `.dockerignore`, `compose.yaml` |

## Limitations and next steps

This portfolio prototype uses a static order snapshot. Conversation memory is in process, disappears on restart, and is not shared across replicas. The API lacks production authentication and customer identity verification. Model responses vary, and free endpoints can rate-limit requests.

Deterministic citation and phrase checks provide regression coverage but need complementary human review and semantic evaluation. Next steps include persistent sessions, authenticated order access, automated index builds, and complete usage/cost accounting across chat and embeddings.

AI coding tools assisted with implementation and debugging. The evaluation artifacts document the measured behavior and remaining failures for review.
