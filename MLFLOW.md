# MLflow evaluation tracking

Install `requirements.txt` in your Python environment and set the Google and OpenRouter API keys in `.env`. Run from the project root:

```powershell
python -m src.tests.run_evaluation --visible-only
```

In a second terminal, using the same environment and directory:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://localhost:5000 and select `aster-row-agent-evals`. Each evaluation run records model settings, aggregate pass/fail metrics, a per-case JSON artifact, and LangChain/LangGraph traces. Traces and artifacts can contain customer messages, tool results, and responses; keep the local database and artifacts private.

Optionally set `MLFLOW_TRACKING_URI` and `MLFLOW_EXPERIMENT_NAME` in the environment. If using a different tracking URI, pass that same URI to `mlflow ui`. Existing `--no-json` and `--json` options still control the separate evaluation report.
