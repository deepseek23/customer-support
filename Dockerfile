FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    LOG_TO_FILE=false

WORKDIR /app

COPY requirements-backend.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements-backend.txt

# Only runtime code and data are copied. The Streamlit frontend stays outside.
COPY src ./src
COPY data ./data
COPY knowledge-base ./knowledge-base

RUN addgroup --system app && \
    adduser --system --ingroup app app && \
    chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["python", "-m", "src.api"]
