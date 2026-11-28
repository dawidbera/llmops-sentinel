FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY benchmarks ./benchmarks
COPY config ./config

RUN pip install --upgrade pip && pip install --no-cache-dir .

EXPOSE 8000

CMD ["uvicorn", "llmops.app:app", "--host", "0.0.0.0", "--port", "8000"]
