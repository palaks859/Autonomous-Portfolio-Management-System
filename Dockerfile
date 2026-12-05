FROM python:3.12.16-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY policies ./policies
COPY src ./src
COPY tests ./tests

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[dev]"

CMD ["python", "-m", "src.reporting.run_sim", "--clients", "50", "--days", "500", "--seed", "42"]