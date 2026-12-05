FROM python:3.12.16-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements.txt

COPY pyproject.toml README.md ./
COPY policies ./policies
COPY src ./src

ENV PYTHONPATH=/app

CMD ["python", "-m", "src.reporting.run_sim", "--clients", "50", "--days", "500", "--seed", "42"]