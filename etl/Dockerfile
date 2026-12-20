FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY etl_pipeline.py .
COPY sql/ ./sql/
COPY data/ ./data/

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

CMD ["python", "etl_pipeline.py"]
