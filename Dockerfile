FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

WORKDIR /app

# Install runtime dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, compact model artifacts (~19 MB), reports, and minimal processed metadata
COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY models/ ./models/
COPY reports/final_evaluation.json ./reports/final_evaluation.json
COPY data/processed/movies.parquet ./data/processed/movies.parquet
COPY data/processed/content/ ./data/processed/content/
COPY .streamlit/ ./.streamlit/

EXPOSE 8000 8501

# Default command runs FastAPI backend; docker-compose overrides command for frontend
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
