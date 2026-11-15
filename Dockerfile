# One image for both services; docker-compose starts it with two different commands.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AUTOML_STORAGE_DIR=/app/storage

WORKDIR /app
COPY backend/requirements.txt backend/requirements.txt
COPY frontend/requirements.txt frontend/requirements.txt
RUN pip install -r backend/requirements.txt -r frontend/requirements.txt

COPY automl ./automl
COPY backend ./backend
COPY frontend ./frontend
COPY scripts ./scripts
COPY examples ./examples
COPY .streamlit ./.streamlit
COPY LICENSE ./LICENSE

RUN useradd --create-home appuser && mkdir -p /app/storage && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
