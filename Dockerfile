FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-build all artifacts at image build time so first request is instant.
RUN python scripts/bootstrap.py

# Hugging Face Spaces uses 7860; Render injects $PORT. Default 8000.
ENV PORT=8000
EXPOSE 8000 7860

CMD ["sh", "-c", "uvicorn sentinel.api.main:app --host 0.0.0.0 --port ${PORT}"]
