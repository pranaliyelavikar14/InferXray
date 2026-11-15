# Server image (CPU build). NOT tested in the author's sandbox: build and try it before relying on it.
#   docker build -f docker/Dockerfile -t inferxray .
#   docker run -p 8000:8000 inferxray
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY . .
ENV MAX_CONCURRENCY=2
CMD ["python", "-m", "uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
