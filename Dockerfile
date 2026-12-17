FROM python:3.12-slim-bookworm
# tesseract enables OCR for scanned/image-only PDF pages (backend/ingestion + upload.py)
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
WORKDIR /app

# bump timeout first
ENV UV_HTTP_TIMEOUT=300

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --python python3.12 --extra cpu

# FIX: Copy the directories into named subdirectories
COPY backend ./backend
COPY web ./web
COPY mcp_server.py agents.json ./

# Now "backend.app:app" will work because the "backend" folder exists
CMD ["uv", "run", "--python", "python3.12", "uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8000"]