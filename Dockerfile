FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -e ".[app]"

COPY artifacts ./artifacts
COPY reports ./reports

EXPOSE 8000 8501
CMD ["uvicorn", "dxai.api:app", "--host", "0.0.0.0", "--port", "8000"]
