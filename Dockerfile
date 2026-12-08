FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/app/data/luat_dat_dai \
    STORAGE_DIR=/app/storage \
    NLTK_DATA=/app/nltk_data

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt
# Sentence-tokenizer data for the splitters, in a directory only its owner can write: NLTK
# refuses data from shared writable locations, and the container must not download at runtime.
RUN python -m nltk.downloader -q -d /app/nltk_data stopwords punkt_tab

COPY pyproject.toml README.md ./
COPY src ./src
COPY ui ./ui
RUN pip install --no-deps .

RUN useradd --create-home appuser && mkdir -p /app/storage && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
CMD ["uvicorn", "docqa.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
