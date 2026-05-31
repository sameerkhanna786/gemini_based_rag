FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-web.txt

COPY . .

ENV RAG_INDEX_DIR=/app/vector_db/fetal_mri
ENV RAG_UPLOAD_DIR=/data/papers
ENV RAG_MANIFEST_PATH=/app/data/numbered_reference_manifest.json
ENV RAG_RETRIEVAL_BACKEND=tfidf

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
