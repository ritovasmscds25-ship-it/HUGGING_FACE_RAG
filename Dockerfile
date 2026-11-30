FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding and reranker models at build time so containers start fast.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('BAAI/bge-small-en-v1.5'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY config.py ingest.py retriever.py pipeline.py api.py eval.py verification.py faq.py chat.html ./
COPY data/docs/ ./data/docs/

# The index and logs are mounted as volumes so you can rebuild the index without rebuilding the image.
EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
