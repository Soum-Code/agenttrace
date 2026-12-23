# Stage 1: build the frontend (frontend/dist is gitignored, so CI and Spaces must build it).
FROM node:22-slim AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: API + the built frontend, served together on the Space's port.
FROM python:3.11-slim
# Hugging Face runs Space containers as uid 1000. A root-owned /app is read-only to it (SQLite
# writes fail) and a model cache under /root is unreadable, so own both as that user.
RUN useradd -m -u 1000 user && mkdir /app && chown user /app
WORKDIR /app
# CPU-only torch: the Space has no GPU, and the default CUDA wheels add several GB.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
USER user
# config.py forces HF offline mode at runtime, so the detector models must already be in the
# image cache. Names mirror SEMANTIC_MODEL_NAME and NLI_MODEL_NAME in config.py; a failure here
# fails the build instead of silently shipping a demo that flags nothing.
RUN python -c "\
from sentence_transformers import SentenceTransformer; \
from transformers import AutoModelForSequenceClassification, AutoTokenizer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
AutoTokenizer.from_pretrained('cross-encoder/nli-deberta-v3-small'); \
AutoModelForSequenceClassification.from_pretrained('cross-encoder/nli-deberta-v3-small')"
COPY --chown=user . .
COPY --chown=user --from=frontend /frontend/dist ./frontend/dist
EXPOSE 7860
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
