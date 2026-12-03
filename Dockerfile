FROM python:3.11-slim AS model-fetcher

ARG MODEL_REPO="onnx-community/bge-reranker-v2-m3-ONNX"
ARG MODEL_FILE="onnx/model_int8.onnx"

RUN pip install --no-cache-dir huggingface_hub==0.27.1 && \
    python -c "import os, shutil; from huggingface_hub import hf_hub_download; os.makedirs('/model', exist_ok=True); model_path = hf_hub_download(repo_id='${MODEL_REPO}', filename='${MODEL_FILE}'); tok_path = hf_hub_download(repo_id='${MODEL_REPO}', filename='tokenizer.json'); shutil.copy(model_path, '/model/model_int8.onnx'); shutil.copy(tok_path, '/model/tokenizer.json')"

FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    MALLOC_ARENA_MAX=2 \
    UVICORN_WORKERS=1 \
    MODEL_DIR=/app/model \
    PORT=8080

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --from=model-fetcher /model /app/model
COPY app.py .

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn app:app --host :: --port ${PORT:-8080} --workers ${UVICORN_WORKERS:-1} --no-access-log"]
