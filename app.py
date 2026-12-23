"""Reranking HTTP service: scores query/document pairs with INT8 BGE reranker on ONNX Runtime."""
import os
import threading
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

MODEL_DIR = os.getenv("MODEL_DIR", "/app/model")
# Graph pre-optimized at build time (see optimize_model.py); falls back to the raw model.
OPTIMIZED_MODEL_PATH = os.path.join(MODEL_DIR, "model_int8_opt.onnx")
RAW_MODEL_PATH = os.path.join(MODEL_DIR, "model_int8.onnx")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.json")

MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
INTRA_THREADS = int(os.getenv("OMP_NUM_THREADS", "2"))
PAD_ID = 1  # XLM-RoBERTa <pad>

session: Optional[ort.InferenceSession] = None
tokenizer: Optional[Tokenizer] = None
input_names: set[str] = set()

# One inference at a time: concurrent session.run calls on 2 vCPUs oversubscribe
# the cores (each run uses INTRA_THREADS) and multiply peak memory.
_inference_lock = threading.Lock()


def _load_model() -> None:
    """Load the ONNX session and tokenizer into module globals."""
    global session, tokenizer, input_names

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = INTRA_THREADS
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True

    if os.path.exists(OPTIMIZED_MODEL_PATH):
        model_path = OPTIMIZED_MODEL_PATH
        # Extended fusions are already baked in; only cheap passes remain at load.
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    else:
        model_path = RAW_MODEL_PATH
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        model_path,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    input_names = {inp.name for inp in session.get_inputs()}

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    tok.enable_truncation(max_length=MAX_LENGTH)
    # Padding is done per length-sorted batch in _score_pairs.
    tok.no_padding()
    tokenizer = tok


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the model once before the app serves requests."""
    _load_model()
    yield


app = FastAPI(title="bge-reranker-v2-m3-int8", lifespan=lifespan)


class RerankRequest(BaseModel):
    """Query, 1-256 documents and an optional result limit."""

    query: str = Field(..., min_length=1)
    documents: List[str] = Field(..., min_length=1, max_length=256)
    top_n: Optional[int] = Field(default=None, ge=1)


class RerankItem(BaseModel):
    """Score of one document, identified by its input index."""

    index: int
    relevance_score: float


class RerankResponse(BaseModel):
    """Results sorted by descending relevance."""

    results: List[RerankItem]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _score_pairs(query: str, documents: List[str]) -> np.ndarray:
    assert session is not None and tokenizer is not None

    encodings = tokenizer.encode_batch([(query, doc) for doc in documents])
    lengths = np.fromiter((len(e.ids) for e in encodings), dtype=np.int64, count=len(encodings))
    # Group similar lengths so each batch pads only to its own max.
    order = np.argsort(lengths, kind="stable")
    logits_out = np.empty(len(documents), dtype=np.float32)

    for start in range(0, len(order), BATCH_SIZE):
        idx = order[start : start + BATCH_SIZE]
        width = int(lengths[idx].max())

        input_ids = np.full((len(idx), width), PAD_ID, dtype=np.int64)
        attention_mask = np.zeros((len(idx), width), dtype=np.int64)
        for row, i in enumerate(idx):
            ids = encodings[i].ids
            input_ids[row, : len(ids)] = ids
            attention_mask[row, : len(ids)] = 1

        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)

        logits = session.run(None, feed)[0]
        logits = logits.reshape(len(idx), -1)[:, 0]
        logits_out[idx] = logits.astype(np.float32)

    return _sigmoid(logits_out)


@app.get("/health")
def health():
    """Return ok once the model is loaded; 503 otherwise."""
    if session is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok"}


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest):
    """Score documents against the query and return the top_n, best first.

    Raises HTTP 503 while the model is not loaded; invalid bodies get 422.
    """
    if session is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    with _inference_lock:
        scores = _score_pairs(req.query, req.documents)

    order = np.argsort(-scores, kind="stable")
    limit = min(req.top_n, len(req.documents)) if req.top_n else len(req.documents)

    return RerankResponse(
        results=[
            RerankItem(index=int(idx), relevance_score=float(scores[idx]))
            for idx in order[:limit]
        ]
    )
