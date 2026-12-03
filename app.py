import os
from contextlib import asynccontextmanager
from typing import List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from tokenizers import Tokenizer

MODEL_DIR = os.getenv("MODEL_DIR", "/app/model")
MODEL_PATH = os.path.join(MODEL_DIR, "model_int8.onnx")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.json")

MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
INTRA_THREADS = int(os.getenv("OMP_NUM_THREADS", "2"))

session: Optional[ort.InferenceSession] = None
tokenizer: Optional[Tokenizer] = None
input_names: set[str] = set()


def _load_model() -> None:
    global session, tokenizer, input_names

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = INTRA_THREADS
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True

    session = ort.InferenceSession(
        MODEL_PATH,
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    input_names = {inp.name for inp in session.get_inputs()}

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    tok.enable_truncation(max_length=MAX_LENGTH)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    tokenizer = tok


@asynccontextmanager
async def lifespan(_: FastAPI):
    _load_model()
    yield


app = FastAPI(title="bge-reranker-v2-m3-int8", lifespan=lifespan)


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1)
    documents: List[str] = Field(..., min_length=1, max_length=256)
    top_n: Optional[int] = Field(default=None, ge=1)


class RerankItem(BaseModel):
    index: int
    relevance_score: float


class RerankResponse(BaseModel):
    results: List[RerankItem]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def _score_pairs(query: str, documents: List[str]) -> np.ndarray:
    assert session is not None and tokenizer is not None
    all_logits: List[np.ndarray] = []

    for start in range(0, len(documents), BATCH_SIZE):
        chunk = documents[start : start + BATCH_SIZE]
        encodings = tokenizer.encode_batch([(query, doc) for doc in chunk])

        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        logits = session.run(None, feed)[0]
        logits = np.squeeze(logits, axis=-1) if logits.ndim > 1 else logits
        all_logits.append(logits.astype(np.float32))

    return _sigmoid(np.concatenate(all_logits))


@app.get("/health")
def health():
    if session is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok"}


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest):
    if session is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    scores = _score_pairs(req.query, req.documents)
    order = np.argsort(-scores)
    limit = min(req.top_n, len(req.documents)) if req.top_n else len(req.documents)

    return RerankResponse(
        results=[
            RerankItem(index=int(idx), relevance_score=float(scores[idx]))
            for idx in order[:limit]
        ]
    )
