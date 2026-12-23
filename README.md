# bge-reranker-service

Private HTTP service that reranks documents against a query with an INT8 ONNX build of [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3). The model is baked into the image, so runtime needs no network access.

## Where it fits

```mermaid
flowchart LR
  client[Services in Railway project geo-servus] -->|POST /rerank, private network| svc[bge-reranker]
  build[Docker build] -->|download model and tokenizer| hf[Hugging Face]
  build --> svc
```

| Endpoint | Behaviour |
| --- | --- |
| `GET /health` | `{"status":"ok"}` once model and tokenizer are loaded, else 503 |
| `POST /rerank` | `{query, documents[1..256], top_n?}` returns `results[{index, relevance_score}]`, best first |

## Run locally

```bash
docker build -t bge-reranker .
docker run -p 8080:8080 bge-reranker
python bench.py --url http://localhost:8080 --docs 32 --requests 20 --concurrency 4
```

## Configuration

| Name | Required | Meaning |
| --- | --- | --- |
| `PORT` | no | Listen port (default 8080) |
| `MODEL_DIR` | no | Model and tokenizer directory (default `/app/model`) |
| `MAX_LENGTH` | no | Token cap per query+document pair (default 512) |
| `BATCH_SIZE` | no | Pairs per inference batch (default 8) |
| `OMP_NUM_THREADS` | no | ONNX intra-op threads (default 2) |

## Deploy

Railway project `geo-servus`, from [`Dockerfile`](Dockerfile) and [`railway.toml`](railway.toml): one replica, App Sleeping, limits 2 vCPU / 4 GB, region `europe-west4`. Private URL `http://bge-reranker.railway.internal:8080`; no public domain.

## Operations

- Health: `GET /health` (healthcheck timeout 60 s covers model load).
- Logs: Railway service logs; HTTP access log is off.
- Backups: none needed, the service is stateless.
- Common failures: the first request after sleep may return 502/503; retry with backoff ([client helper](docs/client.md)).

## Security

No secrets and no authentication: access control is the private network. Do not add a public domain.

## Related repos and ADRs

- [Performance notes](docs/performance.md), [TypeScript client](docs/client.md), ADRs in [`docs/adr/`](docs/adr/).
