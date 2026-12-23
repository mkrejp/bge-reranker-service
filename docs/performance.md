# Performance notes

- Documents are tokenized once, sorted by token length and batched (`BATCH_SIZE`, default 8), so each batch pads only to its own longest pair. Scores are returned in the original order.
- Inference is serialized with a lock: concurrent requests queue instead of oversubscribing the 2 vCPUs.
- `MAX_LENGTH` (default 512) caps query+document tokens. Lower values (384/256) are much faster if your chunks are short; check relevance before changing it.
- `bench.py` measures p50/p95 latency and throughput against a running instance:
  `python bench.py --url http://localhost:8080 --docs 32 --requests 20 --concurrency 4`
