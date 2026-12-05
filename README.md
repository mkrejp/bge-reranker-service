# bge-reranker-service

Private INT8 ONNX microservice for [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3), deployed in Railway project `geo-servus` with a **4 GB RAM** cap and **App Sleeping** (scale-to-zero).

The Docker image bakes [`onnx-community/bge-reranker-v2-m3-ONNX`](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX) (`onnx/model_int8.onnx`, ~571 MB) at build time and pre-optimizes the ONNX graph (`optimize_model.py`, saved as `model_int8_opt.onnx`), so wake-ups skip graph fusion. Runtime stays offline (`HF_HUB_OFFLINE=1`) so Railway wake-ups do not hit Hugging Face.

## Endpoints

- `GET /health` — returns `{"status":"ok"}` once the ONNX session and tokenizer are loaded; otherwise HTTP 503.
- `POST /rerank` — body `{ "query": string, "documents": string[], "top_n": number }` (`top_n` optional). Returns sorted `results` with `index` and `relevance_score` (sigmoid of the model logit).

## Performance notes

- Documents are tokenized once, sorted by token length and batched (`BATCH_SIZE`, default 8), so each batch pads only to its own longest pair. Scores are returned in the original order.
- Inference is serialized with a lock: concurrent requests queue instead of oversubscribing the 2 vCPUs.
- `MAX_LENGTH` (default 512) caps query+document tokens. Lower values (384/256) are much faster if your chunks are short; check relevance before changing it.
- `bench.py` measures p50/p95 latency and throughput against a running instance:
  `python bench.py --url http://localhost:8080 --docs 32 --requests 20 --concurrency 4`

## Railway

- Private URL (same project/environment only, no public domain): `http://bge-reranker.railway.internal:8080`
- Limits: **2 vCPU / 4 GB RAM**, region `europe-west4`
- `sleepApplication = true` (Serverless / App Sleeping)
- Started by `run.py` (Dockerfile `CMD`, single uvicorn worker on a dual-stack `::` socket); `OMP_NUM_THREADS=2`
- Healthcheck: `/health` (timeout 60s, to cover model load on wake)

The first request after sleep may get a short `502`/`503` while the container wakes. Retry with backoff.

## Node.js / TypeScript helper

```ts
export interface RerankResult {
  index: number;
  relevance_score: number;
}

export interface RerankOptions {
  topN?: number;
  /** Default: http://bge-reranker.railway.internal:8080 */
  baseUrl?: string;
  /** Per-attempt timeout in ms (default: 20_000 to cover cold start + inference) */
  timeoutMs?: number;
  /** Max attempts including cold-start retries (default: 4) */
  maxAttempts?: number;
}

const RETRYABLE_STATUS = new Set([502, 503, 504]);

export async function rerankDocuments(
  query: string,
  documents: string[],
  options: RerankOptions = {}
): Promise<RerankResult[]> {
  if (documents.length === 0) return [];

  const baseUrl = (
    options.baseUrl ??
    process.env.RERANKER_URL ??
    "http://bge-reranker.railway.internal:8080"
  ).replace(/\/+$/, "");

  const timeoutMs = options.timeoutMs ?? 20_000;
  const maxAttempts = options.maxAttempts ?? 4;

  let lastError: unknown;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
      const res = await fetch(`${baseUrl}/rerank`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          documents,
          ...(options.topN ? { top_n: options.topN } : {}),
        }),
        signal: controller.signal,
      });

      if (res.ok) {
        const data = (await res.json()) as { results: RerankResult[] };
        return data.results;
      }

      if (!RETRYABLE_STATUS.has(res.status) || attempt === maxAttempts) {
        const body = await res.text().catch(() => "");
        throw new Error(`Reranker HTTP ${res.status}: ${body}`);
      }

      lastError = new Error(`Reranker cold-start HTTP ${res.status}`);
    } catch (err) {
      lastError = err;
      if (attempt === maxAttempts) break;
    } finally {
      clearTimeout(timer);
    }

    // Backoff for Railway wake-up: 1.5s, 3s, 6s
    const delayMs = 1500 * 2 ** (attempt - 1);
    await new Promise((r) => setTimeout(r, delayMs));
  }

  throw lastError instanceof Error
    ? lastError
    : new Error(`Reranker failed after ${maxAttempts} attempts`);
}
```
