# Node.js / TypeScript helper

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
