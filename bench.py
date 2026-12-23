"""Latency benchmark for a running reranker (stdlib only).

Example:
    python bench.py --url http://localhost:8080 --docs 32 --requests 20 --concurrency 1
    python bench.py --url http://bge-reranker.railway.internal:8080 --concurrency 4

Documents have mixed lengths (short/medium/long) to reflect real retrieval chunks.
Run it before and after a change, and with different MAX_LENGTH / BATCH_SIZE values.
"""
import argparse
import json
import random
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORDS = (
    "the reranker scores each query document pair with a cross encoder model "
    "service latency depends on token count batch size padding and cpu threads "
    "railway container sleeps when idle and wakes on the first incoming request"
).split()


def make_doc(rng: random.Random) -> str:
    """Return a synthetic document of random length."""
    n = rng.choice([15, 40, 120, 300])  # words, roughly 1.3 tokens each
    return " ".join(rng.choice(WORDS) for _ in range(n))


def one_request(url: str, payload: bytes, timeout: float) -> float:
    """POST one /rerank request and return its latency in seconds; HTTP errors raise."""
    req = urllib.request.Request(
        f"{url}/rerank", data=payload, headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as res:
        res.read()
    return time.perf_counter() - t0


def main() -> None:
    """Run warmup and timed requests, then print latency and throughput."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--docs", type=int, default=32, help="documents per request")
    ap.add_argument("--requests", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    url = args.url.rstrip("/")
    rng = random.Random(args.seed)
    payload = json.dumps(
        {
            "query": "how does padding affect reranker latency on cpu",
            "documents": [make_doc(rng) for _ in range(args.docs)],
        }
    ).encode()

    for _ in range(args.warmup):
        one_request(url, payload, args.timeout)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        lat = list(
            pool.map(lambda _: one_request(url, payload, args.timeout), range(args.requests))
        )
    wall = time.perf_counter() - t0

    lat_ms = sorted(x * 1000 for x in lat)
    p95 = lat_ms[min(len(lat_ms) - 1, int(round(0.95 * (len(lat_ms) - 1))))]
    print(
        f"docs/req={args.docs} requests={args.requests} concurrency={args.concurrency}\n"
        f"  p50={statistics.median(lat_ms):.0f}ms  p95={p95:.0f}ms  max={lat_ms[-1]:.0f}ms\n"
        f"  throughput={args.requests / wall:.2f} req/s  ({args.requests * args.docs / wall:.1f} docs/s)"
    )


if __name__ == "__main__":
    main()
