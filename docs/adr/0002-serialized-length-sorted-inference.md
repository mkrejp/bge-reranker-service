# 0002. Serialized, length-sorted inference

## Status

Accepted (recorded 2026-12-23 from code and history).

## Context

Concurrent runs on 2 vCPUs oversubscribe cores and raise peak memory.

## Decision

One inference at a time behind a lock; pairs are sorted by token length and batched (#1).

## Consequences

Concurrent requests queue. Padding cost is bounded per batch.
