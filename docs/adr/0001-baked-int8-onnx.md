# 0001. Bake an INT8 ONNX model into the image

## Status

Accepted (recorded 2026-12-23 from code and history).

## Context

The service runs on CPU within 4 GB and sleeps when idle.

## Decision

The build downloads `model_int8.onnx`, pre-optimizes the graph and ships it in the image; runtime is offline.

## Consequences

Wake-ups skip download and graph fusion. A model change needs a rebuild.
