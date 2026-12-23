"""Build-time step: save an ORT-optimized copy of the model so wake-ups skip graph fusion.

Uses ORT_ENABLE_EXTENDED (not ALL): extended fusions are portable across CPUs,
while layout optimizations from ALL can be specific to the build machine.
Must run with the same onnxruntime version as the runtime image.
"""
import sys

import onnxruntime as ort


def main(src: str, dst: str) -> None:
    """Write an ORT-optimized copy of model `src` to `dst`."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    opts.optimized_model_filepath = dst
    ort.InferenceSession(src, sess_options=opts, providers=["CPUExecutionProvider"])
    print(f"optimized model written to {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
