"""Times talker prefill, talker decode steps and code predictor calls of a native export at several batch sizes.

Runs on CUDA with device buffers bound through I/O binding and without CUDA graphs, so the numbers
show how kernel time grows with the batch. Prints milliseconds per call and per row.
ORT_CUDA_GEMM_OPTIONS is read once per process, so compare its settings in separate runs.
Usage: batch_speed.py VARIANT [--batches 1 4 16 64] [--prefill 100] [--calls 50]
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from qwen3_config import graph_path


def session(folder, name):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(graph_path(folder, name)), options,
                                providers=["CUDAExecutionProvider"])


def timed(run, calls):
    run()
    start = time.perf_counter()
    for _ in range(calls):
        run()
    return 1000 * (time.perf_counter() - start) / calls


def talker_runner(talker, rows, length, capacity):
    """Returns a function that runs the talker on [rows, length] inputs with a shared KV buffer."""
    inputs = {i.name: i for i in talker.get_inputs()}
    past = [n for n in inputs if n.startswith("past_key_values.")]
    _, heads, _, head_dim = inputs[past[0]].shape
    kv_type = np.float16 if inputs[past[0]].type == "tensor(float16)" else np.float32
    hidden = inputs["inputs_embeds"].shape[2]
    binding = talker.io_binding()
    keep = []

    def bind(name, array):
        value = ort.OrtValue.ortvalue_from_numpy(array, "cuda", 0)
        keep.append(value)
        binding.bind_ortvalue_input(name, value)

    bind("inputs_embeds", np.random.randn(rows, length, hidden).astype(np.float32) * 0.05)
    bind("seqlens_k", np.full(rows, capacity // 2 + length - 1, np.int32))
    binding.bind_cpu_input("total_sequence_length", np.array(capacity, np.int32))
    for name in past:
        value = ort.OrtValue.ortvalue_from_numpy(np.zeros((rows, heads, capacity, head_dim), kv_type), "cuda", 0)
        keep.append(value)
        binding.bind_ortvalue_input(name, value)
        binding.bind_ortvalue_output(name.replace("past_key_values.", "present."), value)
    for output in talker.get_outputs():
        if not output.name.startswith("present."):
            binding.bind_output(output.name, "cuda")
    return lambda: talker.run_with_iobinding(binding)


def predictor_runner(predictor, rows, groups):
    hidden = predictor.get_inputs()[0].shape[1]
    feeds = {
        "talker_hidden": np.random.randn(rows, hidden).astype(np.float32),
        "first_code": np.full((rows, 1), 5, np.int64),
        "text_embed": np.zeros((rows, hidden), np.float32),
        "do_sample": np.ones(rows, bool),
        "temperature": np.full(rows, 0.9, np.float32),
        "top_k": np.full(rows, 50, np.int64),
        "top_p": np.ones(rows, np.float32),
        "uniforms": np.random.rand(rows, groups - 1).astype(np.float32),
    }
    binding = predictor.io_binding()
    keep = [ort.OrtValue.ortvalue_from_numpy(v, "cuda", 0) for v in feeds.values()]
    for name, value in zip(feeds, keep):
        binding.bind_ortvalue_input(name, value)
    for output in predictor.get_outputs():
        binding.bind_output(output.name, "cuda")
    return lambda: predictor.run_with_iobinding(binding)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant")
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64])
    parser.add_argument("--prefill", type=int, default=100, help="prompt length of the timed prefill")
    parser.add_argument("--capacity", type=int, default=1024, help="KV buffer positions")
    parser.add_argument("--calls", type=int, default=50)
    args = parser.parse_args()
    folder = Path(args.variant)
    talker = session(folder, "talker")
    predictor = session(folder, "code_predictor")
    groups = predictor.get_outputs()[0].shape[1]
    print(f"{folder} | ORT_CUDA_GEMM_OPTIONS={os.environ.get('ORT_CUDA_GEMM_OPTIONS', 'unset')}")
    prefill = timed(talker_runner(talker, 1, args.prefill, args.capacity), args.calls)
    print(f"prefill of {args.prefill} positions: {prefill:.2f} ms")
    for rows in args.batches:
        step = timed(talker_runner(talker, rows, 1, args.capacity), args.calls)
        frame = timed(predictor_runner(predictor, rows, groups), args.calls)
        print(f"batch {rows:3d}: talker step {step:7.2f} ms, code predictor {frame:7.2f} ms, "
              f"per row {(step + frame) / rows:6.2f} ms")


if __name__ == "__main__":
    main()
