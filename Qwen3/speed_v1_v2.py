"""Per-frame timing of two native export variants at batch 1, as the C# backend runs them on CUDA.

The talker decode step and the code predictor each replay a captured CUDA graph with fixed GPU
buffers. Runs alternate between the variants so background load affects both alike.
Usage: speed_v1_v2.py VARIANT_A VARIANT_B [--rounds N]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from talker_verify import run_static_talker
from qwen3_config import graph_path


def predictor_ms(folder, graph_id, frames=200):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(graph_path(folder, "code_predictor")), options,
                                   providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})])
    inputs = {i.name: i for i in session.get_inputs()}
    hidden = inputs["talker_hidden"].shape[1]
    batched = len(inputs["uniforms"].shape) == 2
    host = {"talker_hidden": np.random.randn(1, hidden).astype(np.float32), "first_code": np.array([[5]], np.int64),
            "text_embed": np.zeros((1, hidden), np.float32), "do_sample": np.array([True]),
            "temperature": np.array([0.9], np.float32), "top_k": np.array([50], np.int64),
            "top_p": np.array([1.0], np.float32),
            "uniforms": np.random.rand(*((1, 15) if batched else (15,))).astype(np.float32)}
    device = {k: ort.OrtValue.ortvalue_from_numpy(v, "cuda", 0) for k, v in host.items()}
    codes = ort.OrtValue.ortvalue_from_shape_and_type([1, 16], np.int64, "cuda", 0)
    embeds = ort.OrtValue.ortvalue_from_shape_and_type([1, 1, hidden], np.float32, "cuda", 0)
    binding = session.io_binding()
    for k, v in device.items():
        binding.bind_ortvalue_input(k, v)
    binding.bind_ortvalue_output("codes", codes)
    binding.bind_ortvalue_output("next_embeds", embeds)
    run_options = ort.RunOptions()
    run_options.add_run_config_entry("gpu_graph_id", str(graph_id))
    for _ in range(5):
        session.run_with_iobinding(binding, run_options)
    started = time.perf_counter()
    for _ in range(frames):
        device["uniforms"].update_inplace(np.random.rand(*host["uniforms"].shape).astype(np.float32))
        session.run_with_iobinding(binding, run_options)
        codes.numpy()
    return (time.perf_counter() - started) * 1000 / frames


def talker_ms(folder, graph_id, prefill=120, calls=300):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(graph_path(folder, "talker")), options,
                                   providers=[("CUDAExecutionProvider", {"enable_cuda_graph": "1"})])
    hidden = session.get_inputs()[0].shape[2]
    embeds = (np.random.randn(prefill + calls, hidden) * 0.05).astype(np.float32)
    run_static_talker(session, embeds, prefill, 20, graph_id)
    return run_static_talker(session, embeds, prefill, calls, graph_id + 1)[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variants", nargs=2)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    ort.preload_dlls()
    results = {v: {"talker": [], "predictor": []} for v in args.variants}
    for round_index in range(args.rounds):
        for variant in args.variants:
            folder = Path(variant)
            results[variant]["talker"].append(talker_ms(folder, 10 * round_index + 1))
            results[variant]["predictor"].append(predictor_ms(folder, 10 * round_index + 5))
    for variant, timings in results.items():
        t, p = min(timings["talker"]), min(timings["predictor"])
        print(f"{variant}: talker step {t:.2f} ms, code predictor {p:.2f} ms, frame {t + p:.2f} ms (best of {args.rounds})")


if __name__ == "__main__":
    main()
