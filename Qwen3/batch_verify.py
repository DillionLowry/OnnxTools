"""Check that batched talker and code predictor runs of a native export match single-row runs.

export_qwen3.py (format version 2) exports talker.onnx and code_predictor.onnx with a dynamic
batch. The C# backend prefills each row alone into its slice of the shared KV buffers, then runs
decode steps for all rows at once, with each row at its own position. This script does the same
with random prompts of different lengths:

1. Talker: each row is prefilled alone. Decode steps then run once per row with batch 1 and once
   with all rows batched, from the same caches. Logits and hidden states are compared by cosine
   and by the greedy token.
2. Code predictor: rows with their own sampling settings and uniforms run batched and one at a
   time, in batches of at most max_batch rows. Without --reference the codes must be equal. fp16
   products round differently at another batch size, which moves near-ties, so for fp16 pass the
   fp32 variant of the same model as --reference. Each row then scores how many residual codes
   agree with the reference before the first difference, batched and single. The check fails when
   the mean batched score is lower by more than --sigmas standard errors of the paired difference.
   next_embeds of rows with equal codes are compared by cosine.

On CUDA the graphs run without CUDA graphs. The script sets ORT_CUDA_GEMM_OPTIONS=2 unless it is
set, the setting the NeuralCodecs.Onnx README recommends for batched fp16: with ONNX Runtime's
default reduced-precision split-K reduction, batched fp16 codes agreed with fp32 measurably less
often than single-row codes. Exits with status 1 when a
check fails.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# fp16 CUDA GEMMs reduce split-K sums in fp32. NeuralCodecs.Onnx leaves this to the application.
os.environ.setdefault("ORT_CUDA_GEMM_OPTIONS", "2")
import onnxruntime as ort  # noqa: E402
from qwen3_config import graph_path


def cosine(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def element_type(arg):
    return {"tensor(float16)": np.float16, "tensor(float)": np.float32}[arg.type]


class Talker:
    """Runs talker.onnx with shared KV buffers bound as both past input and present output."""

    def __init__(self, session, on_cuda):
        self.session = session
        self.device = "cuda" if on_cuda else "cpu"
        inputs = {i.name: i for i in session.get_inputs()}
        self.past_names = [n for n in inputs if n.startswith("past_key_values.")]
        _, self.heads, _, self.head_dim = inputs[self.past_names[0]].shape
        self.kv_type = element_type(inputs[self.past_names[0]])

    def empty_cache(self, rows, capacity):
        return [np.zeros((rows, self.heads, capacity, self.head_dim), self.kv_type) for _ in self.past_names]

    def run(self, embeds, seqlens, cache):
        """Runs embeds [B,S,H] with seqlens [B] and returns logits, hidden states and the cache."""
        capacity = cache[0].shape[2]
        binding = self.session.io_binding()
        binding.bind_cpu_input("inputs_embeds", np.ascontiguousarray(embeds, np.float32))
        binding.bind_cpu_input("seqlens_k", np.asarray(seqlens, np.int32))
        binding.bind_cpu_input("total_sequence_length", np.array(capacity, np.int32))
        values = []
        for name, array in zip(self.past_names, cache):
            value = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(array), self.device, 0)
            values.append(value)
            binding.bind_ortvalue_input(name, value)
            binding.bind_ortvalue_output(name.replace("past_key_values.", "present."), value)
        binding.bind_output("logits", "cpu")
        binding.bind_output("hidden_states", "cpu")
        self.session.run_with_iobinding(binding)
        logits, hidden = (o.numpy().copy() for o in binding.get_outputs()[:2])
        # numpy() of a host OrtValue is a view of the wrapped array, so the cache is copied out.
        return logits, hidden, [v.numpy().copy() for v in values]


def check_talker(talker, hidden_size, rows, steps, min_cos, rng):
    lengths = rng.integers(20, 120, rows)
    capacity = int(lengths.max()) + steps
    prompts = [rng.standard_normal((1, n, hidden_size)).astype(np.float32) * 0.05 for n in lengths]
    caches, last = [], []
    for prompt, length in zip(prompts, lengths):
        logits, hidden, cache = talker.run(prompt, [length - 1], talker.empty_cache(1, capacity))
        caches.append(cache)
        last.append(hidden[0, -1])
    batched_cache = [np.concatenate([c[layer] for c in caches]) for layer in range(len(talker.past_names))]
    worst_logits = worst_hidden = 1.0
    argmax_same = total = 0
    for step in range(steps):
        embeds = rng.standard_normal((rows, 1, hidden_size)).astype(np.float32) * 0.05
        positions = lengths + step
        batch_logits, batch_hidden, batched_cache = talker.run(embeds, positions, batched_cache)
        for row in range(rows):
            logits, hidden, caches[row] = talker.run(embeds[row:row + 1], positions[row:row + 1], caches[row])
            worst_logits = min(worst_logits, cosine(logits[0, 0], batch_logits[row, 0]))
            worst_hidden = min(worst_hidden, cosine(hidden[0, 0], batch_hidden[row, 0]))
            argmax_same += int(np.argmax(logits[0, 0]) == np.argmax(batch_logits[row, 0]))
            total += 1
    ok = worst_logits >= min_cos and worst_hidden >= min_cos
    print(f"talker: {rows} rows with prompts of {lengths.min()} to {lengths.max()} positions, {steps} steps | "
          f"logits cos min {worst_logits:.6f}, hidden cos min {worst_hidden:.6f}, "
          f"greedy token {argmax_same}/{total} | {'ok' if ok else 'FAIL'}")
    return ok


def leading_matches(codes, reference):
    """Residual codes of each row that equal reference before the row's first difference."""
    scores = np.empty(len(codes))
    for index, (row, expected) in enumerate(zip(codes, reference)):
        diff = np.nonzero(row[1:] != expected[1:])[0]
        scores[index] = len(row) - 1 if diff.size == 0 else int(diff[0])
    return scores


def run_batched(session, feeds, rows, max_batch):
    """Runs the code predictor on all rows in batches of at most max_batch rows."""
    parts = [session.run(None, {name: value[start:start + max_batch] for name, value in feeds.items()})
             for start in range(0, rows, max_batch)]
    return tuple(np.concatenate([part[i] for part in parts]) for i in range(2))


def check_predictor(session, reference, hidden_states, groups, rows, max_batch, min_cos, sigmas, rng):
    """Batched against single-row code predictor runs.

    Without a reference session the codes must be equal. fp16 products can round differently at
    another batch size, which moves near-ties, so with a reference (an fp32 export of the same
    model) the batched codes must not agree with it significantly less often than single-row codes.
    """
    picks = rng.choice(len(hidden_states), rows, replace=len(hidden_states) < rows)
    hidden_size = hidden_states.shape[1]
    feeds = {
        "talker_hidden": hidden_states[picks].astype(np.float32),
        "first_code": rng.integers(0, 2048, (rows, 1)).astype(np.int64),
        "text_embed": rng.standard_normal((rows, hidden_size)).astype(np.float32) * 0.05,
        "do_sample": (np.arange(rows) % 3 != 0),
        "temperature": rng.choice([0.5, 0.9, 1.0], rows).astype(np.float32),
        "top_k": rng.choice([0, 1, 20, 50], rows).astype(np.int64),
        "top_p": rng.choice([0.8, 1.0], rows).astype(np.float32),
        "uniforms": rng.random((rows, groups - 1)).astype(np.float32),
    }
    codes, embeds = run_batched(session, feeds, rows, max_batch)
    single_codes, worst = np.empty_like(codes), 1.0
    for row in range(rows):
        row_codes, row_embeds = session.run(None, {name: value[row:row + 1] for name, value in feeds.items()})
        single_codes[row] = row_codes[0]
        if np.array_equal(row_codes[0], codes[row]):
            worst = min(worst, cosine(row_embeds[0], embeds[row]))
    equal = int(sum(np.array_equal(a, b) for a, b in zip(codes, single_codes)))
    if reference is None:
        ok = equal == rows and worst >= min_cos
        print(f"code predictor: {equal}/{rows} rows with equal codes, next_embeds cos min {worst:.6f} | "
              f"{'ok' if ok else 'FAIL'}")
        return ok
    expected = run_batched(reference, feeds, rows, max_batch)[0]
    batched = leading_matches(codes, expected) / (groups - 1)
    single = leading_matches(single_codes, expected) / (groups - 1)
    difference = batched - single
    error = difference.std(ddof=1) / np.sqrt(rows)
    ok = difference.mean() >= -sigmas * error and worst >= min_cos
    print(f"code predictor: {equal}/{rows} rows equal to single-row runs; codes agreeing with the reference "
          f"before the first difference: batched {batched.mean():.4f}, single {single.mean():.4f}, "
          f"difference {difference.mean():+.4f} (standard error {error:.4f}); "
          f"next_embeds cos min over equal rows {worst:.6f} | {'ok' if ok else 'FAIL'}")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, help="native export variant folder")
    parser.add_argument("--cpu", action="store_true", help="run on CPU instead of CUDA")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--min-cos", type=float, default=0.9999)
    parser.add_argument("--predictor-rows", type=int, default=512)
    parser.add_argument("--reference", help="fp32 variant of the same model; needed for fp16 code predictor checks")
    parser.add_argument("--seed", type=int, default=3, help="seed of the random inputs")
    parser.add_argument("--expected", help="npz from talker_expected.py, whose hidden states feed the code predictor")
    parser.add_argument("--sigmas", type=float, default=3.0,
                        help="standard errors by which batched codes may agree less often with the reference")
    args = parser.parse_args()
    folder = Path(args.variant)
    config = json.loads((folder / "config.json").read_text())
    if config.get("max_batch", 1) < 2:
        raise SystemExit(f"{folder} has no max_batch, so its graphs have batch 1")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    providers = ["CPUExecutionProvider"] if args.cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    talker_session = ort.InferenceSession(str(graph_path(folder, "talker")), options,
                                          providers=providers)
    predictor = ort.InferenceSession(str(graph_path(folder, "code_predictor")), options,
                                     providers=providers)
    hidden_size = talker_session.get_inputs()[0].shape[2]
    groups = predictor.get_outputs()[0].shape[1]
    reference = None
    if args.reference:
        reference_folder = Path(args.reference)
        reference = ort.InferenceSession(
            str(graph_path(reference_folder, "code_predictor")), options,
            providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(args.seed)
    if args.expected:
        # Talker hidden states give the code predictor peaked logits, as in generation.
        data = np.load(args.expected)
        hidden_states = np.concatenate([data[k] for k in sorted(data.files) if k.endswith("_hidden")])
    else:
        hidden_states = rng.standard_normal((args.predictor_rows, hidden_size)).astype(np.float32)
    ok = check_talker(Talker(talker_session, not args.cpu), hidden_size, args.rows, args.steps, args.min_cos, rng)
    ok &= check_predictor(predictor, reference, hidden_states, groups, args.predictor_rows,
                          config.get("max_batch", 1), args.min_cos, args.sigmas, rng)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
