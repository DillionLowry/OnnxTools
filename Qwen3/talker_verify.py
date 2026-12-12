"""Teacher-forced check of an export's talker_cache and code_predictor against talker_expected.py output.

With --static, a static-cache talker (talker_static.onnx from export_talker_static.py) replaces
talker_cache in the talker checks, on CUDA or with --cpu. native_verify.py checks the talker of
a native export from export_qwen3.py the same way.

The talker runs a prefill and then one KV-cache step per frame, as the C# backend does, but always
on the PyTorch trajectory, so one differing step does not change the later inputs. Its first-code
choice applies the repetition penalty and suppressed tokens of PyTorch greedy decoding. The code
predictor gets the PyTorch hidden state and codes of every frame. Exits non-zero when a check fails.
"""
import argparse
import time

import numpy as np
import onnxruntime as ort

MIN_ARGMAX = 0.97
MIN_COSINE = 0.999


def cosine(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def element_type(arg):
    return np.float16 if arg.type == "tensor(float16)" else np.float32


def run_talker(session, embeds, positions, prefill, calls):
    inputs = {i.name: i for i in session.get_inputs()}
    past_names = [n for n in inputs if n not in ("inputs_embeds", "position_ids", "attention_mask")]
    embed_type, kv_type = element_type(inputs["inputs_embeds"]), element_type(inputs[past_names[0]])
    _, heads, _, head_dim = inputs[past_names[0]].shape
    feeds = {"inputs_embeds": embeds[None, :prefill].astype(embed_type),
             "position_ids": positions[:, None, :prefill],
             "attention_mask": np.ones((1, prefill), np.int64)}
    feeds.update({n: np.zeros((1, heads, 0, head_dim), kv_type) for n in past_names})
    logits, hidden = [], []
    started = time.perf_counter()
    out = session.run(None, feeds)
    for k in range(calls):
        logits.append(out[0][0, -1].astype(np.float32))
        hidden.append(out[1][0, -1].astype(np.float32))
        if k == calls - 1:
            break
        p = prefill + k
        feeds = {"inputs_embeds": embeds[None, p:p + 1].astype(embed_type),
                 "position_ids": positions[:, None, p:p + 1],
                 "attention_mask": np.ones((1, p + 1), np.int64)}
        feeds.update({n: out[2 + i] for i, n in enumerate(past_names)})
        out = session.run(None, feeds)
    return logits, hidden, (time.perf_counter() - started) * 1000 / calls


def run_static_talker(session, embeds, prefill, calls, graph_id, on_cuda=True):
    """run_talker for a static-cache talker (talker_static.onnx or a native talker.onnx), as the
    C# backend runs it.

    Each layer has one KV buffer bound as both past input and present output. On CUDA the prefill
    runs without a CUDA graph, and decode steps use fixed GPU buffers and replay a captured graph.
    A captured graph keeps the buffer addresses it was captured with, so every call with new
    buffers needs its own graph_id. On CPU every call runs normally.
    """
    inputs = {i.name: i for i in session.get_inputs()}
    past_names = [n for n in inputs if n.startswith("past_key_values.")]
    _, heads, _, head_dim = inputs[past_names[0]].shape
    hidden_size = inputs["inputs_embeds"].shape[2]
    capacity = prefill + calls
    if on_cuda:
        device = lambda array: ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(array), "cuda", 0)
    else:
        # ortvalue_from_numpy wraps host arrays without copying, so a temporary array would leave
        # the OrtValue pointing at freed memory. These values own their memory instead.
        def device(array):
            value = ort.OrtValue.ortvalue_from_shape_and_type(array.shape, array.dtype)
            value.update_inplace(np.ascontiguousarray(array))
            return value
    kv_type = element_type(inputs[past_names[0]])
    cache = [device(np.zeros((1, heads, capacity, head_dim), kv_type)) for _ in past_names]
    total = np.array(capacity, np.int32)

    def bind(binding):
        binding.bind_cpu_input("total_sequence_length", total)
        for i, name in enumerate(past_names):
            binding.bind_ortvalue_input(name, cache[i])
            binding.bind_ortvalue_output(name.replace("past_key_values.", "present."), cache[i])

    logits, hidden = [], []
    started = time.perf_counter()
    prefill_binding, prefill_options = session.io_binding(), ort.RunOptions()
    if on_cuda:
        prefill_options.add_run_config_entry("gpu_graph_id", "-1")
    prefill_binding.bind_cpu_input("inputs_embeds", embeds[None, :prefill].astype(np.float32))
    prefill_binding.bind_cpu_input("seqlens_k", np.array([prefill - 1], np.int32))
    prefill_binding.bind_output("logits", "cpu")
    prefill_binding.bind_output("hidden_states", "cpu")
    bind(prefill_binding)
    session.run_with_iobinding(prefill_binding, prefill_options)
    out = prefill_binding.get_outputs()
    logits.append(out[0].numpy()[0, -1].astype(np.float32))
    hidden.append(out[1].numpy()[0, -1].astype(np.float32))

    step_embeds, step_length = device(np.zeros((1, 1, hidden_size), np.float32)), device(np.zeros(1, np.int32))
    step_logits = device(np.zeros((1, 1, logits[0].size), np.float32))
    step_hidden = device(np.zeros((1, 1, hidden_size), np.float32))
    binding, options = session.io_binding(), ort.RunOptions()
    if on_cuda:
        options.add_run_config_entry("gpu_graph_id", str(graph_id))
    binding.bind_ortvalue_input("inputs_embeds", step_embeds)
    binding.bind_ortvalue_input("seqlens_k", step_length)
    binding.bind_ortvalue_output("logits", step_logits)
    binding.bind_ortvalue_output("hidden_states", step_hidden)
    bind(binding)
    for k in range(1, calls):
        p = prefill + k - 1
        step_embeds.update_inplace(np.ascontiguousarray(embeds[None, p:p + 1].astype(np.float32)))
        step_length.update_inplace(np.array([p], np.int32))
        session.run_with_iobinding(binding, options)
        # On CPU numpy() is a view of the reused output buffer.
        logits.append(step_logits.numpy()[0, 0].copy())
        hidden.append(step_hidden.numpy()[0, 0].copy())
    return logits, hidden, (time.perf_counter() - started) * 1000 / calls


def greedy_first_code(row, history, penalty, vocab, eos):
    row = row.copy()
    for token in set(history.tolist()):
        row[token] = row[token] * penalty if row[token] < 0 else row[token] / penalty
    row[vocab - 1024:] = np.where(np.arange(vocab - 1024, vocab) == eos, row[vocab - 1024:], -np.inf)
    return int(np.argmax(row))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("export_dir")
    parser.add_argument("expected")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--reference-export", help="fp32 export whose code_predictor logits the candidate's are compared to")
    parser.add_argument("--static", help="talker_static.onnx or native talker.onnx to check in place of the export's talker_cache")
    args = parser.parse_args()

    if not args.cpu:
        ort.preload_dlls()
    providers = ["CPUExecutionProvider"] if args.cpu else ["CUDAExecutionProvider"]
    options = ort.SessionOptions()
    options.log_severity_level = 3
    if args.static:
        static = ort.InferenceSession(args.static, options, providers=providers if args.cpu else
                                      [("CUDAExecutionProvider", {"enable_cuda_graph": "1"})])
        talker = None
    else:
        talker = ort.InferenceSession(f"{args.export_dir}/talker_cache.onnx", options, providers=providers)
    predictor = ort.InferenceSession(f"{args.export_dir}/code_predictor.onnx", options, providers=providers)
    hidden_type = element_type(predictor.get_inputs()[0])
    reference = None
    if args.reference_export:
        reference = ort.InferenceSession(f"{args.reference_export}/code_predictor.onnx", options, providers=providers)

    data = np.load(args.expected)
    eos, vocab, penalty = int(data["eos"]), int(data["vocab"]), float(data["penalty"])
    failures = 0
    for case, key in enumerate(sorted(k[:-len("_codes")] for k in data.files if k.endswith("_codes")), start=1):
        codes, ref_logits, ref_hidden = data[f"{key}_codes"], data[f"{key}_logits"], data[f"{key}_hidden"]
        frames, calls = codes.shape[0], ref_logits.shape[0]
        if talker is None:
            # The static talker takes no positions. They must equal the cache indices.
            positions = data[f"{key}_positions"]
            if not (positions == np.arange(positions.shape[1])).all():
                raise SystemExit(f"{key}: positions differ from cache indices")
            logits, hidden, step_ms = run_static_talker(static, data[f"{key}_embeds"], int(data[f"{key}_prefill"]),
                                                        calls, case, on_cuda=not args.cpu)
        else:
            logits, hidden, step_ms = run_talker(talker, data[f"{key}_embeds"], data[f"{key}_positions"],
                                                 int(data[f"{key}_prefill"]), calls)
        # A frame's residual codes come from the next talker call, so a run stopped by the token
        # limit drops the last first code. The reference logits give the choice of every call.
        expected = [greedy_first_code(row, codes[:k, 0], penalty, vocab, eos) for k, row in enumerate(ref_logits)]
        chosen = [greedy_first_code(row, codes[:k, 0], penalty, vocab, eos) for k, row in enumerate(logits)]
        talker_match = float(np.mean(np.equal(chosen, expected)))
        logit_cos = min(cosine(a, b) for a, b in zip(logits, ref_logits))
        hidden_cos = min(cosine(a, b) for a, b in zip(hidden, ref_hidden))
        talker_finite = all(np.all(np.isfinite(row)) for row in logits + hidden)
        ends = expected[-1] != eos or chosen[-1] == eos

        matches, predictor_finite, elapsed, reference_cos = [], True, 0.0, []
        for t in range(frames):
            started = time.perf_counter()
            group_logits = predictor.run(None, {"talker_hidden": ref_hidden[t][None].astype(hidden_type),
                                                "codec_ids": codes[t][None]})[0][0].astype(np.float32)
            elapsed += time.perf_counter() - started
            predictor_finite &= bool(np.all(np.isfinite(group_logits)))
            matches.extend(np.argmax(group_logits, axis=-1) == codes[t][1:])
            if reference is not None:
                expected_logits = reference.run(None, {"talker_hidden": ref_hidden[t][None].astype(np.float32),
                                                       "codec_ids": codes[t][None]})[0][0]
                reference_cos.extend(cosine(a, b) for a, b in zip(group_logits, expected_logits))
        call_ms = elapsed * 1000 / frames
        predictor_match = float(np.mean(matches))
        reference_text = f", logits cos vs reference min {min(reference_cos):.5f}" if reference_cos else ""

        ok = (talker_finite and predictor_finite and ends and talker_match >= MIN_ARGMAX
              and predictor_match >= MIN_ARGMAX and logit_cos >= MIN_COSINE)
        failures += not ok
        print(f"{key:>14}: {frames} frames | talker argmax {talker_match:.4f}, logits cos min {logit_cos:.5f}, "
              f"hidden cos min {hidden_cos:.5f}, end token {'ok' if ends else 'MISSED'}, finite {talker_finite}, "
              f"{step_ms:.1f} ms/step | predictor argmax {predictor_match:.4f}{reference_text}, "
              f"finite {predictor_finite}, {call_ms:.2f} ms/call | {'ok' if ok else 'FAIL'}")
    if failures:
        raise SystemExit(f"{failures} cases failed")


if __name__ == "__main__":
    main()
