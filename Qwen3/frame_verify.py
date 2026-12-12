"""Check code_frame.onnx against PyTorch, the C# sampler and the 15-call code_predictor path.

1. Sampler: the graph's sampling function, exported alone, against a NumPy port of
   SamplingUtils.SampleNextToken on random logits and settings. Every token must match.
2. Greedy: for each reference frame from talker_expected.py, the talker hidden state and first
   code go in. The residual codes are compared with fp32 PyTorch greedy decoding and next_embeds
   with the next talker input. Codes are not teacher forced inside a frame, so one near-tie flip
   also changes the later codes of that frame. code_predictor.onnx, run 15 times per frame like
   the C# loop, gets the same comparison.
3. Sampled: the same frames sampled by code_frame and by code_predictor.onnx with the NumPy
   sampler, using the same uniforms. For each path, the share of codes that fp32 PyTorch logits,
   teacher forced on that path's codes, would also sample.

code_frame passes when its agreement is within --tolerance of code_predictor's. Exits with
status 1 when a check fails. The timing runs without a CUDA graph, unlike the C# backend.
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from qwen_tts.core.models import modeling_qwen3_tts as modeling

from export_frame_fp16 import sample
from export_talker_fp16 import CodePredictor


def reference_sample(logits, do_sample, temperature, top_k, top_p, uniform):
    """NumPy port of SamplingUtils.SampleNextToken for one row without penalties."""
    inv = np.float32(1.0 / (temperature if temperature > 0 else 1.0))
    row = logits.astype(np.float32) * inv
    if not do_sample:
        return int(np.argmax(row))
    count = row.size
    if 0 < top_k < count:
        threshold = np.sort(row)[::-1][top_k - 1]
        row = np.where(row < threshold, -np.inf, row).astype(np.float32)
    if top_p < 1.0:
        exp = np.exp(row - row.max()).astype(np.float32)
        probs = (exp / np.float32(exp.astype(np.float64).sum())).astype(np.float32)
        order = np.argsort(-probs, kind="stable")
        cumulative = np.cumsum(probs[order], dtype=np.float32)
        reached = np.nonzero(cumulative >= top_p)[0]
        cutoff = reached[0] if reached.size else count - 1
        allowed = np.zeros(count, dtype=bool)
        allowed[order[:cutoff + 1]] = True
        row = np.where(allowed, row, -np.inf).astype(np.float32)
    exp = np.exp(row - row.max()).astype(np.float32)
    probs = exp / exp.sum(dtype=np.float32)
    target = np.float32(uniform) * probs.sum(dtype=np.float32)
    cumulative = np.cumsum(probs, dtype=np.float32)
    hits = np.nonzero(target <= cumulative)[0]
    return int(hits[0]) if hits.size else count - 1


class Sampler(torch.nn.Module):
    def forward(self, logits, do_sample, temperature, top_k, top_p, uniform):
        return sample(logits, do_sample, temperature, top_k, top_p, uniform.view(-1, 1))


def check_sampler(providers, vocabulary, cases=3000):
    rng = np.random.default_rng(7)
    example = (torch.randn(1, vocabulary), torch.tensor([True]), torch.tensor([0.9]), torch.tensor([50]),
               torch.tensor([0.8]), torch.rand(1))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sampler.onnx"
        torch.onnx.export(Sampler(), example, input_names=["logits", "do_sample", "temperature", "top_k", "top_p",
                                                           "uniform"],
                          opset_version=20, dynamo=True, optimize=True).save(str(path))
        session = ort.InferenceSession(str(path), providers=providers)
    mismatches = tie_mismatches = 0
    for case in range(cases):
        # Peaked rows like the model's. Every fifth row has exact ties at the maximum.
        tied = case % 5 == 0
        logits = (rng.standard_normal(vocabulary) * rng.uniform(0.5, 8)).astype(np.float32)
        if tied:
            logits[rng.integers(0, vocabulary, 8)] = logits.max()
        settings = dict(do_sample=bool(case % 7), temperature=float(rng.choice([0.0, 0.5, 0.9, 1.0, 1.3])),
                        top_k=int(rng.choice([0, 1, 5, 50, vocabulary, vocabulary + 3])),
                        top_p=float(rng.choice([0.05, 0.5, 0.8, 0.95, 1.0])), uniform=float(rng.random()))
        feeds = {"logits": logits[None], "do_sample": np.array([settings["do_sample"]]),
                 "temperature": np.array([settings["temperature"]], np.float32),
                 "top_k": np.array([settings["top_k"]], np.int64),
                 "top_p": np.array([settings["top_p"]], np.float32),
                 "uniform": np.array([settings["uniform"]], np.float32)}
        ours = int(session.run(None, feeds)[0][0])
        expected = reference_sample(logits, **settings)
        if ours != expected and tied:
            tie_mismatches += 1
        elif ours != expected:
            mismatches += 1
            if mismatches <= 5:
                print(f"  sampler case {case} {settings}: graph {ours}, reference {expected}")
    # At an exact tie on the top-p cutoff the graph keeps every tied token. The C# sampler keeps
    # the tied tokens its unstable sort puts first, so those rows have no single expected token.
    print(f"sampler: {cases - cases // 5 - mismatches}/{cases - cases // 5} rows without ties match, "
          f"{tie_mismatches}/{cases // 5} rows with ties differ")
    return mismatches == 0


def frame_feeds(hidden, first, text, do_sample, uniforms, temperature=0.9, top_k=50, top_p=1.0):
    """Code predictor inputs for one row: hidden and text [H], first code and settings, uniforms [G-1]."""
    return {"talker_hidden": hidden[None].astype(np.float32), "first_code": np.array([[first]], np.int64),
            "text_embed": text[None].astype(np.float32), "do_sample": np.array([do_sample]),
            "temperature": np.array([temperature], np.float32), "top_k": np.array([top_k], np.int64),
            "top_p": np.array([top_p], np.float32), "uniforms": uniforms[None].astype(np.float32)}


def predictor_frame(session, hidden, first, groups, do_sample, uniforms, temperature=0.9, top_k=50, top_p=1.0):
    """The C# 15-call loop: code_predictor.onnx once per residual code, sampled on the host."""
    codes = np.zeros((1, groups), np.int64)
    codes[0, 0] = first
    for group in range(1, groups):
        logits = session.run(None, {"talker_hidden": hidden[None].astype(np.float32), "codec_ids": codes})[0]
        codes[0, group] = reference_sample(logits[0, group - 1], do_sample, temperature, top_k, top_p,
                                           uniforms[group - 1])
    return codes[0]


def sampled_agreement(reference, hidden, codes, uniforms):
    """Residual codes of one sampled frame that fp32 PyTorch would also pick.

    PyTorch logits are teacher forced on codes and sampled with the same uniforms. This measures
    fp16 noise near sampling boundaries without the cascade that follows one different code.
    """
    with torch.no_grad():
        logits = reference(torch.from_numpy(hidden[None]), torch.from_numpy(codes[None]))[0].numpy()
    return sum(int(reference_sample(logits[g - 1], True, 0.9, 50, 1.0, uniforms[g - 1]) == codes[g])
               for g in range(1, len(codes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="PyTorch checkpoint, for the reference embeddings")
    parser.add_argument("--export", required=True, help="directory with code_frame.onnx")
    parser.add_argument("--predictor", required=True, help="code_predictor.onnx to compare sampled frames with")
    parser.add_argument("--expected", required=True, help="npz written by talker_expected.py")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--min-code-agreement", type=float, default=0.97,
                        help="greedy agreement that passes even when code_predictor agrees more")
    parser.add_argument("--draws", type=int, default=8,
                        help="sampled frames per reference frame, to keep the sampled comparison precise")
    parser.add_argument("--tolerance", type=float, default=0.01,
                        help="how far code_frame agreement may fall below code_predictor agreement")
    args = parser.parse_args()
    providers = ["CPUExecutionProvider"] if args.cpu else ["CUDAExecutionProvider", "CPUExecutionProvider"]

    model = modeling.Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager").eval()
    talker = model.talker
    groups = talker.config.num_code_groups
    tables = [talker.model.codec_embedding.weight.detach().numpy()]
    tables += [t.weight.detach().numpy() for t in talker.code_predictor.model.codec_embedding]
    vocabulary = talker.code_predictor.config.vocab_size

    ok = check_sampler(providers, vocabulary)
    frame = ort.InferenceSession(str(Path(args.export) / "code_frame.onnx"), providers=providers)
    predictor = ort.InferenceSession(args.predictor, providers=providers)
    print("providers:", frame.get_providers()[0])

    reference = CodePredictor(talker, prepared_mask=False).eval()
    data = np.load(args.expected)
    cases = sorted(k[:-len("_codes")] for k in data.files if k.endswith("_codes"))
    rng = np.random.default_rng(11)
    codes_total = codes_same = old_same = frames_total = frames_same = 0
    frame_sampled = old_sampled = 0
    worst_cos, worst_abs = 1.0, 0.0
    for case in cases:
        codes, hidden = data[f"{case}_codes"], data[f"{case}_hidden"]
        embeds, prefill = data[f"{case}_embeds"], int(data[f"{case}_prefill"])
        # The last frame has no next input when generation stopped at the frame limit.
        frames = min(len(codes), len(embeds) - prefill)
        for f in range(len(codes)):
            residual = sum(tables[g][codes[f, g]] for g in range(groups))
            next_input = embeds[prefill + f] if f < frames else residual
            text = next_input - residual
            out_codes, out_embeds = frame.run(None, frame_feeds(hidden[f], codes[f, 0], text, False,
                                                                np.zeros(groups - 1)))
            same = out_codes[0] == codes[f]
            codes_total += groups - 1
            codes_same += int(same[1:].sum())
            old = predictor_frame(predictor, hidden[f], codes[f, 0], groups, False, np.zeros(groups - 1))
            old_same += int((old[1:] == codes[f, 1:]).sum())
            frames_total += 1
            frames_same += int(same.all())
            if same.all() and f < frames:
                a, b = out_embeds[0, 0].astype(np.float64), next_input.astype(np.float64)
                worst_cos = min(worst_cos, float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
                worst_abs = max(worst_abs, float(np.abs(a - b).max()))

            for _ in range(args.draws):
                uniforms = rng.random(groups - 1)
                sampled = frame.run(None, frame_feeds(hidden[f], codes[f, 0], text, True, uniforms))[0][0]
                host = predictor_frame(predictor, hidden[f], codes[f, 0], groups, True, uniforms)
                frame_sampled += sampled_agreement(reference, hidden[f], sampled, uniforms)
                old_sampled += sampled_agreement(reference, hidden[f], host, uniforms)
            if not np.isfinite(out_embeds).all():
                print(f"  {case} frame {f}: non-finite next_embeds")
                ok = False

    rates = [codes_same / codes_total, old_same / codes_total,
             frame_sampled / (codes_total * args.draws), old_sampled / (codes_total * args.draws)]
    print(f"greedy codes vs PyTorch: code_frame {rates[0]:.4f}, code_predictor {rates[1]:.4f} "
          f"({codes_total} codes, not teacher forced within a frame); code_frame whole frames "
          f"{frames_same}/{frames_total}")
    print(f"next_embeds vs PyTorch on matching frames: min cos {worst_cos:.6f}, max abs {worst_abs:.4f}")
    print(f"sampled codes PyTorch would also pick: code_frame {rates[2]:.4f}, code_predictor {rates[3]:.4f}")
    ok &= rates[0] >= min(args.min_code_agreement, rates[1] - args.tolerance) and worst_cos >= 0.9999
    ok &= rates[2] >= rates[3] - args.tolerance

    hidden0, text0 = data[f"{cases[0]}_hidden"][0], np.zeros(hidden.shape[1], np.float32)
    uniforms = rng.random(groups - 1)
    feeds = frame_feeds(hidden0, 5, text0, True, uniforms)
    for _ in range(20):
        frame.run(None, feeds)
    started = time.perf_counter()
    for _ in range(200):
        frame.run(None, feeds)
    frame_ms = (time.perf_counter() - started) / 200 * 1e3
    started = time.perf_counter()
    for _ in range(20):
        predictor_frame(predictor, hidden0, 5, groups, True, uniforms)
    predictor_ms = (time.perf_counter() - started) / 20 * 1e3
    print(f"per frame: code_frame {frame_ms:.2f} ms, code_predictor x{groups - 1} with host sampling "
          f"{predictor_ms:.2f} ms")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
