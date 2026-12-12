"""Check a native export variant from export_qwen3.py against PyTorch.

1. talker.onnx, teacher forced on talker_expected.py output and run as the C# backend runs it
   (shared KV buffers, CUDA graphs on CUDA). The first-code choice applies PyTorch's repetition
   penalty and suppressed tokens. Logits and hidden states are compared by cosine.
2. code_predictor.onnx: the sampler against the NumPy port of the C# sampler, greedy residual codes
   against fp32 PyTorch greedy decoding (not teacher forced within a frame), and sampled codes
   that fp32 PyTorch, teacher forced on them, would also pick with the same random number.
   next_embeds is compared with the next PyTorch talker input.
3. text_embed, codec_embed, residual_embed and speaker_encoder against the PyTorch modules.

Exits with status 1 when a check fails. The first-code threshold is lower for the int8 talker.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from qwen_tts.core.models import modeling_qwen3_tts as modeling

from export_talker_fp16 import CodePredictor
from frame_verify import check_sampler, frame_feeds, sampled_agreement
from talker_verify import cosine, greedy_first_code, run_static_talker
from qwen3_config import GRAPH_FILES, graph_path


def sessions(folder, on_cuda):
    options = ort.SessionOptions()
    options.log_severity_level = 3
    if not on_cuda:
        # Idle threads of one session otherwise spin and slow the others down about threefold.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    plain = ["CUDAExecutionProvider", "CPUExecutionProvider"] if on_cuda else ["CPUExecutionProvider"]
    graph = [("CUDAExecutionProvider", {"enable_cuda_graph": "1"})] if on_cuda else plain
    config = json.loads((folder / "config.json").read_text())
    opened = {}
    for name in GRAPH_FILES:
        if not graph_path(folder, name).is_file():
            continue
        providers = graph if name == "talker" else plain
        opened[name] = ort.InferenceSession(str(graph_path(folder, name)), options, providers=providers)
    return config, opened


def check_talker(session, data, on_cuda, min_argmax, min_cos):
    eos, vocab, penalty = int(data["eos"]), int(data["vocab"]), float(data["penalty"])
    ok = True
    for case, key in enumerate(sorted(k[:-len("_codes")] for k in data.files if k.endswith("_codes")), start=1):
        codes, ref_logits, ref_hidden = data[f"{key}_codes"], data[f"{key}_logits"], data[f"{key}_hidden"]
        positions = data[f"{key}_positions"]
        if not (positions == np.arange(positions.shape[1])).all():
            raise SystemExit(f"{key}: positions differ from cache indices")
        logits, hidden, step_ms = run_static_talker(session, data[f"{key}_embeds"], int(data[f"{key}_prefill"]),
                                                    ref_logits.shape[0], case, on_cuda)
        expected = [greedy_first_code(row, codes[:k, 0], penalty, vocab, eos) for k, row in enumerate(ref_logits)]
        chosen = [greedy_first_code(row, codes[:k, 0], penalty, vocab, eos) for k, row in enumerate(logits)]
        match = float(np.mean(np.equal(chosen, expected)))
        logit_cos = min(cosine(a, b) for a, b in zip(logits, ref_logits))
        hidden_cos = min(cosine(a, b) for a, b in zip(hidden, ref_hidden))
        finite = all(np.all(np.isfinite(row)) for row in logits + hidden)
        ends = expected[-1] != eos or chosen[-1] == eos
        case_ok = finite and ends and match >= min_argmax and logit_cos >= min_cos
        ok &= case_ok
        print(f"talker {key:>14}: {len(logits)} calls | first code {match:.4f}, logits cos min {logit_cos:.5f}, "
              f"hidden cos min {hidden_cos:.5f}, end token {'ok' if ends else 'MISSED'}, finite {finite}, "
              f"{step_ms:.1f} ms/step | {'ok' if case_ok else 'FAIL'}")
    return ok


def check_frames(frame, talker, data, draws, min_greedy, min_sampled):
    groups = talker.config.num_code_groups
    tables = [talker.model.codec_embedding.weight.detach().numpy()]
    tables += [t.weight.detach().numpy() for t in talker.code_predictor.model.codec_embedding]
    reference = CodePredictor(talker, prepared_mask=False).eval()
    rng = np.random.default_rng(11)
    total = greedy_same = sampled_same = frames_total = frames_same = 0
    worst_cos, finite = 1.0, True
    for case in sorted(k[:-len("_codes")] for k in data.files if k.endswith("_codes")):
        codes, hidden = data[f"{case}_codes"], data[f"{case}_hidden"]
        embeds, prefill = data[f"{case}_embeds"], int(data[f"{case}_prefill"])
        frames = min(len(codes), len(embeds) - prefill)
        for f in range(len(codes)):
            residual = sum(tables[g][codes[f, g]] for g in range(groups))
            next_input = embeds[prefill + f] if f < frames else residual
            out_codes, out_embeds = frame.run(None, frame_feeds(hidden[f], codes[f, 0], next_input - residual, False,
                                                                np.zeros(groups - 1)))
            same = out_codes[0] == codes[f]
            total += groups - 1
            greedy_same += int(same[1:].sum())
            frames_total += 1
            frames_same += int(same.all())
            finite &= bool(np.isfinite(out_embeds).all())
            if same.all() and f < frames:
                worst_cos = min(worst_cos, cosine(out_embeds[0, 0], next_input))
            for _ in range(draws):
                uniforms = rng.random(groups - 1)
                sampled = frame.run(None, frame_feeds(hidden[f], codes[f, 0], next_input - residual, True, uniforms))[0][0]
                sampled_same += sampled_agreement(reference, hidden[f], sampled, uniforms)
    greedy, sampled = greedy_same / total, sampled_same / (total * draws)
    print(f"code_predictor: greedy codes vs PyTorch {greedy:.4f} ({total} codes, whole frames {frames_same}/{frames_total}), "
          f"sampled codes PyTorch would also pick {sampled:.4f}, next_embeds cos min {worst_cos:.6f}, finite {finite}")
    return finite and greedy >= min_greedy and sampled >= min_sampled and worst_cos >= 0.9999


def check_embeddings(opened, model, data, min_cos):
    talker = model.talker
    rng = np.random.default_rng(3)
    results = {}
    with torch.no_grad():
        text_ids = rng.integers(0, talker.config.text_vocab_size, (2, 9))
        expected = talker.text_projection(talker.model.text_embedding(torch.from_numpy(text_ids))).numpy()
        results["text_embed"] = cosine(opened["text_embed"].run(None, {"text_ids": text_ids})[0], expected)
        codec_ids = rng.integers(0, talker.config.vocab_size, (2, 9))
        expected = talker.model.codec_embedding(torch.from_numpy(codec_ids)).numpy()
        results["codec_embed"] = cosine(opened["codec_embed"].run(None, {"codec_ids": codec_ids})[0], expected)
        codes = np.concatenate([data[k] for k in data.files if k.endswith("_codes")])[:32]
        expected = talker.model.codec_embedding(torch.from_numpy(codes[:, 0]))
        for g, table in enumerate(talker.code_predictor.model.codec_embedding):
            expected = expected + table(torch.from_numpy(codes[:, g + 1]))
        rows = opened["residual_embed"].run(None, {"codec_ids": codes})[0]
        results["residual_embed"] = min(cosine(a, b) for a, b in zip(rows, expected.numpy()))
        if "speaker_encoder" in opened:
            # A mel spectrogram of 4 s of a chirp, as qwen_tts computes it for a reference recording.
            t = np.arange(4 * 24000) / 24000
            audio = (0.3 * np.sin(2 * np.pi * (120 + 300 * t) * t)).astype(np.float32)
            mel = modeling.mel_spectrogram(torch.from_numpy(audio)[None], n_fft=1024, num_mels=128,
                                           sampling_rate=24000, hop_size=256, win_size=1024, fmin=0,
                                           fmax=12000).transpose(1, 2)
            expected = model.speaker_encoder(mel).numpy()
            results["speaker_encoder"] = cosine(opened["speaker_encoder"].run(None, {"mel": mel.numpy()})[0], expected)
    print("embeddings: " + ", ".join(f"{k} cos {v:.6f}" for k, v in results.items()))
    return all(v >= min_cos for v in results.values())


def time_frames(opened, hidden_size, on_cuda):
    """Talker decode step plus code_predictor per frame, without CUDA graphs on CUDA."""
    frame = opened["code_predictor"]
    feeds = frame_feeds(np.random.randn(hidden_size).astype(np.float32), 5, np.zeros(hidden_size, np.float32), True,
                        np.random.rand(15))
    for _ in range(3):
        frame.run(None, feeds)
    started = time.perf_counter()
    for _ in range(10):
        frame.run(None, feeds)
    return (time.perf_counter() - started) / 10 * 1e3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="PyTorch Qwen3-TTS checkpoint directory")
    parser.add_argument("--variant", required=True, help="variant directory from export_qwen3.py")
    parser.add_argument("--expected", required=True, help="npz written by talker_expected.py")
    parser.add_argument("--cpu", action="store_true", help="run on CPU; the default is CUDA")
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--min-first-code", type=float)
    parser.add_argument("--min-logits-cos", type=float)
    parser.add_argument("--min-greedy", type=float)
    parser.add_argument("--min-sampled", type=float)
    parser.add_argument("--min-embed-cos", type=float, default=0.9999)
    args = parser.parse_args()
    on_cuda = not args.cpu
    if on_cuda:
        ort.preload_dlls()

    model = modeling.Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager").eval()
    config, opened = sessions(Path(args.variant), on_cuda)
    print(f"{config['device']} {config['precision']} on {'CUDA' if on_cuda else 'CPU'}")
    # int8 talker weights move near-ties: its first code agrees 96% to 100% with PyTorch. The
    # int8 variant keeps the code predictor fp32, so the predictor thresholds stay the same.
    defaults = {"min_first_code": 0.97, "min_logits_cos": 0.999, "min_greedy": 0.95, "min_sampled": 0.95}
    if config["precision"] == "int8":
        defaults["min_first_code"] = 0.95
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    data = np.load(args.expected)
    providers = ["CUDAExecutionProvider"] if on_cuda else ["CPUExecutionProvider"]
    ok = check_sampler(providers, model.talker.code_predictor.config.vocab_size)
    ok &= check_talker(opened["talker"], data, on_cuda, args.min_first_code, args.min_logits_cos)
    ok &= check_frames(opened["code_predictor"], model.talker, data, args.draws, args.min_greedy, args.min_sampled)
    ok &= check_embeddings(opened, model, data, args.min_embed_cos)
    print(f"code_predictor {time_frames(opened, model.talker.config.hidden_size, on_cuda):.1f} ms per frame")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
