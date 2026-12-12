"""Save greedy fp32 PyTorch talker trajectories for talker_verify.py.

Each case stores the full talker input sequence (prefill plus one embedding per generated frame),
the position ids, the last-row logits and hidden state of every talker call, and the generated
codes. Base models get an in-context clone case and an x-vector-only case. The texts differ from
the calibration texts in talker_peaks.py.
"""
import argparse

import numpy as np
import torch
from qwen_tts import Qwen3TTSModel

TEXTS = [
    "She sells seashells by the seashore, and the shells she sells are surely seashells.",
    "Please call Stella and ask her to bring these things with her from the store.",
]
INSTRUCT = "A bright, energetic young voice with a quick pace."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ref-audio", help="reference speech for Base models")
    parser.add_argument("--ref-text", help="file with the reference transcript for Base models")
    parser.add_argument("--max-new-tokens", type=int, default=600)
    args = parser.parse_args()

    tts = Qwen3TTSModel.from_pretrained(args.model, dtype=torch.float32, device_map="cuda:0",
                                        attn_implementation="eager")
    talker = tts.model.talker
    calls = {"embeds": [], "positions": [], "logits": [], "hidden": []}

    def capture_inputs(module, positional, kwargs):
        calls["embeds"].append(kwargs["inputs_embeds"][0].detach().cpu().numpy())
        calls["positions"].append(kwargs["position_ids"][:, 0].detach().cpu().numpy())

    talker.model.register_forward_pre_hook(capture_inputs, with_kwargs=True)
    talker.model.register_forward_hook(
        lambda m, a, out: calls["hidden"].append(out.last_hidden_state[0, -1].detach().cpu().numpy()))
    talker.codec_head.register_forward_hook(
        lambda m, a, out: calls["logits"].append(out[0, -1].detach().cpu().numpy()))
    generated = {}
    original = tts.model.generate

    def generate(*a, **kw):
        result = original(*a, **kw)
        generated["codes"] = result[0][0].cpu().numpy()
        return result

    tts.model.generate = generate

    model_type = tts.model.tts_model_type
    if model_type == "base" and not (args.ref_audio and args.ref_text):
        raise SystemExit("Base models need --ref-audio and --ref-text")
    ref_text = open(args.ref_text, encoding="utf-8").read().strip() if args.ref_text else None
    speakers = sorted(tts.model.get_supported_speakers() or [])
    options = dict(do_sample=False, subtalker_dosample=False, max_new_tokens=args.max_new_tokens)
    config = tts.model.config.talker_config
    saved = {"eos": np.int64(config.codec_eos_token_id), "vocab": np.int64(config.vocab_size),
             "penalty": np.float32(tts.model.generate_config.get("repetition_penalty", 1.0))}
    for index, text in enumerate(TEXTS):
        variants = ["clone", "xvector"] if model_type == "base" else [model_type]
        for variant in variants:
            for values in calls.values():
                values.clear()
            if variant == "clone":
                tts.generate_voice_clone(text, "English", ref_audio=args.ref_audio, ref_text=ref_text, **options)
            elif variant == "xvector":
                tts.generate_voice_clone(text, "English", ref_audio=args.ref_audio, x_vector_only_mode=True,
                                         **options)
            elif variant == "custom_voice":
                tts.generate_custom_voice(text, speaker=speakers[index % len(speakers)], language="English",
                                          **options)
            else:
                tts.generate_voice_design(text, language="English", instruct=INSTRUCT, **options)
            key = f"{variant}{index}"
            saved[f"{key}_embeds"] = np.concatenate(calls["embeds"]).astype(np.float32)
            saved[f"{key}_positions"] = np.concatenate(calls["positions"], axis=1).astype(np.int64)
            saved[f"{key}_prefill"] = np.int64(calls["embeds"][0].shape[0])
            saved[f"{key}_logits"] = np.stack(calls["logits"]).astype(np.float32)
            saved[f"{key}_hidden"] = np.stack(calls["hidden"]).astype(np.float32)
            saved[f"{key}_codes"] = generated["codes"].astype(np.int64)
            print(f"{key}: prefill {calls['embeds'][0].shape[0]}, {len(generated['codes'])} frames")
    np.savez(args.output, **saved)


if __name__ == "__main__":
    main()
