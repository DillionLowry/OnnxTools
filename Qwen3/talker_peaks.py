"""Record the largest input and output magnitude of every talker and code predictor linear layer.

Runs fp32 PyTorch generation over several prompts, greedy and sampled, and writes
{module name: [input peak, output peak]} for export_talker_fp16.py. Names are relative to
the talker module, for example "code_predictor.model.layers.2.mlp.down_proj".
"""
import argparse
import json

import torch
from qwen_tts import Qwen3TTSModel

TEXTS = [
    "Hello world, this is Qwen 3 speaking. We have a successful generation of output audio.",
    "The quick brown fox jumps over the lazy dog, while seventeen zebras watch quietly from the hill.",
    "Wait! Did you really think that would work? Absolutely not, my friend, not in a million years.",
    "Numbers like 3.14159, 2048, and 1,000,000 are often hard to pronounce correctly.",
]
INSTRUCT = "A calm, warm adult voice speaking clearly at a moderate pace."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ref-audio", help="reference speech for Base models")
    parser.add_argument("--ref-text", help="file with the reference transcript for Base models")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    args = parser.parse_args()

    tts = Qwen3TTSModel.from_pretrained(args.model, dtype=torch.float32, device_map="cuda:0",
                                        attn_implementation="eager")
    peaks = {}

    def record(name):
        def hook(module, inputs, output):
            seen = peaks.setdefault(name, [0.0, 0.0])
            seen[0] = max(seen[0], inputs[0].detach().abs().max().item())
            seen[1] = max(seen[1], output.detach().abs().max().item())
        return hook

    for name, module in tts.model.talker.named_modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_hook(record(name))

    model_type = tts.model.tts_model_type
    if model_type == "base" and not (args.ref_audio and args.ref_text):
        raise SystemExit("Base models need --ref-audio and --ref-text")
    ref_text = open(args.ref_text, encoding="utf-8").read().strip() if args.ref_text else None
    speakers = sorted(tts.model.get_supported_speakers() or [])
    for index, text in enumerate(TEXTS):
        for sample in (False, True):
            options = dict(do_sample=sample, subtalker_dosample=sample, max_new_tokens=args.max_new_tokens)
            if model_type == "base":
                # Alternate full in-context cloning and x-vector-only prompts.
                tts.generate_voice_clone(text, "English", ref_audio=args.ref_audio, ref_text=ref_text,
                                         x_vector_only_mode=sample, **options)
            elif model_type == "custom_voice":
                tts.generate_custom_voice(text, speaker=speakers[index % len(speakers)], language="English",
                                          **options)
            else:
                tts.generate_voice_design(text, language="English", instruct=INSTRUCT, **options)

    with open(args.output, "w") as f:
        json.dump(peaks, f, indent=1)
    top = sorted(peaks.items(), key=lambda kv: -max(kv[1]))[:5]
    print("largest:", ", ".join(f"{name} in={i:.0f} out={o:.0f}" for name, (i, o) in top))


if __name__ == "__main__":
    main()
