"""Write the prompt files used by validate_genai_llm.py for Maya1, Orpheus and NeuTTS.

Maya1 and Orpheus get a JSON list of token ids (their prompts mix special ids with text).
NeuTTS gets the prompt text with phonemes and the `dave` reference codes.

Usage:
    python make_prompts.py --maya1-model maya-research/maya1 --orpheus-model canopylabs/orpheus-3b-0.1-ft --out prompts
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NEUTTS_SAMPLES = HERE.parent / "NeuTTS" / "samples"


def maya1_prompt(model: str, description: str, text: str) -> list[int]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    text_ids = tok(f'<description="{description}"> {text}', add_special_tokens=False)["input_ids"]
    # BOS SOH BOS text EOT EOH SOA CODE_START, as in the upstream maya1 example.
    return [128000, 128259, 128000, *text_ids, 128009, 128260, 128261, 128257]


def orpheus_prompt(model: str, voice: str, text: str) -> list[int]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    text_ids = tok(f"{voice}: {text}", add_special_tokens=False)["input_ids"]
    # SOH BOS "voice: text" EOT EOH SOA SOS, as built by NeuralCodecs Orpheus.FormatPrompt.
    return [128259, 128000, *text_ids, 128009, 128260, 128261, 128257]


def neutts_prompt(sample: str, text: str) -> str:
    if sys.platform == "win32" and not os.environ.get("PHONEMIZER_ESPEAK_LIBRARY"):
        dll = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "eSpeak NG" / "libespeak-ng.dll"
        if dll.exists():
            os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = str(dll)
    from phonemizer.backend import EspeakBackend
    ph = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)

    def phones(t: str) -> str:
        return " ".join(ph.phonemize([t])[0].split())

    ref_text = (NEUTTS_SAMPLES / f"{sample}.txt").read_text(encoding="utf-8").strip()
    codes = np.load(NEUTTS_SAMPLES / f"{sample}.npy").reshape(-1)
    code_str = "".join(f"<|speech_{int(c)}|>" for c in codes)
    return (f"user: Convert the text to speech:<|TEXT_PROMPT_START|>{phones(ref_text)} {phones(text)}"
            f"<|TEXT_PROMPT_END|>\nassistant:<|SPEECH_GENERATION_START|>{code_str}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--maya1-model", default="maya-research/maya1")
    p.add_argument("--orpheus-model", default="canopylabs/orpheus-3b-0.1-ft")
    p.add_argument("--out", default=str(HERE / "prompts"))
    p.add_argument("--text", default="The quick brown fox jumps over the lazy dog, then naps in the warm afternoon sun.")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = maya1_prompt(args.maya1_model, "Young female voice with friendly tone", args.text)
    (out / "maya1.json").write_text(json.dumps(ids), encoding="utf-8")
    (out / "orpheus_tara.json").write_text(json.dumps(orpheus_prompt(args.orpheus_model, "tara", args.text)), encoding="utf-8")
    (out / "neutts_dave.txt").write_text(neutts_prompt("dave", args.text), encoding="utf-8")
    print(f"maya1: {len(ids)} ids, neutts prompt written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
