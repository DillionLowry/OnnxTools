"""Transcribe WAV files with Whisper and report word error rate against a reference text.

Used to compare TTS exports by intelligibility, for example the same prompt over several
seeds from an old and a new export.

Usage:
    python asr_check.py --text "Expected sentence." out/old_*.wav out/new_*.wav
"""

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf


def normalize(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def wer(ref: str, hyp: str) -> float:
    r, h = normalize(ref), normalize(hyp)
    d = np.arange(len(h) + 1)
    for i, rw in enumerate(r, 1):
        prev, d[0] = d.copy(), i
        for j, hw in enumerate(h, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (rw != hw))
    return float(d[len(h)]) / max(1, len(r))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="WAV files or glob patterns")
    p.add_argument("--text", required=True, help="Reference text")
    p.add_argument("--model", default="openai/whisper-large-v3", help="Local folder or Hugging Face repo id")
    p.add_argument("--report", help="Write per-file results as JSON")
    args = p.parse_args()

    import torch
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=args.model, torch_dtype=torch.float16, device="cuda")

    files = sorted({f for pattern in args.files for f in glob.glob(pattern)})
    rows = []
    for f in files:
        audio, sr = sf.read(f, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(sr, 16000)
            audio, sr = resample_poly(audio, 16000 // g, sr // g).astype(np.float32), 16000
        text = asr({"raw": audio, "sampling_rate": sr}, generate_kwargs={"language": "en"})["text"].strip()
        rows.append({"file": f, "seconds": round(len(audio) / sr, 2), "wer": round(wer(args.text, text), 3), "text": text})
        print(f"{Path(f).name}: {rows[-1]['seconds']} s, WER {rows[-1]['wer']}: {text}")
    if args.report:
        Path(args.report).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
