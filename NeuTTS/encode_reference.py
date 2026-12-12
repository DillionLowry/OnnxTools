#!/usr/bin/env python3
"""
Encode a reference clip into NeuCodec codes for NeuTTS voice cloning.

Requirements:
    pip install neucodec librosa numpy

If importing neucodec fails with "No module named 'torchao.dtypes.nf4tensor'",
install a torchao release that matches your torch (torchao 0.17.0 works with torch 2.15).

This uses the PyTorch NeuCodec encoder (neuphonic/neucodec), the same as the
reference implementation. Use a clean 3-15 s mono clip of one speaker, and keep
its exact transcript: NeuTTS needs both.

Example:
    python encode_reference.py --ref-audio my_voice.wav --output samples/my_voice.npy
"""

import argparse
import json

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Encode reference audio to NeuCodec codes")
    parser.add_argument("--ref-audio", required=True, help="Reference audio file (any format librosa reads)")
    parser.add_argument("--output", required=True, help="Output file: .npy, or .json for a plain array")
    parser.add_argument("--device", default="cpu", help="Torch device for the encoder (cpu or cuda)")
    args = parser.parse_args()

    import librosa
    import torch
    from neucodec import NeuCodec

    codec = NeuCodec.from_pretrained("neuphonic/neucodec")
    codec.eval().to(args.device)

    # The NeuCodec encoder takes 16 kHz mono audio shaped [batch, 1, samples].
    wav, _ = librosa.load(args.ref_audio, sr=16000, mono=True)
    wav_tensor = torch.from_numpy(wav).float().unsqueeze(0).unsqueeze(0).to(args.device)
    with torch.no_grad():
        codes = codec.encode_code(audio_or_path=wav_tensor).squeeze(0).squeeze(0)

    codes = codes.cpu().numpy().astype(np.int32)
    if args.output.endswith(".json"):
        # A plain JSON array, as read by NeuralCodecs (NeuTTS.LoadReferenceCodes).
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(codes.tolist(), f)
    else:
        np.save(args.output, codes)
    print(f"{codes.shape[0]} codes ({codes.shape[0] / 50:.2f} s) saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
