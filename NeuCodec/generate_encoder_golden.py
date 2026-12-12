"""Write NeuCodec encoder golden references from the official PyTorch implementation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from export_encoder_onnx import load_audio, load_model, prepare

CLIP_SECONDS = (2.0, 3.37)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="pytorch_model.bin from neuphonic/neucodec")
    parser.add_argument("--semantic-model", type=Path, required=True,
                        help="Local download of facebook/w2v-bert-2.0")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Folder for the reference files and manifest")
    args = parser.parse_args()

    model = load_model(args.checkpoint, args.semantic_model)
    source = load_audio(args.audio)
    args.output.mkdir(parents=True, exist_ok=True)

    cases = []
    for index, seconds in enumerate(CLIP_SECONDS):
        clip = source[: int(seconds * 16_000)]
        _, features = prepare(model, clip)
        codes = model.encode_code(clip[None, None, :])

        name = f"case{index}"
        clip.numpy().astype(np.float32).tofile(args.output / f"{name}_input.f32")
        features[0].numpy().astype(np.float32).tofile(args.output / f"{name}_features.f32")
        codes.numpy().astype(np.int64).tofile(args.output / f"{name}_codes.i64")
        cases.append({
            "name": name,
            "input": f"{name}_input.f32",
            "features": f"{name}_features.f32",
            "feature_shape": list(features[0].shape),
            "codes": f"{name}_codes.i64",
            "code_shape": list(codes.shape),
        })
        print(f"{name}: samples={len(clip)} features={list(features[0].shape)} codes={list(codes.shape)}")

    manifest = {"source": "neucodec 0.0.6 encode_code on CPU", "sample_rate": 16_000, "cases": cases}
    (args.output / "encoder_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
