"""Export the Higgs Audio v2 tokenizer used by OmniVoice to four ONNX graphs and verify them.

The graphs have the same names and signatures as the audio_tokenizer folder of
onnx-community/OmniVoice-Onnx, so NeuralCodecs' HiggsAudioCodec loads either set:

    acoustic_encoder.onnx   waveform_24k float32 [batch, 1, samples]  -> acoustic_features float32 [batch, 256, frames]
    semantic_encoder.onnx   waveform_16k float32 [batch, samples16k]  -> semantic_features float32 [batch, 768, frames]
    quantizer_encoder.onnx  acoustic_features, semantic_features       -> codes int64 [8, batch, frames]
    higgs_decoder.onnx      codes int64 [8, batch, frames]             -> waveform_24k float32 [batch, 1, samples]

The 24 kHz to 16 kHz resample stays outside the graphs. The reference is transformers'
HiggsAudioV2TokenizerModel, which OmniVoice uses. OmniVoice clips reference audio to a
multiple of the 960-sample hop before encoding, and for such lengths the reference applies
no extra acoustic padding, so the acoustic graph has none either.

--verify-only checks an existing folder of graphs, for example the onnx-community one, against
the PyTorch tokenizer: features, codes and decoded audio at several lengths.

Needs transformers 5 (requirements-higgs.txt). Usage:
    python export_higgs_audio_tokenizer.py --checkpoint path/to/OmniVoice/audio_tokenizer \
        --audio speech.wav --output OmniVoice-ONNX/audio_tokenizer
    python export_higgs_audio_tokenizer.py --checkpoint path/to/OmniVoice/audio_tokenizer \
        --audio speech.wav --output path/to/OmniVoice-Onnx/audio_tokenizer --verify-only
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from transformers import HiggsAudioV2TokenizerModel

SAMPLE_RATE = 24_000
SEMANTIC_RATE = 16_000
HOP = 960
SEMANTIC_PAD = 160
OPSET = 17
VERIFY_SECONDS = (1.0, 3.2, 7.04, 12.0)
GRAPHS = ("acoustic_encoder", "semantic_encoder", "quantizer_encoder", "higgs_decoder")


class AcousticEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.acoustic_encoder

    def forward(self, waveform_24k):
        return self.encoder(waveform_24k)


class SemanticEncoder(nn.Module):
    """HuBERT hidden states averaged over layers, downsampled, then the semantic conv stack."""

    def __init__(self, model):
        super().__init__()
        self.hubert = model.semantic_model
        self.encoder = model.encoder_semantic
        self.downsample = model.config.semantic_downsample_factor

    def forward(self, waveform_16k):
        padded = F.pad(waveform_16k, (SEMANTIC_PAD, SEMANTIC_PAD))
        hidden_states = self.hubert(padded, output_hidden_states=True).hidden_states
        features = torch.stack(hidden_states, dim=1).mean(dim=1)
        if self.downsample > 1:
            features = features[:, ::self.downsample, :]
        return self.encoder(features.transpose(1, 2))


class QuantizerEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.fc = model.fc
        self.quantizer = model.quantizer
        self.bandwidth = model.config.target_bandwidths[-1]

    def forward(self, acoustic_features, semantic_features):
        embeddings = torch.cat([acoustic_features, semantic_features], dim=1)
        embeddings = self.fc(embeddings.transpose(1, 2)).transpose(1, 2)
        return self.quantizer.encode(embeddings, self.bandwidth)


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.quantizer = model.quantizer
        self.fc2 = model.fc2
        self.decoder = model.acoustic_decoder

    def forward(self, codes):
        quantized = self.quantizer.decode(codes)
        quantized = self.fc2(quantized.transpose(1, 2)).transpose(1, 2)
        return self.decoder(quantized)


def load_model(checkpoint: Path) -> HiggsAudioV2TokenizerModel:
    model = HiggsAudioV2TokenizerModel.from_pretrained(str(checkpoint), attn_implementation="eager").eval()
    return model


def load_audio(path: Path) -> torch.Tensor:
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    audio = torch.from_numpy(data.mean(axis=1))
    if rate != SAMPLE_RATE:
        audio = torchaudio.functional.resample(audio, rate, SAMPLE_RATE)
    return audio


def clip(audio: torch.Tensor, seconds: float) -> torch.Tensor:
    samples = int(seconds * SAMPLE_RATE)
    samples -= samples % HOP
    return audio[:samples].reshape(1, 1, -1)


def export(model, output: Path, audio: torch.Tensor) -> None:
    output.mkdir(parents=True, exist_ok=True)
    wave = clip(audio, 3.2)
    wave16 = torchaudio.functional.resample(wave[:, 0, :], SAMPLE_RATE, SEMANTIC_RATE)
    acoustic = AcousticEncoder(model).eval()
    semantic = SemanticEncoder(model).eval()
    quantizer = QuantizerEncoder(model).eval()
    decoder = Decoder(model).eval()
    with torch.no_grad():
        a, s = acoustic(wave), semantic(wave16)
        codes = quantizer(a, s)

    jobs = [
        (acoustic, (wave,), ["waveform_24k"], ["acoustic_features"],
         {"waveform_24k": {0: "batch", 2: "samples"}, "acoustic_features": {0: "batch", 2: "frames"}}),
        (semantic, (wave16,), ["waveform_16k"], ["semantic_features"],
         {"waveform_16k": {0: "batch", 1: "samples"}, "semantic_features": {0: "batch", 2: "frames"}}),
        (quantizer, (a, s), ["acoustic_features", "semantic_features"], ["codes"],
         {"acoustic_features": {0: "batch", 2: "frames"}, "semantic_features": {0: "batch", 2: "frames"},
          "codes": {1: "batch", 2: "frames"}}),
        (decoder, (codes,), ["codes"], ["waveform_24k"],
         {"codes": {1: "batch", 2: "frames"}, "waveform_24k": {0: "batch", 2: "samples"}}),
    ]
    for name, (module, args, inputs, outputs, axes) in zip(GRAPHS, jobs):
        path = output / f"{name}.onnx"
        with torch.no_grad():
            torch.onnx.export(module, args, str(path), dynamo=False, opset_version=OPSET,
                              input_names=inputs, output_names=outputs, dynamic_axes=axes)
        print(f"Exported {path} ({path.stat().st_size / 1e6:.0f} MB)")


def sessions(folder: Path, provider: str) -> dict:
    options = ort.SessionOptions()
    options.log_severity_level = 3
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
    return {name: ort.InferenceSession(str(folder / f"{name}.onnx"), options, providers=providers) for name in GRAPHS}


def snr_db(reference: np.ndarray, actual: np.ndarray) -> float:
    noise = np.sum((reference - actual) ** 2)
    return float("inf") if noise == 0 else float(10 * np.log10(np.sum(reference ** 2) / noise))


def verify(model, folder: Path, audio: torch.Tensor, provider: str) -> dict:
    graphs = sessions(folder, provider)
    rows = []
    for seconds in VERIFY_SECONDS:
        wave = clip(audio, seconds)
        wave16 = torchaudio.functional.resample(wave[:, 0, :], SAMPLE_RATE, SEMANTIC_RATE)
        with torch.no_grad():
            ref_codes = model.encode(wave, return_dict=False)  # [batch, 8, frames]
            ref_acoustic = model.acoustic_encoder(wave).numpy()
            ref_semantic = SemanticEncoder(model)(wave16).numpy()
            ref_audio = model.decode(ref_codes, return_dict=False).numpy()
        ref_codes = ref_codes.transpose(0, 1).numpy()  # [8, batch, frames]

        start = time.perf_counter()
        acoustic = graphs["acoustic_encoder"].run(None, {"waveform_24k": wave.numpy()})[0]
        semantic = graphs["semantic_encoder"].run(None, {"waveform_16k": wave16.numpy()})[0]
        frames = min(acoustic.shape[2], semantic.shape[2])
        codes = graphs["quantizer_encoder"].run(None, {"acoustic_features": acoustic[:, :, :frames],
                                                       "semantic_features": semantic[:, :, :frames]})[0]
        encode_ms = (time.perf_counter() - start) * 1000
        start = time.perf_counter()
        decoded = graphs["higgs_decoder"].run(None, {"codes": ref_codes})[0]
        decode_ms = (time.perf_counter() - start) * 1000

        n = min(codes.shape[2], ref_codes.shape[2])
        row = {
            "seconds": seconds,
            "frames": int(ref_codes.shape[2]),
            "onnx_frames": int(codes.shape[2]),
            "acoustic_max_abs": float(np.abs(acoustic[:, :, :n] - ref_acoustic[:, :, :n]).max()),
            "semantic_max_abs": float(np.abs(semantic[:, :, :n] - ref_semantic[:, :, :n]).max()),
            "code_match": float(np.mean(codes[:, :, :n] == ref_codes[:, :, :n])),
            "code_match_first_codebook": float(np.mean(codes[0, :, :n] == ref_codes[0, :, :n])),
            "decode_max_abs": float(np.abs(decoded[..., :ref_audio.shape[-1]] - ref_audio).max())
            if decoded.shape[-1] >= ref_audio.shape[-1] else None,
            "decoded_samples": int(decoded.shape[-1]),
            "reference_samples": int(ref_audio.shape[-1]),
            "decode_snr_db": snr_db(ref_audio[0, 0], decoded[0, 0, :ref_audio.shape[-1]])
            if decoded.shape[-1] >= ref_audio.shape[-1] else None,
            "encode_ms": round(encode_ms, 1),
            "decode_ms": round(decode_ms, 1),
        }
        rows.append(row)
        print(f"{seconds:>5.2f}s frames={row['frames']}/{row['onnx_frames']} "
              f"acoustic={row['acoustic_max_abs']:.1e} semantic={row['semantic_max_abs']:.1e} "
              f"codes={row['code_match']:.2%} (cb0 {row['code_match_first_codebook']:.2%}) "
              f"decode={row['decode_max_abs']} snr={row['decode_snr_db']} "
              f"enc={row['encode_ms']}ms dec={row['decode_ms']}ms")
    return {"folder": str(folder), "provider": provider, "rows": rows}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="Higgs tokenizer folder (config.json, model.safetensors)")
    p.add_argument("--audio", type=Path, required=True, help=f"Speech clip of at least {max(VERIFY_SECONDS)} s")
    p.add_argument("--output", type=Path, required=True, help="Folder for the four graphs")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--report", type=Path, help="Write verification results as JSON")
    args = p.parse_args()

    torch.manual_seed(0)
    model = load_model(args.checkpoint)
    audio = load_audio(args.audio)
    if len(audio) < max(VERIFY_SECONDS) * SAMPLE_RATE:
        raise ValueError(f"The verification clip must be at least {max(VERIFY_SECONDS)} s long.")
    if not args.verify_only:
        export(model, args.output, audio)
    result = verify(model, args.output, audio, args.provider)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2), encoding="utf-8")

    worst = min(r["code_match"] for r in result["rows"])
    snr = min((r["decode_snr_db"] or -1) for r in result["rows"])
    ok = worst >= 0.99 and snr >= 40
    print(f"lowest code match {worst:.2%}, lowest decode SNR {snr:.1f} dB: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
