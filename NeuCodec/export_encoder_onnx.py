"""Export the complete NeuCodec encoder to ONNX and verify it against the reference encoder.

The exported graph takes the two inputs that NeuCodec computes from 16 kHz audio:

    audio           float32 [batch, 1, samples], padded the way NeuCodec._prepare_audio pads it
    input_features  float32 [batch, frames, 160], from SeamlessM4TFeatureExtractor

and returns:

    fsq_codes       int64 [batch, 1, code_frames]

Feature extraction stays outside the graph because it is Kaldi-style DSP with per-utterance
normalization. The export fails unless codes match the reference at several unseen audio lengths.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
from neucodec import NeuCodec
from neucodec import model as neucodec_model
from neucodec.alias_free_torch import filter as alias_filter
from neucodec.alias_free_torch import resample as alias_resample

SEMANTIC_MODEL_ID = "facebook/w2v-bert-2.0"
SEMANTIC_LAYER = 16
IGNORED_CHECKPOINT_KEYS = ("fc_post_s", "SemanticDecoder")
VERIFY_SECONDS = (1.0, 2.37, 5.0, 11.0)


class ExportFunctional:
    """torch.nn.functional, with 1D replicate padding expressed in shape-preserving operations."""

    def __getattr__(self, name):
        return getattr(F, name)

    @staticmethod
    def pad(x, pad, mode="constant", value=None):
        if mode != "replicate" or len(pad) != 2:
            return F.pad(x, pad, mode=mode, value=value)

        left, right = pad
        parts = [x]
        if left:
            parts.insert(0, x[..., :1].repeat(1, 1, left))
        if right:
            parts.append(x[..., -1:].repeat(1, 1, right))
        return torch.cat(parts, dim=-1)

    # The filter is expanded to the channel count, which is fixed by the architecture. Making it a
    # constant gives the exporter the static kernel shape it requires.
    @staticmethod
    def conv1d(x, weight, *args, **kwargs):
        return F.conv1d(x, torch.from_numpy(weight.detach().cpu().numpy().copy()), *args, **kwargs)

    @staticmethod
    def conv_transpose1d(x, weight, *args, **kwargs):
        return F.conv_transpose1d(x, torch.from_numpy(weight.detach().cpu().numpy().copy()), *args, **kwargs)


@contextmanager
def export_padding():
    modules = (alias_filter, alias_resample)
    originals = [module.F for module in modules]
    for module in modules:
        module.F = ExportFunctional()
    try:
        yield
    finally:
        for module, original in zip(modules, originals):
            module.F = original


class FsqEncoder(nn.Module):
    """ONNX-safe equivalent of ResidualFSQ encoding for NeuCodec's single quantizer."""

    def __init__(self, quantizer):
        super().__init__()
        if len(quantizer.layers) != 1:
            raise ValueError("NeuCodec is expected to use one FSQ quantizer.")

        fsq = quantizer.layers[0]
        self.project_in = quantizer.project_in
        self.eps = 1e-3
        self.register_buffer("levels", fsq._levels.float(), persistent=False)
        self.register_buffer("basis", fsq._basis.float(), persistent=False)

    def bound(self, z):
        half_l = (self.levels - 1) * (1 + self.eps) / 2
        offset = torch.where(self.levels % 2 == 0, torch.tensor(0.5), torch.tensor(0.0))
        shift = torch.atanh(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def forward(self, embeddings):
        # ResidualFSQ bounds its input, then its FSQ layer bounds that residual again.
        z = self.project_in(embeddings)
        quantized = torch.round(self.bound(self.bound(z)))
        half_width = torch.floor(self.levels / 2)
        return ((quantized + half_width) * self.basis).sum(dim=-1).round().long()


class EncoderGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.acoustic = model.CodecEnc
        self.semantic = model.semantic_model
        self.semantic.encoder.layers = self.semantic.encoder.layers[:SEMANTIC_LAYER]
        self.semantic_encoder = model.SemanticEncoder_module
        self.fc_prior = model.fc_prior
        self.fsq = FsqEncoder(model.generator.quantizer)

    def forward(self, audio, input_features):
        acoustic = self.acoustic(audio).transpose(1, 2)
        hidden = self.semantic(input_features, output_hidden_states=True).hidden_states[SEMANTIC_LAYER]
        semantic = self.semantic_encoder(hidden.transpose(1, 2))

        length = torch.min(torch.as_tensor(acoustic.shape[-1]), torch.as_tensor(semantic.shape[-1]))
        combined = torch.cat([semantic[:, :, :length], acoustic[:, :, :length]], dim=1)
        prior = self.fc_prior(combined.transpose(1, 2))
        return self.fsq(prior).unsqueeze(1)


def load_model(checkpoint: Path, semantic_dir: Path) -> NeuCodec:
    semantic_cls = neucodec_model.Wav2Vec2BertModel
    extractor_cls = neucodec_model.AutoFeatureExtractor
    load_semantic = semantic_cls.from_pretrained
    load_extractor = extractor_cls.from_pretrained

    def local(loader):
        def load(model_id, *args, **kwargs):
            if model_id != SEMANTIC_MODEL_ID:
                raise ValueError(f"Unexpected model id: {model_id}")
            return loader(str(semantic_dir), *args, **kwargs)
        return load

    semantic_cls.from_pretrained = local(load_semantic)
    extractor_cls.from_pretrained = local(load_extractor)
    try:
        model = NeuCodec(24_000, 480)
    finally:
        semantic_cls.from_pretrained = load_semantic
        extractor_cls.from_pretrained = load_extractor

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not any(i in k for i in IGNORED_CHECKPOINT_KEYS)}
    result = model.load_state_dict(state, strict=False)

    missing = [k for k in result.missing_keys if not k.startswith("semantic_model.")]
    # The published checkpoint carries stale weight-norm keys for the decoder backbone, which encoding never uses.
    unexpected = [k for k in result.unexpected_keys if not k.startswith("generator.backbone.")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. Missing: {missing[:5]} Unexpected: {unexpected[:5]}")
    return model.eval()


def load_audio(path: Path) -> torch.Tensor:
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = torch.from_numpy(samples.mean(axis=1))
    return T.Resample(rate, 16_000)(mono) if rate != 16_000 else mono


def prepare(model: NeuCodec, clip: torch.Tensor):
    audio = model._prepare_audio(clip[None, None, :])
    features = model.feature_extractor(audio[0].cpu(), sampling_rate=16_000, return_tensors="pt").input_features
    return audio, features


@torch.inference_mode()
def verify(model: NeuCodec, graph: EncoderGraph, onnx_path: Path, source: torch.Tensor) -> None:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for seconds in VERIFY_SECONDS:
        clip = source[: int(seconds * 16_000)]
        expected = model.encode_code(clip[None, None, :]).numpy()
        audio, features = prepare(model, clip)
        wrapped = graph(audio, features).numpy()
        actual = session.run(["fsq_codes"], {"audio": audio.numpy(), "input_features": features.numpy()})[0]

        if wrapped.shape != expected.shape or actual.shape != expected.shape:
            raise RuntimeError(f"{seconds}s shape mismatch: {expected.shape}, {wrapped.shape}, {actual.shape}")

        wrapper_match = float(np.mean(wrapped == expected))
        onnx_match = float(np.mean(actual == expected))
        print(f"{seconds:>5.2f}s frames={expected.shape[-1]:4} wrapper={wrapper_match:.2%} onnx={onnx_match:.2%}")
        if wrapper_match < 1.0 or onnx_match < 0.999:
            raise RuntimeError(f"Encoder output differs from the reference at {seconds}s.")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="pytorch_model.bin from neuphonic/neucodec")
    parser.add_argument("--semantic-model", type=Path, required=True,
                        help="Local download of facebook/w2v-bert-2.0")
    parser.add_argument("--audio", type=Path, required=True, help="Speech clip used for verification")
    parser.add_argument("--output", type=Path, required=True, help="Path of the exported model.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify-only", action="store_true", help="Check an existing --output graph without exporting")
    args = parser.parse_args()

    source = load_audio(args.audio)
    required = int(max(VERIFY_SECONDS) * 16_000)
    if len(source) < required:
        raise ValueError(f"Verification audio must be at least {max(VERIFY_SECONDS)} seconds long.")

    # The graph truncates the semantic model, so the reference encoder needs its own instance.
    reference = load_model(args.checkpoint, args.semantic_model)
    graph = EncoderGraph(load_model(args.checkpoint, args.semantic_model)).eval()

    if args.verify_only:
        verify(reference, graph, args.output, source)
        return

    audio, features = prepare(reference, source[:3 * 16_000])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with export_padding():
        torch.onnx.export(
            graph,
            (audio, features),
            str(args.output),
            dynamo=False,
            opset_version=args.opset,
            input_names=["audio", "input_features"],
            output_names=["fsq_codes"],
            dynamic_axes={
                "audio": {0: "batch_size", 2: "samples"},
                "input_features": {0: "batch_size", 1: "frames"},
                "fsq_codes": {0: "batch_size", 2: "code_frames"},
            },
        )
    print(f"Exported {args.output}")
    verify(reference, graph, args.output, source)


if __name__ == "__main__":
    main()
