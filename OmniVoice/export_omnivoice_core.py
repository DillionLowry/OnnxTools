"""Export the OmniVoice backbone as one bidirectional ONNX graph.

The Prince-1 ModelBuilder export uses GroupQueryAttention, which always applies a
causal mask. OmniVoice is an iterative-unmasking model and needs full bidirectional
attention controlled by a 4D block mask, so this script exports directly from the
checkpoint weights without importing the checkpoint's Python code.

Graph signature:
    input_ids       int64  (batch, 8, seq)
    audio_mask      bool   (batch, seq)
    attention_mask  bool   (batch, 1, seq, seq), True = attend
    logits          float  (batch, 8, seq, 1025)

--dtype fp16 exports fp16 weights and activations on CUDA and keeps float32 logits, so both
variants have the same signature. fp16 is verified on the CUDA provider against the fp32
PyTorch model by top-1 agreement instead of absolute error.

Usage:
    python export_omnivoice_core.py --checkpoint path/to/OmniVoice --output OmniVoice-ONNX
    python export_omnivoice_core.py --checkpoint path/to/OmniVoice --output OmniVoice-ONNX/fp16 --dtype fp16
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3Model

OPSET = 18
GRAPH_NAME = "omnivoice_core.onnx"


class OmniVoiceCore(nn.Module):
    """Matches OmniVoice.forward for inference, with an explicit 4D attention mask."""

    def __init__(self, config: dict):
        super().__init__()
        llm = config["llm_config"]
        rope_theta = llm["rope_parameters"]["rope_theta"]
        qwen_config = Qwen3Config(
            vocab_size=llm["vocab_size"],
            hidden_size=llm["hidden_size"],
            intermediate_size=llm["intermediate_size"],
            num_hidden_layers=llm["num_hidden_layers"],
            num_attention_heads=llm["num_attention_heads"],
            num_key_value_heads=llm["num_key_value_heads"],
            head_dim=llm["head_dim"],
            hidden_act=llm["hidden_act"],
            max_position_embeddings=llm["max_position_embeddings"],
            rms_norm_eps=llm["rms_norm_eps"],
            attention_bias=llm["attention_bias"],
            attention_dropout=0.0,
            rope_theta=rope_theta,
            use_cache=False,
            attn_implementation="sdpa",
        )
        self.num_codebooks = config["num_audio_codebook"]
        self.audio_vocab_size = config["audio_vocab_size"]
        self.llm = Qwen3Model(qwen_config)
        total = self.num_codebooks * self.audio_vocab_size
        self.audio_embeddings = nn.Embedding(total, llm["hidden_size"])
        self.audio_heads = nn.Linear(llm["hidden_size"], total, bias=False)
        self.register_buffer("codebook_layer_offsets", torch.zeros(self.num_codebooks, dtype=torch.long))

    def forward(self, input_ids, audio_mask, attention_mask):
        text_embeds = self.llm.embed_tokens(input_ids[:, 0, :])
        shifted = input_ids * audio_mask.unsqueeze(1).long() + self.codebook_layer_offsets.view(1, -1, 1)
        audio_embeds = self.audio_embeddings(shifted).sum(dim=1)
        inputs_embeds = torch.where(audio_mask.unsqueeze(-1), audio_embeds, text_embeds)
        batch, seq, _ = inputs_embeds.shape
        position_ids = torch.arange(seq, device=inputs_embeds.device).unsqueeze(0).expand(batch, -1)
        hidden = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        logits = self.audio_heads(hidden)
        return logits.view(batch, seq, self.num_codebooks, self.audio_vocab_size).permute(0, 2, 1, 3)


class Float32Logits(nn.Module):
    """Runs the core in its own dtype and returns float32 logits."""

    def __init__(self, core: OmniVoiceCore):
        super().__init__()
        self.core = core

    def forward(self, input_ids, audio_mask, attention_mask):
        return self.core(input_ids, audio_mask, attention_mask).float()


def load_core(checkpoint: Path) -> OmniVoiceCore:
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    model = OmniVoiceCore(config)
    state = load_file(str(checkpoint / "model.safetensors"))
    result = model.load_state_dict(state, strict=False)
    unexpected = list(result.unexpected_keys)
    missing = [key for key in result.missing_keys if not key.endswith("rotary_emb.inv_freq")]
    if unexpected or missing:
        raise RuntimeError(f"Checkpoint mismatch. Missing: {missing[:8]} Unexpected: {unexpected[:8]}")

    rotary = model.llm.rotary_emb
    expected = 1.0 / (1_000_000 ** (torch.arange(0, 128, 2).float() / 128))
    if not torch.allclose(rotary.inv_freq.float().cpu(), expected, rtol=1e-4):
        raise RuntimeError("Rotary embedding did not pick up rope_theta=1000000 from the config.")
    return model.eval()


def sample_inputs(batch: int, seq: int, seed: int, block_second_row: bool = False):
    generator = torch.Generator().manual_seed(seed)
    text_len = max(1, seq // 3)
    input_ids = torch.randint(0, 1024, (batch, 8, seq), generator=generator)
    input_ids[:, :, :text_len] = torch.randint(0, 151676, (batch, 1, text_len), generator=generator)
    audio_mask = torch.zeros(batch, seq, dtype=torch.bool)
    audio_mask[:, text_len:] = True
    attention_mask = torch.ones(batch, 1, seq, seq, dtype=torch.bool)
    if block_second_row and batch > 1:
        keep = max(2, seq // 2)
        attention_mask[1] = False
        attention_mask[1, :, :keep, :keep] = True
        diagonal = torch.arange(keep, seq)
        attention_mask[1, :, diagonal, diagonal] = True
    return input_ids, audio_mask, attention_mask


def to_feed(inputs):
    return {
        "input_ids": inputs[0].numpy(),
        "audio_mask": inputs[1].numpy(),
        "attention_mask": inputs[2].numpy(),
    }


def verify(model: OmniVoiceCore, graph: Path, fp16: OmniVoiceCore | None = None) -> None:
    """Checks parity with the fp32 PyTorch core, bidirectional attention and block isolation.

    For an fp16 graph, pass the PyTorch core in fp16 on CUDA. The graph passes when its error
    against fp32 stays within twice that of PyTorch fp16, and its top-1 agreement within 2 points.
    """
    options = ort.SessionOptions()
    options.log_severity_level = 3
    providers = ["CUDAExecutionProvider"] if fp16 else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(graph), options, providers=providers)

    for batch, seq, blocked in ((1, 12, False), (1, 57, False), (2, 40, True), (2, 96, True)):
        inputs = sample_inputs(batch, seq, seed=seq, block_second_row=blocked)
        with torch.no_grad():
            expected = model(*inputs).numpy()
        actual = session.run(["logits"], to_feed(inputs))[0]
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise RuntimeError(f"Bad output for batch={batch} seq={seq}: {actual.shape}")
        max_error = float(np.abs(actual - expected).max())
        top1 = float(np.mean(actual.argmax(-1) == expected.argmax(-1)))
        line = f"parity batch={batch} seq={seq} blocked={blocked}: max_abs_error={max_error:.2e} top1={top1:.2%}"
        if fp16 is None:
            print(line)
            if max_error > 1e-2:
                raise RuntimeError(f"ONNX output differs from PyTorch: {max_error}")
            continue
        with torch.no_grad():
            half = fp16(*(t.cuda() for t in inputs)).float().cpu().numpy()
        base_error = float(np.abs(half - expected).max())
        base_top1 = float(np.mean(half.argmax(-1) == expected.argmax(-1)))
        print(f"{line} (PyTorch fp16: {base_error:.2e}, {base_top1:.2%})")
        if max_error > 2 * base_error or top1 < base_top1 - 0.02:
            raise RuntimeError(f"fp16 graph drifts more than PyTorch fp16: {max_error} against {base_error}")

    inputs = sample_inputs(1, 24, seed=7)
    reference = session.run(["logits"], to_feed(inputs))[0]
    edited_ids = inputs[0].clone()
    edited_ids[:, :, -1] = (edited_ids[:, :, -1] + 17) % 1024
    edited = session.run(["logits"], to_feed((edited_ids, inputs[1], inputs[2])))[0]
    changed = np.abs(edited - reference).max(axis=(1, 3))[0] > 1e-3
    earlier = int(changed[:-1].sum())
    print(f"bidirectional: editing the last position changed {earlier}/23 earlier positions")
    if earlier == 0:
        raise RuntimeError("Exported graph is still causal.")

    inputs = sample_inputs(2, 30, seed=11, block_second_row=True)
    reference = session.run(["logits"], to_feed(inputs))[0]
    edited_ids = inputs[0].clone()
    edited_ids[1, :, -1] = (edited_ids[1, :, -1] + 17) % 1024
    edited = session.run(["logits"], to_feed((edited_ids, inputs[1], inputs[2])))[0]
    leaked = float(np.abs(edited[1, :, :15] - reference[1, :, :15]).max())
    print(f"block mask: change outside the attended block={leaked:.2e}")
    if leaked > 1e-3:
        raise RuntimeError("The 4D attention mask is not isolating blocks.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    args = parser.parse_args()
    fp16 = args.dtype == "fp16"

    graph = args.output / GRAPH_NAME
    model = load_core(args.checkpoint)
    if not args.verify_only:
        if graph.exists():
            raise FileExistsError(f"{graph} already exists. Choose a new output folder.")
        args.output.mkdir(parents=True, exist_ok=True)
        inputs = sample_inputs(2, 32, seed=0, block_second_row=True)
        exported = model
        if fp16:
            # A separate copy keeps the fp32 model as the verification reference.
            exported = Float32Logits(load_core(args.checkpoint).half().cuda()).eval()
            inputs = tuple(t.cuda() for t in inputs)
        raw_dir = Path(tempfile.mkdtemp(prefix="_raw_export_", dir=args.output))
        raw_graph = raw_dir / GRAPH_NAME
        with torch.no_grad():
            torch.onnx.export(
                exported,
                inputs,
                str(raw_graph),
                dynamo=False,
                opset_version=OPSET,
                do_constant_folding=True,
                input_names=["input_ids", "audio_mask", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={
                    "input_ids": {0: "batch", 2: "seq"},
                    "audio_mask": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 2: "seq", 3: "seq"},
                    "logits": {0: "batch", 2: "seq"},
                },
            )
        onnx.save_model(
            onnx.load(str(raw_graph)),
            str(graph),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=GRAPH_NAME + ".data",
            size_threshold=1024,
        )
        shutil.rmtree(raw_dir)
        print(f"exported {graph}")
        del exported
    half = load_core(args.checkpoint).half().cuda().eval() if fp16 else None
    verify(model, graph, half)
    print("verification passed")


if __name__ == "__main__":
    main()
