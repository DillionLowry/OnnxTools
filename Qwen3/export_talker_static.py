"""Export talker_static.onnx, a talker with a fixed-capacity KV cache, into a mixed-precision export.

talker_cache.onnx concatenates its KV cache every step, so its input shapes change and it cannot
replay a CUDA graph. talker_static.onnx uses the onnxruntime GroupQueryAttention operator with
past and present KV sharing one buffer per layer: the caller allocates [1, KV, capacity, D] fp16
buffers once and binds each as both past input and present output. The operator writes the new
keys and values in place and attends over the first seqlens_k + 1 positions. With the shapes of a
decode step fixed, the C# backend replays one captured CUDA graph per step.

Inputs: inputs_embeds [B,S,H] fp32, seqlens_k [B] int32 holding each row's total length after this
call minus one, total_sequence_length (scalar int32, host memory) holding the buffer capacity, and
the past_key_values.{i}.key/value buffers [B,KV,capacity,D]. Outputs: logits [B,S,V],
hidden_states [B,S,H] and present.{i}.key/value. This script exports batch 1. export_qwen3.py
exports a dynamic batch, which the C# backend runs with one decode step per batch: each row is
prefilled alone into its slice of the buffers, and decode steps (S = 1) run all rows at their own
positions.

Positions equal cache indices, which is how the C# backend and qwen_tts generation fill all three
M-RoPE rows, so rotary embeddings use one position per token and run inside the operator from
fp16 cos and sin tables. Weights are converted as in export_talker_fp16.py, with the same peaks
file and margin, and layers keep fp16 activations between fp32 residual adds (decoder_layer.py).
The final norm and hidden_states output stay fp32. This script writes the fp16 graph for a
mixed-precision CUDA folder. export_qwen3.py uses TalkerStatic for the fp32 CPU variants too.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from qwen_tts.core.models import modeling_qwen3_tts as modeling
from torch.export import Dim

from export_talker_fp16 import check_io, convert, export, fuse, rms_norm_forward
from decoder_layer import layer_forward, prepare

NAME = "talker_static"


class TalkerStatic(nn.Module):
    def __init__(self, talker, positions, dtype=torch.float16):
        super().__init__()
        self.dtype = dtype
        model = talker.model
        self.layers = model.layers
        self.norm = model.norm
        self.codec_head = talker.codec_head
        config = talker.config
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        rotary = model.rotary_emb
        if rotary.rope_type != "default":
            raise SystemExit(f"rope type {rotary.rope_type} is not supported")
        angles = torch.outer(torch.arange(positions, dtype=torch.float64), rotary.inv_freq.to(torch.float64))
        self.register_buffer("cos", (torch.cos(angles) * rotary.attention_scaling).to(dtype))
        self.register_buffer("sin", (torch.sin(angles) * rotary.attention_scaling).to(dtype))

    def attention(self, scaling, query, key, value, past_key, past_value, seqlens_k, total_length):
        """GroupQueryAttention of fp16 query, key and value, writing them into the shared KV buffers."""
        batch, length = query.shape[0], query.shape[1]
        return torch.onnx.ops.symbolic_multi_out(
            "com.microsoft::GroupQueryAttention",
            [query, key, value, past_key, past_value, seqlens_k, total_length, self.cos, self.sin],
            {"num_heads": self.heads, "kv_num_heads": self.kv_heads, "do_rotary": 1, "rotary_interleaved": 0,
             "scale": scaling},
            dtypes=[self.dtype] * 3,
            shapes=[[batch, length, self.heads * self.head_dim], past_key.shape, past_value.shape],
            version=1)

    def forward(self, inputs_embeds, seqlens_k, total_sequence_length, past):
        hidden = inputs_embeds
        presents = []
        for layer, (past_key, past_value) in zip(self.layers, past):
            attend = lambda q, k, v: self.attention(layer.self_attn.scaling, q, k, v, past_key, past_value,
                                                    seqlens_k, total_sequence_length)
            hidden, present = layer_forward(layer, hidden, self.heads, self.kv_heads, self.head_dim, attend, self.dtype)
            presents += present
        hidden = self.norm(hidden)
        return (self.codec_head(hidden), hidden, *presents)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="PyTorch Qwen3-TTS checkpoint directory")
    parser.add_argument("--peaks", required=True, help="JSON written by talker_peaks.py for this checkpoint")
    parser.add_argument("--export", required=True, help="mixed-precision export directory to add talker_static to")
    parser.add_argument("--margin", type=float, default=16.0)
    parser.add_argument("--positions", type=int, default=32768, help="largest KV capacity the rotary tables cover")
    args = parser.parse_args()
    directory = Path(args.export)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if "mixed_precision" not in manifest:
        raise SystemExit(f"{directory} is not a mixed-precision export from export_talker_fp16.py")
    if any(directory.glob(f"{NAME}.onnx*")) or NAME in manifest["sub_models"]:
        raise SystemExit(f"Refusing to overwrite {NAME} in {directory}")

    model = modeling.Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager").eval()
    talker = model.talker
    config = talker.config
    if config.sliding_window is not None or config.attention_bias:
        raise SystemExit("Sliding-window attention and attention biases are not supported")
    for layer in talker.model.layers:
        if not all(hasattr(layer, n) for n in ("input_layernorm", "post_attention_layernorm", "self_attn", "mlp")):
            raise SystemExit("Unexpected talker layer structure")
    modeling.Qwen3TTSRMSNorm.forward = rms_norm_forward
    kept = convert(talker, json.loads(Path(args.peaks).read_text()), args.margin)
    if kept != manifest["mixed_precision"]["fp32_linear_layers"]:
        raise SystemExit(f"fp32 layers {kept} differ from the export's; use the same peaks file and margin")
    fuse(talker)
    prepare(talker.model, torch.float16)

    wrapper = TalkerStatic(talker, args.positions).eval()
    layers, kv_heads, head_dim = config.num_hidden_layers, wrapper.kv_heads, wrapper.head_dim
    past = [[torch.zeros(1, kv_heads, 64, head_dim, dtype=torch.float16) for _ in range(2)] for _ in range(layers)]
    example = (torch.randn(1, 8, config.hidden_size), torch.tensor([7], dtype=torch.int32),
               torch.tensor(64, dtype=torch.int32), past)
    length, capacity = Dim("length", min=1, max=8192), Dim("capacity", min=2, max=args.positions)
    inputs = ["inputs_embeds", "seqlens_k", "total_sequence_length",
              *[f"past_key_values.{i}.{kind}" for i in range(layers) for kind in ("key", "value")]]
    outputs = ["logits", "hidden_states", *[f"present.{i}.{kind}" for i in range(layers) for kind in ("key", "value")]]

    temp = directory / f"{NAME}.tmp"
    temp.mkdir(exist_ok=True)
    try:
        export(wrapper, example, (inputs, outputs),
               ({1: length}, None, None, [[{2: capacity}, {2: capacity}] for _ in range(layers)]),
               temp / f"{NAME}.onnx")
        check_io(temp / f"{NAME}.onnx", inputs, outputs)
        for file in temp.iterdir():
            shutil.move(str(file), directory / file.name)
    finally:
        shutil.rmtree(temp, ignore_errors=True)

    manifest["sub_models"][NAME] = {"filename": f"{NAME}.onnx"}
    manifest["sub_models"] = dict(sorted(manifest["sub_models"].items()))
    manifest["mixed_precision"]["sub_models"] = sorted({*manifest["mixed_precision"]["sub_models"], NAME})
    manifest["mixed_precision"]["talker_static_positions"] = args.positions
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"added {NAME} to {directory}")


if __name__ == "__main__":
    main()
