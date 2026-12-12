"""Export code_frame.onnx, which produces one full code frame per call, into a mixed-precision export.

The onnx-community code_predictor has no KV cache and returns the logits of all 15 groups, so the
host calls it 15 times per frame and samples each code. code_frame runs the 15 predictor steps in
one graph with a KV cache and samples each code inside the graph. It also returns the next talker
input embedding, so the residual embedding graph is not needed during generation.

The sampler follows SamplingUtils.SampleNextToken in the C# library: logits scaled by
1/temperature, top-k keeping ties at the k-th value, top-p keeping the token that crosses the
threshold, then the first token whose cumulative probability reaches uniform * total. Without
do_sample it takes the first maximum. The host draws the 15 uniforms, so seeds stay on the host.

Attention uses the onnxruntime GroupQueryAttention operator, which also applies the rotary
embeddings. It needs fewer kernels than the transformers attention, which matters because the
graph is bound by kernel count. This script writes the fp16 graph for a mixed-precision folder:
weights are converted the same way as export_talker_fp16.py, with the same peaks file and margin,
and layers keep fp16 activations between fp32 residual adds (decoder_layer.py). This script fixes
the batch at 1. export_qwen3.py exports CodeFrame with a dynamic batch, in fp16 and fp32. For one
batch size every shape is fixed, so the backend can replay the graph as a CUDA graph.
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn
from qwen_tts.core.models import modeling_qwen3_tts as modeling

from export_talker_fp16 import check_io, convert, export, fuse, rms_norm_forward
from decoder_layer import layer_forward, norm, prepare, product

INPUTS = ["talker_hidden", "first_code", "text_embed", "do_sample", "temperature", "top_k", "top_p", "uniforms"]
OUTPUTS = ["codes", "next_embeds"]


def cumulative_sum(x, block=32):
    """cumsum over the last axis of [B,V] in blocks.

    onnxruntime's CUDA CumSum sums the whole prefix for every element, which takes about 33 us for
    2048 values. Summing blocks of 32 and then adding the preceding blocks' totals takes a few
    small kernels instead.
    """
    batch, vocabulary = x.shape[0], x.shape[-1]
    if vocabulary % block:
        return x.cumsum(-1)
    blocks = x.view(batch, vocabulary // block, block).cumsum(-1)
    totals = blocks[..., -1]
    offsets = totals.cumsum(-1) - totals
    return (blocks + offsets.unsqueeze(-1)).view(batch, vocabulary)


def count(mask):
    """Number of true values over the last axis. A float sum is faster than an int64 sum on CUDA."""
    return mask.to(torch.float32).sum(-1, keepdim=True).to(torch.int64)


def sample(logits, do_sample, temperature, top_k, top_p, uniform):
    """Tokens [B] from logits [B,V], with settings [B] and uniform [B,1] for each row.

    Matches SamplingUtils.SampleNextToken without penalties.
    """
    vocabulary = logits.shape[-1]
    temperature, top_k, top_p = temperature.view(-1, 1), top_k.view(-1, 1), top_p.view(-1, 1)
    scale = 1.0 / torch.where(temperature > 0, temperature, torch.ones_like(temperature))
    scaled = logits * scale
    greedy = scaled.argmax(-1)
    negative = torch.full_like(scaled, float("-inf"))

    # One descending sort serves both filters. Softmax keeps the order, so the sorted top-k
    # logits give the sorted probabilities for top-p.
    ordered = torch.sort(scaled, dim=-1, descending=True).values
    kth = ordered.gather(-1, top_k.clamp(1, vocabulary) - 1)
    use_k = (top_k > 0) & (top_k < vocabulary)
    threshold = torch.where(use_k, kth, torch.full_like(kth, float("-inf")))
    ordered = torch.where(ordered >= threshold, ordered, negative)

    # The kept prefix ends at the first sorted position whose cumulative probability reaches
    # top_p. Comparing logits rather than recomputed probabilities keeps the boundary exact.
    cumulative = cumulative_sum(torch.softmax(ordered, dim=-1))
    cutoff = count(cumulative < top_p).clamp(max=vocabulary - 1)
    keep = (scaled >= threshold) & ((scaled >= ordered.gather(-1, cutoff)) | (top_p >= 1))

    cumulative = cumulative_sum(torch.softmax(torch.where(keep, scaled, negative), dim=-1))
    target = uniform * cumulative[:, -1:]
    choice = count(cumulative < target).view(-1).clamp(max=vocabulary - 1)
    return torch.where(do_sample, choice, greedy)


class CodeFrame(nn.Module):
    """talker_hidden [B,H], first_code [B,1], text_embed [B,H], the sampling settings do_sample,
    temperature, top_k and top_p [B] and uniforms [B,G-1] to codes [B,G] and next_embeds [B,1,H].

    Each row is one sequence with its own sampling settings. next_embeds is the sum of the codes'
    embeddings plus text_embed, which is the trailing text hidden state for this step or the TTS
    pad embedding.
    """

    def __init__(self, talker, dtype=torch.float16):
        super().__init__()
        self.dtype = dtype
        self.codec_embedding = talker.model.codec_embedding
        self.predictor = talker.code_predictor
        config = self.predictor.config
        self.groups = config.num_code_groups
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        rotary = self.predictor.model.rotary_emb
        if rotary.rope_type != "default":
            raise SystemExit(f"rope type {rotary.rope_type} is not supported")
        # Positions 0 to groups: the talker hidden state, the first code and the residual codes.
        angles = torch.outer(torch.arange(self.groups + 1, dtype=torch.float64), rotary.inv_freq.to(torch.float64))
        self.register_buffer("cos", (torch.cos(angles) * rotary.attention_scaling).to(dtype))
        self.register_buffer("sin", (torch.sin(angles) * rotary.attention_scaling).to(dtype))

    def attention(self, scaling, query, key, value, past_key, past_value, total):
        """GroupQueryAttention of fp16 query, key and value, which end at position total - 1 in
        every row, over the cached positions."""
        batch, length = query.shape[0], query.shape[1]
        seqlens = torch.full((batch,), total - 1, dtype=torch.int32)
        return torch.onnx.ops.symbolic_multi_out(
            "com.microsoft::GroupQueryAttention",
            [query, key, value, past_key, past_value, seqlens, torch.tensor(total, dtype=torch.int32),
             self.cos, self.sin],
            {"num_heads": self.heads, "kv_num_heads": self.kv_heads, "do_rotary": 1, "rotary_interleaved": 0,
             "scale": scaling},
            dtypes=[self.dtype] * 3,
            shapes=[[batch, length, self.heads * self.head_dim], [batch, self.kv_heads, total, self.head_dim],
                    [batch, self.kv_heads, total, self.head_dim]],
            version=1)

    def step(self, embeds, cache, total):
        """Last position's normed fp16 hidden state for embeds, which end at position total - 1."""
        p = self.predictor
        hidden = p.small_to_mtp_projection(embeds)
        for index, layer in enumerate(p.model.layers):
            past_key, past_value = cache[index]
            attend = lambda q, k, v: self.attention(layer.self_attn.scaling, q, k, v, past_key, past_value, total)
            hidden, cache[index] = layer_forward(layer, hidden, self.heads, self.kv_heads, self.head_dim, attend, self.dtype)
        return norm(p.model.norm, hidden, self.dtype)[:, -1]

    def forward(self, talker_hidden, first_code, text_embed, do_sample, temperature, top_k, top_p, uniforms):
        p = self.predictor
        first_embed = self.codec_embedding(first_code)
        summed = first_embed[:, 0] + text_embed
        # No past for the first step. The operator then returns only the new keys and values.
        cache = [[None, None] for _ in p.model.layers]
        hidden = self.step(torch.cat([talker_hidden.unsqueeze(1), first_embed], dim=1), cache, 2)
        codes = [first_code[:, 0]]
        for group in range(1, self.groups):
            logits = product(p.lm_head[group - 1], hidden).float()
            code = sample(logits, do_sample, temperature, top_k, top_p, uniforms[:, group - 1:group])
            codes.append(code)
            embed = p.model.codec_embedding[group - 1](code.view(-1, 1))
            summed = summed + embed[:, 0]
            if group < self.groups - 1:
                hidden = self.step(embed, cache, group + 2)
        return torch.stack(codes, dim=1), summed.unsqueeze(1)


def example_inputs(hidden_size, groups, batch):
    """Example code predictor inputs with batch rows."""
    return (torch.randn(batch, hidden_size), torch.randint(0, 100, (batch, 1)), torch.randn(batch, hidden_size),
            torch.ones(batch, dtype=torch.bool), torch.full((batch,), 0.9), torch.full((batch,), 50),
            torch.full((batch,), 0.8), torch.rand(batch, groups - 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="PyTorch Qwen3-TTS checkpoint directory")
    parser.add_argument("--peaks", required=True, help="JSON written by talker_peaks.py for this checkpoint")
    parser.add_argument("--export", required=True, help="mixed-precision export directory to add code_frame to")
    parser.add_argument("--margin", type=float, default=16.0)
    args = parser.parse_args()
    directory = Path(args.export)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if "mixed_precision" not in manifest:
        raise SystemExit(f"{directory} is not a mixed-precision export from export_talker_fp16.py")
    target = directory / "code_frame.onnx"
    if target.exists() or "code_frame" in manifest["sub_models"]:
        raise SystemExit(f"Refusing to overwrite {target}")

    model = modeling.Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager").eval()
    talker = model.talker
    predictor_config = talker.code_predictor.config
    if (getattr(predictor_config, "attention_bias", False)
            or set(getattr(predictor_config, "layer_types", ["full_attention"])) != {"full_attention"}):
        raise SystemExit("Sliding-window attention and attention biases are not supported")
    modeling.Qwen3TTSRMSNorm.forward = rms_norm_forward
    kept = convert(talker, json.loads(Path(args.peaks).read_text()), args.margin)
    if kept != manifest["mixed_precision"]["fp32_linear_layers"]:
        raise SystemExit(f"fp32 layers {kept} differ from the export's; use the same peaks file and margin")
    fuse(talker)
    prepare(talker.code_predictor, torch.float16)

    hidden_size, groups = talker.config.hidden_size, talker.config.num_code_groups
    example = example_inputs(hidden_size, groups, 1)
    temp = directory / "code_frame.onnx.tmp"
    temp.mkdir(exist_ok=True)
    try:
        export(CodeFrame(talker).eval(), example, (INPUTS, OUTPUTS), None, temp / "code_frame.onnx")
        check_io(temp / "code_frame.onnx", INPUTS, OUTPUTS)
        if any(f.name != "code_frame.onnx" for f in temp.iterdir()):
            raise SystemExit("code_frame.onnx was written with external data, which is not expected")
        shutil.move(str(temp / "code_frame.onnx"), target)
    finally:
        shutil.rmtree(temp, ignore_errors=True)

    manifest["sub_models"]["code_frame"] = {"filename": "code_frame.onnx"}
    manifest["sub_models"] = dict(sorted(manifest["sub_models"].items()))
    manifest["mixed_precision"]["sub_models"] = sorted({*manifest["mixed_precision"]["sub_models"], "code_frame"})
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"added code_frame to {directory}")


if __name__ == "__main__":
    main()
