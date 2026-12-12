"""Export the Qwen3-TTS talker_cache and code_predictor with fp16 weights and fp32 activations.

The onnx-community fp16 exports run every op in fp16. The talker residual stream holds values
near 1100 (0.6B) and 6000 (1.7B). Their square overflows fp16 inside RMSNorm, which then outputs
zeros at those positions. The 0.6B code predictor residual stream reaches about 63000 and one MLP
intermediate about 188000, so it overflows even with fp32 norms.

Here linear layers and embedding tables store fp16 weights and run fp16 matrix products. The
residual stream, norms, rotary embeddings, attention and every input and output except the KV
cache stay fp32. The KV cache is fp16. A linear layer keeps fp32 weights when its calibrated
input or output peak (talker_peaks.py) is not at least --margin times below the fp16 maximum.

The output directory gets the two new graphs, the remaining sub-models copied from an
onnx-community export, and a manifest.json.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from qwen_tts.core.models import modeling_qwen3_tts as modeling
from torch.export import Dim
from transformers import DynamicCache

FP16_MAX = 65504.0
REPLACED = ("talker_cache", "code_predictor")


class HalfLinear(nn.Module):
    """fp16 matrix product on fp32 activations, with an fp32 bias."""

    def __init__(self, linear):
        super().__init__()
        self.weight = nn.Parameter(linear.weight.detach().half(), requires_grad=False)
        self.bias = None if linear.bias is None else nn.Parameter(linear.bias.detach().float(), requires_grad=False)

    def forward(self, x):
        y = F.linear(x.to(torch.float16), self.weight).to(torch.float32)
        return y if self.bias is None else y + self.bias


class FusedHalfLinear(nn.Module):
    """One fp16 product for linear layers that read the same input tensor.

    The first FusedPart call computes the concatenated product. Later calls with the same tensor
    object reuse it, so q/k/v and gate/up each export as a single MatMul with fewer casts.
    """

    def __init__(self, linears):
        super().__init__()
        self.weight = nn.Parameter(torch.cat([l.weight for l in linears]), requires_grad=False)
        biases = [l.bias for l in linears]
        self.bias = None
        if any(b is not None for b in biases):
            self.bias = nn.Parameter(torch.cat([b if b is not None else torch.zeros(l.weight.shape[0])
                                                for b, l in zip(biases, linears)]), requires_grad=False)
        self.sizes = [l.weight.shape[0] for l in linears]
        self.last = (None, None)

    def project(self, x):
        if self.last[0] is not x:
            y = F.linear(x.to(torch.float16), self.weight).to(torch.float32)
            if self.bias is not None:
                y = y + self.bias
            self.last = (x, y.split(self.sizes, dim=-1))
        return self.last[1]


class FusedPart(nn.Module):
    """Output slice of a FusedHalfLinear, standing in for one of its linear layers."""

    def __init__(self, fused, index):
        super().__init__()
        self.fused = fused
        self.index = index

    def forward(self, x):
        return self.fused.project(x)[self.index]


class HalfEmbedding(nn.Module):
    """fp16 table lookup that returns fp32 rows."""

    def __init__(self, embedding):
        super().__init__()
        self.weight = nn.Parameter(embedding.weight.detach().half(), requires_grad=False)

    def forward(self, ids):
        return F.embedding(ids, self.weight).to(torch.float32)


def fuse(module):
    """Replaces q/k/v and gate/up groups whose layers all run in fp16 with one fused product."""
    fused = 0
    for parent in list(module.modules()):
        for names in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
            parts = [getattr(parent, name, None) for name in names]
            if all(isinstance(part, HalfLinear) for part in parts):
                shared = FusedHalfLinear(parts)
                for index, name in enumerate(names):
                    setattr(parent, name, FusedPart(shared, index))
                fused += 1
    return fused


def rms_norm_forward(self, hidden_states):
    """Qwen3TTSRMSNorm on fp32 input, written as x / sqrt(mean(x^2) + eps) * w.

    The stock x * rsqrt(...) exports as Reciprocal, which onnxruntime does not fuse into
    SimplifiedLayerNormalization. The division form is the pattern it fuses.
    """
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states / torch.sqrt(variance + self.variance_epsilon))


def convert(module, peaks, margin, prefix=""):
    """Replaces linear layers and embeddings below module in place and returns the names kept fp32."""
    kept = []
    for name, child in list(module.named_children()):
        full = f"{prefix}{name}"
        if isinstance(child, nn.Linear):
            if full not in peaks:
                raise SystemExit(f"{full} has no calibrated peak; rerun talker_peaks.py for this model")
            if max(peaks[full]) * margin > FP16_MAX:
                kept.append(full)
            else:
                setattr(module, name, HalfLinear(child))
        elif isinstance(child, nn.Embedding):
            setattr(module, name, HalfEmbedding(child))
        else:
            kept += convert(child, peaks, margin, f"{full}.")
    return kept


def causal_mask(padding, query_length):
    """Additive 4D mask [B,1,T,P+T] equal to the transformers eager mask for full attention.

    Query i sits at position P+i and sees keys up to that position whose 2D mask entry is set.
    transformers returns a 4D mask unchanged, which skips its vmap-based mask builder that
    torch.export cannot trace with dynamic shapes.
    """
    total = padding.shape[1]
    query = torch.arange(query_length, device=padding.device) + (total - query_length)
    key = torch.arange(total, device=padding.device)
    allowed = (key[None, :] <= query[:, None])[None, None] & padding[:, None, None, :].to(torch.bool)
    return torch.where(allowed, torch.tensor(0.0), torch.tensor(torch.finfo(torch.float32).min))


class TalkerCache(nn.Module):
    """inputs_embeds [B,T,H], position_ids [3,B,T], attention_mask [B,P+T] and fp16 past keys and
    values [B,KV,P,D] to logits [B,T,V], hidden_states [B,T,H] and fp16 present keys and values."""

    def __init__(self, talker):
        super().__init__()
        self.model = talker.model
        self.codec_head = talker.codec_head

    def forward(self, inputs_embeds, position_ids, attention_mask, past):
        cache = DynamicCache.from_legacy_cache(tuple((k.to(torch.float32), v.to(torch.float32)) for k, v in past))
        mask = causal_mask(attention_mask, inputs_embeds.shape[1])
        out = self.model(inputs_embeds=inputs_embeds, position_ids=position_ids, attention_mask=mask,
                         past_key_values=cache, use_cache=True, return_dict=True)
        hidden = out.last_hidden_state
        present = [t.to(torch.float16) for pair in out.past_key_values.to_legacy_cache() for t in pair]
        return (self.codec_head(hidden), hidden, *present)


class CodePredictor(nn.Module):
    """talker_hidden [B,H] and codec_ids [B,16] to group_logits [B,15,V], teacher forced.

    The sequence is the talker hidden state, the first code's talker embedding and the residual
    codes' predictor embeddings. Output row g-1 predicts code g from codes 0 to g-1, so unknown
    later codes do not affect it.
    """

    def __init__(self, talker, prepared_mask=True):
        super().__init__()
        self.codec_embedding = talker.model.codec_embedding
        self.predictor = talker.code_predictor
        self.groups = talker.code_predictor.config.num_code_groups
        self.prepared_mask = prepared_mask
        # Heads that all run in fp16 without bias become one batched product [G,H,V].
        heads = list(talker.code_predictor.lm_head)
        self.stacked_heads = None
        if all(isinstance(h, HalfLinear) and h.bias is None for h in heads):
            self.stacked_heads = nn.Parameter(torch.stack([h.weight.t() for h in heads]).contiguous(),
                                              requires_grad=False)

    def heads(self, hidden):
        """Logits [B,G-1,V] where row g-1 applies head g-1 to sequence position g."""
        p = self.predictor
        if self.stacked_heads is None:
            return torch.stack([p.lm_head[i - 1](hidden[:, i]) for i in range(1, self.groups)], dim=1)
        rows = hidden[:, 1:self.groups].to(torch.float16).transpose(0, 1)
        # bmm, unlike matmul, adds no batch-size guard that would fix the exported batch dimension.
        return torch.bmm(rows, self.stacked_heads).transpose(0, 1).to(torch.float32)

    def forward(self, talker_hidden, codec_ids):
        p = self.predictor
        parts = [talker_hidden.unsqueeze(1), self.codec_embedding(codec_ids[:, :1])]
        for i in range(1, self.groups - 1):
            parts.append(p.model.codec_embedding[i - 1](codec_ids[:, i:i + 1]))
        hidden = p.small_to_mtp_projection(torch.cat(parts, dim=1))
        masks = None
        if self.prepared_mask:
            padding = torch.ones(hidden.shape[0], hidden.shape[1], dtype=torch.long, device=hidden.device)
            masks = {"full_attention": causal_mask(padding, hidden.shape[1])}
        hidden = p.model(inputs_embeds=hidden, attention_mask=masks, use_cache=False, return_dict=True).last_hidden_state
        return self.heads(hidden)


def check_masks(talker, talker_args, predictor_args):
    """Requires the wrappers' masks to give the same outputs as the transformers mask path."""
    embeds, positions, _, past = talker_args
    padding = torch.ones(embeds.shape[0], past[0][0].shape[2] + embeds.shape[1], dtype=torch.long)
    padding[-1, 0] = 0
    legacy = lambda: DynamicCache.from_legacy_cache(tuple((k.to(torch.float32), v.to(torch.float32)) for k, v in past))
    with torch.no_grad():
        ours = TalkerCache(talker)(embeds, positions, padding, past)[1]
        theirs = talker.model(inputs_embeds=embeds, position_ids=positions, attention_mask=padding,
                              past_key_values=legacy(), use_cache=True, return_dict=True).last_hidden_state
        ours_predicted = CodePredictor(talker)(*predictor_args)
        theirs_predicted = CodePredictor(talker, prepared_mask=False)(*predictor_args)
    if not torch.equal(ours, theirs) or not torch.equal(ours_predicted, theirs_predicted):
        raise SystemExit("The prepared causal masks change the model outputs")
    print("prepared masks match the transformers masks")


def export(wrapper, args, names, dynamic_shapes, path):
    started = time.time()
    with torch.no_grad():
        program = torch.onnx.export(wrapper, args, input_names=names[0], output_names=names[1],
                                    dynamic_shapes=dynamic_shapes, opset_version=20, dynamo=True,
                                    optimize=True, external_data=False)
    # Parameters include tables the graph does not use, so this over-estimates the graph size.
    external = sum(p.numel() * p.element_size() for p in wrapper.parameters()) > 1.8e9
    program.save(str(path), external_data=external)
    written = sum(f.stat().st_size for f in path.parent.glob(path.name + "*"))
    print(f"{path.name}: exported in {time.time() - started:.0f}s, {written / 1e6:.0f} MB"
          f"{', external data' if external else ''}")


def check_io(path, expected_inputs, expected_outputs):
    graph = onnx.load(str(path), load_external_data=False).graph
    inputs, outputs = [v.name for v in graph.input], [v.name for v in graph.output]
    if inputs != expected_inputs or outputs != expected_outputs:
        raise SystemExit(f"{path.name} has unexpected inputs {inputs} or outputs {outputs}")
    types = {v.name: onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type) for v in [*graph.input, *graph.output]}
    print(f"{path.name}: " + ", ".join(f"{n} {t}" for n, t in list(types.items())[:5]) + ", ...")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="PyTorch Qwen3-TTS checkpoint directory")
    parser.add_argument("--peaks", required=True, help="JSON written by talker_peaks.py for this checkpoint")
    parser.add_argument("--source", required=True, help="onnx-community export to copy the other sub-models from")
    parser.add_argument("--output", required=True)
    parser.add_argument("--margin", type=float, default=16.0)
    args = parser.parse_args()
    output, source = Path(args.output), Path(args.source)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    source_manifest = json.loads((source / "manifest.json").read_text())

    model = modeling.Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager").eval()
    talker = model.talker
    predictor_types = {layer.attention_type for layer in talker.code_predictor.model.layers}
    if talker.config.sliding_window is not None or predictor_types != {"full_attention"}:
        raise SystemExit("Sliding-window attention is not supported by the causal masks built here")
    modeling.Qwen3TTSRMSNorm.forward = rms_norm_forward
    peaks = json.loads(Path(args.peaks).read_text())
    kept = convert(talker, peaks, args.margin)
    print("fp32 linear layers:", ", ".join(kept) or "none")
    print("fused projection groups:", fuse(talker))

    config = talker.config
    layers, heads = config.num_hidden_layers, config.num_key_value_heads
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    hidden_size, groups = config.hidden_size, config.num_code_groups

    temp = output.with_name(output.name + ".tmp")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)

    # Dummy sizes above 1 keep torch.export from specializing the dynamic dimensions.
    batch, current, past = Dim("batch", min=1, max=64), Dim("cur", min=1, max=8192), Dim("past", min=0, max=8192)
    past_names = [f"past_key_values.{i}.{kind}" for i in range(layers) for kind in ("key", "value")]
    present_names = [f"present.{i}.{kind}" for i in range(layers) for kind in ("key", "value")]
    dummy_past = [[torch.randn(2, heads, 4, head_dim, dtype=torch.float16) for _ in range(2)] for _ in range(layers)]
    positions = torch.arange(4, 12).view(1, 1, -1).expand(3, 2, -1).contiguous()
    talker_args = (torch.randn(2, 8, hidden_size), positions, torch.ones(2, 12, dtype=torch.long), dummy_past)
    predictor_args = (torch.randn(2, hidden_size), torch.randint(0, 2048, (2, groups)))
    check_masks(talker, talker_args, predictor_args)

    talker_inputs = ["inputs_embeds", "position_ids", "attention_mask", *past_names]
    talker_outputs = ["logits", "hidden_states", *present_names]
    export(TalkerCache(talker).eval(), talker_args,
           (talker_inputs, talker_outputs),
           # The mask length equals past + cur, which the exporter infers from the graph.
           ({0: batch, 1: current}, {1: batch, 2: current}, {0: batch, 1: Dim.AUTO},
            [[{0: batch, 2: past}, {0: batch, 2: past}] for _ in range(layers)]),
           temp / "talker_cache.onnx")
    check_io(temp / "talker_cache.onnx", talker_inputs, talker_outputs)

    predictor_inputs, predictor_outputs = ["talker_hidden", "codec_ids"], ["group_logits"]
    export(CodePredictor(talker).eval(), predictor_args,
           (predictor_inputs, predictor_outputs),
           ({0: batch}, {0: batch}),
           temp / "code_predictor.onnx")
    check_io(temp / "code_predictor.onnx", predictor_inputs, predictor_outputs)

    # The backend uses talker_cache, so the no-cache talker is not copied.
    sub_models = {name: {"filename": f"{name}.onnx"} for name in REPLACED}
    for name, entry in source_manifest["sub_models"].items():
        if name == "talker" or name in REPLACED:
            continue
        filename = entry["filename"]
        sub_models[name] = {"filename": filename}
        # Copies the graph and any external data file next to it.
        for file in source.glob(f"{filename}*"):
            shutil.copy2(file, temp / file.name)
    manifest = {
        "model_id": source_manifest.get("model_id"),
        "model_kind": source_manifest.get("model_kind", "tts"),
        "device": "cuda",
        "precision": "fp16",
        "execution_provider": "CUDAExecutionProvider",
        "mixed_precision": {
            "sub_models": list(REPLACED),
            "fp16": "linear and embedding weights, matrix products, KV cache",
            "fp32": "activations, norms, rotary embeddings, attention, inputs and outputs",
            "fp32_linear_layers": kept,
        },
        "sub_models": dict(sorted(sub_models.items())),
    }
    (temp / "manifest.json").write_text(json.dumps(manifest, indent=2))
    temp.rename(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
