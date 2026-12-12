"""Qwen3 decoder layer for the GroupQueryAttention exports, in fp16 (CUDA) or fp32 (CPU).

The residual stream is always fp32. Inside a layer, activations use the export dtype:

- fp16, after convert() and fuse() from export_talker_fp16.py: products of layers converted to
  fp16 take and return fp16, and a layer kept in fp32 takes and returns fp32. Without the casts
  around every product, a graph replayed as a CUDA graph runs about 1,000 fewer kernels per frame.
  The gate activation runs on fp16 values and the norm scales are stored in fp16.
- fp32: weights stay fp32, and fuse_float() joins q/k/v and gate/up into one product each.

Norms are onnxruntime SimplifiedLayerNormalization nodes that compute in fp32 and return the
activation dtype. fp16 inputs whose squares exceed the fp16 range are normalized correctly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_talker_fp16 import FusedHalfLinear, FusedPart, HalfLinear


class FusedFloatLinear(FusedHalfLinear):
    """FusedHalfLinear with fp32 weights, for the fp32 exports."""

    def __init__(self, linears):
        super().__init__(linears)
        self.weight = nn.Parameter(self.weight.detach().float(), requires_grad=False)

    def project(self, x):
        if self.last[0] is not x:
            y = F.linear(x, self.weight, self.bias)
            self.last = (x, y.split(self.sizes, dim=-1))
        return self.last[1]


def fuse_float(module):
    """Replaces fp32 q/k/v and gate/up groups with one product each."""
    fused = 0
    for parent in list(module.modules()):
        for names in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
            parts = [getattr(parent, name, None) for name in names]
            if all(type(part) is nn.Linear for part in parts):
                shared = FusedFloatLinear(parts)
                for index, name in enumerate(names):
                    setattr(parent, name, FusedPart(shared, index))
                fused += 1
    return fused


def norm(module, x, dtype):
    """RMSNorm of fp32 or fp16 x to dtype, computed in fp32.

    onnxruntime registers SimplifiedLayerNormalization in the default domain, which the exporter
    writes for the ai.onnx domain name.
    """
    return torch.onnx.ops.symbolic(
        "ai.onnx::SimplifiedLayerNormalization", [x, module.export_weight],
        {"axis": -1, "epsilon": float(module.variance_epsilon), "stash_type": 1},
        dtype=dtype, shape=x.shape, version=1)


def product(linear, x):
    """linear applied to x. fp16 layers take and return fp16, fp32 layers take and return fp32."""
    if isinstance(linear, HalfLinear):
        y = F.linear(x.to(torch.float16), linear.weight)
        return y if linear.bias is None else (y.float() + linear.bias)
    if isinstance(linear, nn.Linear):
        return F.linear(x.float(), linear.weight, linear.bias)
    raise SystemExit(f"Unexpected projection type {type(linear).__name__}")


def products(linears, x):
    """Outputs of linears that read the same input, with one product for a fused group."""
    # fuse() and fuse_float() replace whole groups only, so parts with indices 0 to n-1 of an
    # n-way product are one group. Module identity is not reliable here because torch.export can
    # wrap submodules.
    if (all(isinstance(l, FusedPart) for l in linears) and [l.index for l in linears] == list(range(len(linears)))
            and len(linears[0].fused.sizes) == len(linears)):
        fused = linears[0].fused
        y = F.linear(x.to(fused.weight.dtype), fused.weight)
        if fused.bias is not None:
            y = y.float() + fused.bias
        parts = y.split(fused.sizes, dim=-1)
        return [parts[l.index] for l in linears]
    if any(isinstance(l, FusedPart) for l in linears):
        raise SystemExit("Projections are partly fused")
    return [product(l, x) for l in linears]


def prepare(module, dtype):
    """Stores the norm scales in dtype on every RMSNorm below module and checks the MLP activations."""
    for child in module.modules():
        if hasattr(child, "variance_epsilon") and isinstance(getattr(child, "weight", None), nn.Parameter):
            child.register_buffer("export_weight", child.weight.detach().to(dtype), persistent=False)
        if all(hasattr(child, n) for n in ("gate_proj", "up_proj", "down_proj")):
            if type(child.act_fn).__name__ not in ("SiLU", "SiLUActivation"):
                raise SystemExit(f"MLP activation {type(child.act_fn).__name__} is not supported")


def layer_forward(layer, hidden, heads, kv_heads, head_dim, attend, dtype):
    """One decoder layer on the fp32 residual stream hidden [B,L,H].

    attend(query, key, value) takes dtype tensors [B,L,heads*D], [B,L,kv_heads*D] and
    [B,L,kv_heads*D] after the q and k norms and returns the attention output and the layer's KV
    outputs.
    """
    attention = layer.self_attn
    batch, length = hidden.shape[0], hidden.shape[1]
    x = norm(layer.input_layernorm, hidden, dtype)
    query, key, value = products([attention.q_proj, attention.k_proj, attention.v_proj], x)
    # view, unlike reshape, adds no guard on the length for these slices of the fused product.
    query = norm(attention.q_norm, query.view(batch, length, heads, head_dim), dtype).view(batch, length, -1)
    key = norm(attention.k_norm, key.view(batch, length, kv_heads, head_dim), dtype).view(batch, length, -1)
    attended, *present = attend(query, key, value.to(dtype))
    hidden = hidden + product(attention.o_proj, attended).float()

    mlp = layer.mlp
    x = norm(layer.post_attention_layernorm, hidden, dtype)
    gate, up = products([mlp.gate_proj, mlp.up_proj], x)
    # A down projection kept in fp32 needs its input in fp32.
    activation_dtype = torch.float16 if isinstance(mlp.down_proj, HalfLinear) else torch.float32
    activated = F.silu(gate.to(activation_dtype)) * up.to(activation_dtype)
    hidden = hidden + product(mlp.down_proj, activated).float()
    return hidden, present
