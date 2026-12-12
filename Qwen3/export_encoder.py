"""Export a Qwen3-TTS 12 Hz encoder that accepts any whole number of 1920-sample frames."""
import argparse
import os
import time
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model
from torch.export import Dim
from transformers.models.mimi import modeling_mimi as mimi

HOP = 1920


def causal_mask(config, input_embeds, attention_mask, cache_position, past_key_values, position_ids=None, **kwargs):
    frames = input_embeds.shape[1]
    index = torch.arange(frames, device=input_embeds.device)
    distance = index.unsqueeze(1) - index.unsqueeze(0)
    blocked = torch.full((1,), float("-inf"), dtype=input_embeds.dtype, device=input_embeds.device)
    open_value = torch.zeros((1,), dtype=input_embeds.dtype, device=input_embeds.device)
    return torch.where(distance >= 0, open_value, blocked)[None, None].expand(input_embeds.shape[0], 1, frames, frames)


def quantize(self, hidden_states):
    """Nearest centroid by squared distance, in double precision so near-ties match cdist."""
    x = hidden_states.double()
    embed = self.embed.double()
    distances = x.pow(2).sum(-1, keepdim=True) - 2 * x @ embed.T + embed.pow(2).sum(-1)[None]
    return distances.argmin(dim=-1)


def patch(model):
    mimi.create_causal_mask = causal_mask
    mimi.MimiEuclideanCodebook.quantize = quantize
    # Stock padding is (-L) mod stride. Padding stride-1 yields the same ceil(L/stride) outputs,
    # and the last window never reads past the stock padding, so no length-dependent pad is needed.
    mimi.MimiConv1d._get_extra_padding_for_conv1d = lambda self, hidden_states: int(self.stride) - 1
    for module in model.modules():
        if isinstance(module, mimi.MimiConv1d):
            for name in ("stride", "kernel_size", "padding_total"):
                value = int(getattr(module, name))
                module._buffers.pop(name, None)
                setattr(module, name, value)
            module.padding_right = module.padding_total // 2
            module.padding_left = module.padding_total - module.padding_right


class VariableLengthEncoder(nn.Module):
    """audio [B,1,samples] to codes [B,ceil(samples/1920),16]."""

    def __init__(self, tokenizer):
        super().__init__()
        self.encoder = tokenizer.encoder
        self.valid = int(tokenizer.encoder_valid_num_quantizers)

    def forward(self, audio):
        e = self.encoder
        embeddings = e.encoder(audio)
        hidden = e.encoder_transformer(embeddings.transpose(1, 2), use_cache=False, return_dict=True)[0]
        embeddings = e.downsample(hidden.transpose(1, 2))
        codes = e.quantizer.encode(embeddings).transpose(0, 1)[:, : self.valid]
        return codes.transpose(1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    temp = output.with_suffix(".tmp.onnx")
    if output.exists() or temp.exists():
        raise SystemExit(f"Refusing to overwrite {output} or {temp}")

    model = Qwen3TTSTokenizerV2Model.from_pretrained(args.tokenizer, dtype=torch.float32, attn_implementation="eager").eval()
    patch(model)
    wrapper = VariableLengthEncoder(model).eval()
    samples = Dim("samples", min=1, max=8000 * HOP)
    dummy = torch.randn(1, 1, 37 * HOP + 611)
    started = time.time()
    with torch.no_grad():
        program = torch.onnx.export(
            wrapper,
            (dummy,),
            input_names=["audio"],
            output_names=["audio_codes"],
            dynamic_shapes={"audio": {0: Dim("batch", min=1, max=64), 2: samples}},
            opset_version=20,
            dynamo=True,
            optimize=True,
            external_data=False,
        )
    program.save(str(temp), external_data=False)
    graph = onnx.load(str(temp), load_external_data=False).graph
    describe = lambda v: (v.name, [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim])
    print(f"exported in {time.time() - started:.0f}s, {os.path.getsize(temp) / 1e6:.1f} MB")
    print("inputs", [describe(v) for v in graph.input], "outputs", [describe(v) for v in graph.output])


if __name__ == "__main__":
    main()
