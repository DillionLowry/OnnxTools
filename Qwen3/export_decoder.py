"""Export a variable-length Qwen3-TTS 12 Hz decoder and verify it against PyTorch."""
import argparse
import os
import time
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as tokenizer_module
from torch.export import Dim

Model = tokenizer_module.Qwen3TTSTokenizerV2Model
CausalConv = tokenizer_module.Qwen3TTSTokenizerV2CausalConvNet


def patch_causal_padding():
    """Stride-1 causal convolutions never need length-dependent extra padding."""
    original = CausalConv._get_extra_padding_for_conv1d

    def extra_padding(self, hidden_state):
        return 0 if int(self.stride) == 1 else original(self, hidden_state)

    CausalConv._get_extra_padding_for_conv1d = extra_padding


class VariableLengthDecoder(nn.Module):
    """codes [B,T,16] to waveform [B,1,T*1920], with attention masks built from T in the graph."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder
        self.window = int(decoder.config.sliding_window)

    def masks(self, hidden):
        batch, frames = hidden.shape[0], hidden.shape[1]
        index = torch.arange(frames, device=hidden.device)
        distance = index.unsqueeze(1) - index.unsqueeze(0)
        blocked = torch.full((1,), float("-inf"), dtype=hidden.dtype, device=hidden.device)
        open_value = torch.zeros((1,), dtype=hidden.dtype, device=hidden.device)
        full = torch.where(distance >= 0, open_value, blocked)
        sliding = torch.where((distance >= 0) & (distance < self.window), open_value, blocked)
        expand = lambda m: m[None, None].expand(batch, 1, frames, frames)
        return {"full_attention": expand(full), "sliding_attention": expand(sliding)}

    def forward(self, audio_codes):
        d = self.decoder
        codes = torch.clamp(audio_codes, min=0).transpose(1, 2)
        hidden = d.quantizer.decode(codes)
        hidden = d.pre_conv(hidden).transpose(1, 2)
        hidden = d.pre_transformer(inputs_embeds=hidden, attention_mask=self.masks(hidden)).last_hidden_state
        hidden = hidden.permute(0, 2, 1)
        for blocks in d.upsample:
            for block in blocks:
                hidden = block(hidden)
        wav = hidden
        for block in d.decoder:
            wav = block(wav)
        return wav.clamp(min=-1, max=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp.onnx")

    patch_causal_padding()
    model = Model.from_pretrained(args.tokenizer, dtype=torch.float32, attn_implementation="eager").eval()
    wrapper = VariableLengthDecoder(model.decoder).eval()
    dummy = torch.randint(0, 2048, (1, 37, 16), dtype=torch.long)

    started = time.time()
    with torch.no_grad():
        program = torch.onnx.export(
            wrapper,
            (dummy,),
            input_names=["audio_codes"],
            output_names=["waveform"],
            dynamic_shapes={"audio_codes": {0: Dim("batch", min=1, max=64), 1: Dim("frames", min=1, max=8000)}},
            opset_version=20,
            dynamo=True,
            optimize=True,
            external_data=False,
        )
    program.save(str(temp), external_data=False)
    print(f"exported in {time.time() - started:.0f}s, {os.path.getsize(temp) / 1e6:.1f} MB")

    graph = onnx.load(str(temp), load_external_data=False).graph
    describe = lambda v: (v.name, [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim])
    print("inputs", [describe(v) for v in graph.input], "outputs", [describe(v) for v in graph.output])



if __name__ == "__main__":
    main()
