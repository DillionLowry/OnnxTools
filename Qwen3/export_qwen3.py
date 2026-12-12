"""Export one Qwen3-TTS model as a complete NeuralCodecs ONNX variant.

Variants:
  cuda_fp16  fp16 weights and products with fp32 residual streams, calibrated with a peaks file
             from talker_peaks.py (see export_talker_fp16.py). The talker and code predictor
             replay as CUDA graphs in the C# backend.
  cpu_fp32   fp32 weights, with q/k/v and gate/up fused into one product each.
  cpu_int8   cpu_fp32 with 8-bit MatMulNBits weights in the talker. The code predictor stays fp32.

Graphs written to --output:
  talker.onnx           One graph for prefill and decode. GroupQueryAttention with a fixed-capacity
                        KV cache: each layer's buffer is bound as both past input and present output
                        (export_talker_static.py). Batch of 1 to --max-batch rows, each at its own
                        position given by seqlens_k.
  code_predictor.onnx   The 15 residual code steps of one frame with a KV cache and in-graph
                        sampling, plus the next talker input (export_frame_fp16.py). Each row has
                        its own sampling settings and uniforms.
  text_embed.onnx       text_ids [B,T] to the projected text embeddings [B,T,H].
  codec_embed.onnx      codec_ids [B,T] to talker codec embeddings [B,T,H].
  residual_embed.onnx   codec_ids [F,16] to the summed embeddings of each frame [F,H].
  speaker_encoder.onnx  mel [1,T,128] to the speaker embedding [1,D]. Base models only. The mel
                        spectrogram is computed by the caller, as in qwen_tts.
  config.json           The model settings of the checkpoint's config.json that the C# model reads,
                        and the export settings: device, precision, fp32_linear_layers and, for 
                        cpu_int8, quantization_config (qwen3_config.py). max_batch is set as a model
                        setting. The graphs have the fixed names above. The talker's KV capacity is 
                        at most the checkpoint's max_position_embeddings.
  vocab.json, merges.txt, tokenizer_config.json
                        Copied from the checkpoint, so the folder loads without it.

The variable-length codec (vocoder.onnx and codec_encoder.onnx) is shared by all models and
comes from export_decoder.py and export_encoder.py.
"""
import argparse
import json
import shutil
from pathlib import Path

import onnx
import torch
import torch.nn as nn
from qwen_tts.core.models import modeling_qwen3_tts as modeling
from torch.export import Dim

from decoder_layer import fuse_float, prepare
from export_frame_fp16 import CodeFrame, INPUTS as FRAME_INPUTS, OUTPUTS as FRAME_OUTPUTS, example_inputs as frame_example
from export_talker_fp16 import check_io, convert, export, fuse, rms_norm_forward
from export_talker_static import TalkerStatic
from qwen3_config import (CONFIG_NAME, GRAPH_FILES, PAST_KEY_NAMES, PAST_VALUE_NAMES, PRESENT_KEY_NAMES,
                          PRESENT_VALUE_NAMES, combine)

VARIANTS = {
    "cuda_fp16": {"device": "cuda", "precision": "fp16", "dtype": torch.float16},
    "cpu_fp32": {"device": "cpu", "precision": "fp32", "dtype": torch.float32},
    "cpu_int8": {"device": "cpu", "precision": "int8", "dtype": torch.float32},
}
# Files the C# model reads from the checkpoint: the model config and the text tokenizer.
CHECKPOINT_FILES = ("config.json", "vocab.json", "merges.txt", "tokenizer_config.json")
TOKENIZER_FILES = CHECKPOINT_FILES[1:]


class TextEmbed(nn.Module):
    def __init__(self, talker):
        super().__init__()
        self.embedding = talker.model.text_embedding
        self.projection = talker.text_projection

    def forward(self, text_ids):
        return self.projection(self.embedding(text_ids))


class CodecEmbed(nn.Module):
    def __init__(self, talker):
        super().__init__()
        self.embedding = talker.model.codec_embedding

    def forward(self, codec_ids):
        return self.embedding(codec_ids)


class ResidualEmbed(nn.Module):
    """Sum of a frame's code embeddings: the first code's talker embedding and the residual
    codes' predictor embeddings, as code_predictor.onnx adds them for next_embeds."""

    def __init__(self, talker):
        super().__init__()
        self.first = talker.model.codec_embedding
        self.residual = talker.code_predictor.model.codec_embedding

    def forward(self, codec_ids):
        total = self.first(codec_ids[:, 0])
        for index, embedding in enumerate(self.residual):
            total = total + embedding(codec_ids[:, index + 1])
        return total


class SpeakerEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, mel):
        return self.encoder(mel)


def fold_weight_transposes(model):
    """Replaces Transpose nodes of initializers with transposed initializers.

    code_predictor.onnx reuses each weight in 15 unrolled steps, and the exporter keeps one
    Transpose of the weight shared by those products instead of folding it. MatMulNBitsQuantizer
    only quantizes MatMul nodes whose weight is an initializer.
    """
    from onnx import numpy_helper

    graph = model.graph
    initializers = {i.name: i for i in graph.initializer}
    folded = []
    for node in graph.node:
        if node.op_type == "Transpose" and node.input[0] in initializers:
            array = numpy_helper.to_array(initializers[node.input[0]])
            perm = next((list(a.ints) for a in node.attribute if a.name == "perm"), None)
            graph.initializer.append(numpy_helper.from_array(array.transpose(perm), node.output[0]))
            folded.append(node)
    for node in folded:
        graph.node.remove(node)
    used = {i for n in graph.node for i in n.input} | {o.name for o in graph.output}
    for initializer in [i for i in graph.initializer if i.name not in used]:
        graph.initializer.remove(initializer)
    return len(folded)


def quantize(path, block_size, accuracy_level):
    """Replaces path with 8-bit MatMulNBits weights for every constant-weight MatMul."""
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    model = onnx.load(str(path))
    fold_weight_transposes(model)
    quantizer = MatMulNBitsQuantizer(model, bits=8, block_size=block_size, is_symmetric=True,
                                     accuracy_level=accuracy_level)
    quantizer.process()
    for file in path.parent.glob(path.name + "*"):
        file.unlink()
    external = quantizer.model.model.ByteSize() > 1.8e9
    quantizer.model.save_model_to_file(str(path), use_external_data_format=external)
    
def io_names(path):
    graph = onnx.load(str(path), load_external_data=False).graph
    return [v.name for v in graph.input], [v.name for v in graph.output]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="PyTorch Qwen3-TTS checkpoint directory")
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--output", required=True, help="new directory for the variant")
    parser.add_argument("--peaks", help="talker_peaks.py output for this checkpoint, required for cuda_fp16")
    parser.add_argument("--margin", type=float, default=16.0)
    parser.add_argument("--max-batch", type=int, default=64, help="largest batch of the talker and code predictor")
    parser.add_argument("--block-size", type=int, default=32, help="int8 quantization block size")
    parser.add_argument("--accuracy-level", type=int, default=4, help="MatMulNBits accuracy_level for int8")
    args = parser.parse_args()
    variant = VARIANTS[args.variant]
    dtype = variant["dtype"]
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"Refusing to overwrite {output}")
    if args.variant == "cuda_fp16" and not args.peaks:
        raise SystemExit("cuda_fp16 needs --peaks")
    missing = [name for name in CHECKPOINT_FILES if not (Path(args.model) / name).is_file()]
    if missing:
        raise SystemExit(f"{args.model} lacks {', '.join(missing)}")

    model = modeling.Qwen3TTSForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager").eval()
    talker = model.talker
    config = talker.config
    predictor_config = talker.code_predictor.config
    if config.sliding_window is not None or config.attention_bias or getattr(predictor_config, "attention_bias", False):
        raise SystemExit("Sliding-window attention and attention biases are not supported")
    if set(getattr(predictor_config, "layer_types", ["full_attention"])) != {"full_attention"}:
        raise SystemExit("Only full attention is supported in the code predictor")
    modeling.Qwen3TTSRMSNorm.forward = rms_norm_forward

    kept = []
    if dtype == torch.float16:
        kept = convert(talker, json.loads(Path(args.peaks).read_text()), args.margin)
        fuse(talker)
    else:
        fuse_float(talker)
    prepare(talker.model, dtype)
    prepare(talker.code_predictor, dtype)

    hidden_size, groups = config.hidden_size, config.num_code_groups
    temp = output.with_name(output.name + ".tmp")
    if temp.exists():
        raise SystemExit(f"{temp} exists from an earlier run; remove it first")
    temp.mkdir(parents=True)
    try:
        # talker. The examples have two rows, because torch.export specializes a dimension of size 1.
        batch = Dim("batch", min=1, max=args.max_batch)
        # The rotary tables cover the checkpoint's max_position_embeddings, which the C# model reads
        # as the largest KV capacity.
        positions = config.max_position_embeddings
        wrapper = TalkerStatic(talker, positions, dtype).eval()
        layers, kv_heads, head_dim = config.num_hidden_layers, wrapper.kv_heads, wrapper.head_dim
        past = [[torch.zeros(2, kv_heads, 64, head_dim, dtype=dtype) for _ in range(2)] for _ in range(layers)]
        example = (torch.randn(2, 8, hidden_size), torch.tensor([7, 7], dtype=torch.int32),
                   torch.tensor(64, dtype=torch.int32), past)
        length, capacity = Dim("length", min=1, max=8192), Dim("capacity", min=2, max=positions)
        talker_inputs = ["inputs_embeds", "seqlens_k", "total_sequence_length",
                         *[name % i for i in range(layers) for name in (PAST_KEY_NAMES, PAST_VALUE_NAMES)]]
        talker_outputs = ["logits", "hidden_states",
                          *[name % i for i in range(layers) for name in (PRESENT_KEY_NAMES, PRESENT_VALUE_NAMES)]]
        export(wrapper, example, (talker_inputs, talker_outputs),
               ({0: batch, 1: length}, {0: batch}, None,
                [[{0: batch, 2: capacity}, {0: batch, 2: capacity}] for _ in range(layers)]),
               temp / GRAPH_FILES["talker"])
        check_io(temp / GRAPH_FILES["talker"], talker_inputs, talker_outputs)

        # code predictor
        export(CodeFrame(talker, dtype).eval(), frame_example(hidden_size, groups, 2), (FRAME_INPUTS, FRAME_OUTPUTS),
               tuple({0: batch} for _ in FRAME_INPUTS), temp / GRAPH_FILES["code_predictor"])
        check_io(temp / GRAPH_FILES["code_predictor"], FRAME_INPUTS, FRAME_OUTPUTS)

        # embeddings
        sequence = Dim("sequence", min=1, max=8192)
        ids = torch.randint(0, 100, (1, 5))
        export(TextEmbed(talker).eval(), (ids,), (["text_ids"], ["text_embeds"]),
               ({0: batch, 1: sequence},), temp / GRAPH_FILES["text_embed"])
        export(CodecEmbed(talker).eval(), (ids,), (["codec_ids"], ["codec_embeds"]),
               ({0: batch, 1: sequence},), temp / GRAPH_FILES["codec_embed"])
        frames = Dim("frames", min=1, max=8192)
        export(ResidualEmbed(talker).eval(), (torch.randint(0, 100, (3, groups)),),
               (["codec_ids"], ["step_embed"]), ({0: frames},), temp / GRAPH_FILES["residual_embed"])

        speaker = getattr(model, "speaker_encoder", None)
        if speaker is not None:
            # qwen_tts extract_speaker_embedding computes 128 mel bins.
            mel_bins = getattr(model.config.speaker_encoder_config, "mel_dim", 128)
            mel_frames = Dim("mel_frames", min=8, max=60000)
            export(SpeakerEncoder(speaker).eval(), (torch.randn(1, 300, mel_bins),),
                   (["mel"], ["speaker_embedding"]), ({1: mel_frames},), temp / GRAPH_FILES["speaker_encoder"])

        if args.variant == "cpu_int8":
            # Only the talker. With int8 weights the code predictor agreed with PyTorch on 66% to
            # 85% of greedy codes against 100% in fp32, and one int8 model mispronounced a word.
            quantize(temp / GRAPH_FILES["talker"], args.block_size, args.accuracy_level)

        export_config = {
            "device": variant["device"],
            "precision": variant["precision"],
            "fp32_linear_layers": kept,
        }
        if args.variant == "cpu_int8":
            export_config["quantization_config"] = {"graphs": ["talker"], "op": "MatMulNBits", "bits": 8,
                                               "block_size": args.block_size, "symmetric": True,
                                               "accuracy_level": args.accuracy_level}
        checkpoint_config = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
        checkpoint_config["max_batch"] = args.max_batch
        (temp / CONFIG_NAME).write_text(
            json.dumps(combine(export_config, checkpoint_config), indent=2, ensure_ascii=False),
            encoding="utf-8")
        for name in TOKENIZER_FILES:
            shutil.copyfile(Path(args.model) / name, temp / name)
        temp.rename(output)
    finally:
        shutil.rmtree(temp, ignore_errors=True)
    print(f"wrote {args.variant} to {output}")


if __name__ == "__main__":
    main()
