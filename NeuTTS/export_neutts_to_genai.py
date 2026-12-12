#!/usr/bin/env python3
"""Export NeuTTS Air (Qwen2 backbone) to an onnxruntime-genai model folder.

Runs the GenAI model builder, then edits genai_config.json for TTS use:
- Adds <|SPEECH_GENERATION_END|> (151670) to eos_token_id so GenAI stops at the end of speech.
- Sets search defaults to the reference sampling settings: max_length 2048, temperature 1.0,
  top_k 50, top_p 0.8, repetition_penalty 1.1. The builder default max_length (32768) makes
  GenAI allocate a full-context KV cache.
- Removes chat_template.jinja, the generic Qwen2 template, which NeuTTS does not use.

The builder's fused MLP gate_up MatMul is split back into two MatMuls unless --keep-fused-mlp
is given. The split layout decodes about 4% faster on CUDA with GenAI 0.20.

The upstream checkpoint (neuphonic/neutts-air) is gated on Hugging Face. Accept its terms and
log in, or pass a local download.

Usage:
    python export_neutts_to_genai.py --output-dir neutts-onnx-fp32-genai
    python export_neutts_to_genai.py --output-dir neutts-onnx-bf16-genai --precision bf16

Validate against PyTorch afterwards with ../validation/validate_genai_llm.py.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SPEECH_GENERATION_END_ID = 151670
SEARCH_DEFAULTS = {"max_length": 2048, "temperature": 1.0, "top_k": 50, "top_p": 0.8, "repetition_penalty": 1.1}

# Runs the GenAI 0.20 builder with two fixes:
# - It iterates config.rope_scaling without a None check, and the NeuTTS config has
#   "rope_scaling": null. That value is mapped to {}.
# - For fp32 CUDA it picks the packed com.microsoft.Attention op, which gets no KV-cache
#   outputs and no rotary embedding, so the model fails to load. Disabling that path makes
#   the builder use MultiHeadAttention with RotaryEmbedding, as older builders did.
BUILDER_RUNNER = """
import runpy, sys
import onnxruntime_genai.models  # adds the builder folder to sys.path
from builders import base
original = base.Model.make_config_init
def make_config_init(self, config):
    if getattr(config, "rope_scaling", {}) is None:
        config.rope_scaling = {}
    return original(self, config)
base.Model.make_config_init = make_config_init
base.Model.is_packed_attn_supported = lambda self: False
sys.argv = ["builder", *sys.argv[1:]]
runpy.run_module("onnxruntime_genai.models.builder", run_name="__main__")
"""


def run_builder(model_path: str, output_dir: Path, precision: str, ep: str, cache_dir: str | None) -> None:
    cmd = [sys.executable, "-c", BUILDER_RUNNER,
           "-i" if Path(model_path).exists() else "-m", model_path,
           "-o", str(output_dir), "-p", precision, "-e", ep]
    if cache_dir:
        cmd += ["-c", cache_dir]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def patch_config(output_dir: Path) -> None:
    path = output_dir / "genai_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    eos = config["model"]["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    if SPEECH_GENERATION_END_ID not in eos:
        eos.insert(0, SPEECH_GENERATION_END_ID)
    config["model"]["eos_token_id"] = eos
    config["search"].update(SEARCH_DEFAULTS)
    path.write_text(json.dumps(config, indent=4), encoding="utf-8")
    print(f"Patched {path.name}: eos_token_id {eos}, search {SEARCH_DEFAULTS}")

    template = output_dir / "chat_template.jinja"
    if template.exists():
        template.unlink()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", default="neuphonic/neutts-air", help="Local checkpoint folder or Hugging Face repo id")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16", "int4"], default="fp32",
                   help="fp32 is the released variant. fp16 and bf16 need --execution-provider cuda.")
    p.add_argument("--execution-provider", choices=["cpu", "cuda", "dml"], default="cuda")
    p.add_argument("--cache-dir", help="Builder cache folder for downloaded and intermediate files")
    p.add_argument("--keep-fused-mlp", action="store_true", help="Keep the builder's fused gate_up MatMul")
    args = p.parse_args()

    output_dir = Path(args.output_dir)
    if (output_dir / "model.onnx").exists():
        print(f"{output_dir / 'model.onnx'} already exists. Choose an empty output folder.")
        return 1
    build_dir = output_dir if args.keep_fused_mlp else output_dir.with_name(output_dir.name + "-fused")
    run_builder(args.model_path, build_dir, args.precision, args.execution_provider, args.cache_dir)
    if not args.keep_fused_mlp:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation"))
        from unfuse_gate_up import unfuse
        print(f"Split {unfuse(build_dir, output_dir)} fused gate_up projections")
        for f in build_dir.iterdir():
            f.unlink()
        build_dir.rmdir()
    patch_config(output_dir)
    print(f"Done: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
