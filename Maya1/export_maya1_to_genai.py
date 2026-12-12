#!/usr/bin/env python3
"""Export Maya1 (Llama 3 backbone) to an onnxruntime-genai model folder.

Steps:
1. Run the GenAI model builder on the Hugging Face checkpoint.
2. Split the builder's fused MLP gate_up MatMul back into two MatMuls unless --keep-fused-mlp
   is given. The split layout decodes about 7% faster on CUDA with GenAI 0.20.
3. Edit genai_config.json: search defaults for direct GenAI use (max_length 4096 instead of the
   builder's 131072, which makes GenAI allocate a full-context KV cache of about 15 GB) and
   strict SkipLayerNorm on CUDA, which keeps fp16 accumulation in fp32. Remove
   chat_template.jinja, which Maya1 does not use.
4. Generate one sentence as a smoke test unless --skip-test is given.

Use onnxruntime-genai 0.20 or newer. Older builders compute llama3 RoPE scaling from
max_position_embeddings instead of rope_scaling.original_max_position_embeddings, which puts
about a third of the rotary frequencies off.

Usage:
    python export_maya1_to_genai.py --model-path maya-research/maya1 \\
        --output-dir maya1-cuda-fp16-genai --precision fp16 --execution-provider cuda

Validate against PyTorch afterwards with ../validation/validate_genai_llm.py.
"""

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path

SEARCH_DEFAULTS = {"max_length": 4096, "temperature": 0.4, "top_p": 0.9, "top_k": 50, "repetition_penalty": 1.1}
VALIDATION_DIR = Path(__file__).resolve().parent.parent / "validation"
REQUIRED_MODULES = {"numpy": "numpy", "transformers": "transformers", "torch": "torch", "onnx": "onnx",
                    "onnxruntime_genai": "onnxruntime-genai"}

# Maya1 token ids
BOS, START_OF_HUMAN, END_OF_TEXT, END_OF_HUMAN = 128000, 128259, 128009, 128260
START_OF_AI, CODE_START, CODE_END = 128261, 128257, 128258
FIRST_AUDIO_TOKEN, LAST_AUDIO_TOKEN = 128266, 156937
SNAC_TOKENS_PER_FRAME, SNAC_FRAME_SAMPLES, SNAC_RATE = 7, 2048, 24000


def missing_packages() -> list[str]:
    missing = []
    for module, package in REQUIRED_MODULES.items():
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    return missing


def check_local_checkpoint(path: Path) -> str | None:
    """Returns an error message if a local checkpoint folder lacks config.json or weights."""
    if not (path / "config.json").exists():
        return f"config.json not found in {path}"
    if not (list(path.glob("*.safetensors")) or list(path.glob("*.bin"))):
        return f"No *.safetensors or *.bin weights found in {path}"
    return None


def run_builder(model_path: str, output_dir: Path, precision: str, ep: str, cache_dir: str | None) -> None:
    cmd = [sys.executable, "-m", "onnxruntime_genai.models.builder",
           "-i" if Path(model_path).exists() else "-m", model_path,
           "-o", str(output_dir), "-p", precision, "-e", ep]
    if cache_dir:
        cmd += ["-c", cache_dir]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def patch_config(output_dir: Path) -> None:
    path = output_dir / "genai_config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["search"].update(SEARCH_DEFAULTS)
    for provider in config["model"]["decoder"]["session_options"].get("provider_options", []):
        if "cuda" in provider:
            provider["cuda"]["enable_skip_layer_norm_strict_mode"] = "1"
    path.write_text(json.dumps(config, indent=4), encoding="utf-8")
    print(f"Patched {path.name}: search {SEARCH_DEFAULTS}")

    template = output_dir / "chat_template.jinja"
    if template.exists():
        template.unlink()


def smoke_test(model_dir: Path, max_tokens: int = 1000) -> bool:
    """Generates one sentence and checks that it yields at least one complete SNAC frame."""
    import onnxruntime_genai as og

    text = "Hello! This is Maya1, the best open source voice AI model."
    description = "Young female voice with friendly tone"
    try:
        model = og.Model(str(model_dir))
        tokenizer = og.Tokenizer(model)
        # Prompt: BOS SOH BOS <description="..."> text EOT EOH SOA CODE_START.
        # tokenizer.encode() adds no BOS, so both BOS tokens are added here.
        text_ids = tokenizer.encode(f'<description="{description}"> {text}').tolist()
        prompt = [BOS, START_OF_HUMAN, BOS, *text_ids, END_OF_TEXT, END_OF_HUMAN, START_OF_AI, CODE_START]

        params = og.GeneratorParams(model)
        # max_length counts the prompt too.
        params.set_search_options(max_length=len(prompt) + max_tokens, temperature=0.4, top_p=0.9, top_k=50,
                                  repetition_penalty=1.1, random_seed=42)
        generator = og.Generator(model, params)
        generator.append_tokens(prompt)

        # GenAI stops on the EOS ids in genai_config.json without returning them, so a clean
        # stop shows up as is_done() before max_tokens.
        generated = audio = 0
        while not generator.is_done():
            generator.generate_next_token()
            token = int(generator.get_next_tokens()[0])
            if token == CODE_END:
                break
            generated += 1
            if FIRST_AUDIO_TOKEN <= token <= LAST_AUDIO_TOKEN:
                audio += 1
        del generator
    except Exception:
        traceback.print_exc()
        return False

    frames = audio // SNAC_TOKENS_PER_FRAME
    print(f"Smoke test: {generated} tokens, {audio} audio tokens, {frames} SNAC frames "
          f"(about {frames * SNAC_FRAME_SAMPLES / SNAC_RATE:.2f} s)")
    if generated >= max_tokens:
        print(f"Reached {max_tokens} tokens before the end of speech")
    return frames > 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", default="maya-research/maya1", help="Local checkpoint folder or Hugging Face repo id")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--precision", choices=["fp32", "fp16", "int4", "int8"], default="fp32",
                   help="The released variant is fp16 with --execution-provider cuda")
    p.add_argument("--execution-provider", choices=["cpu", "cuda", "dml"], default="cpu")
    p.add_argument("--cache-dir", help="Builder cache folder for downloaded and intermediate files")
    p.add_argument("--keep-fused-mlp", action="store_true", help="Keep the builder's fused gate_up MatMul")
    p.add_argument("--skip-test", action="store_true", help="Skip the generation smoke test")
    p.add_argument("--yes", action="store_true", help="Do not ask before an fp16 export for CPU")
    args = p.parse_args()

    missing = missing_packages()
    if missing:
        print(f"Missing packages: {' '.join(missing)}")
        return 1
    if Path(args.model_path).exists():
        error = check_local_checkpoint(Path(args.model_path))
        if error:
            print(error)
            return 1
    if args.precision == "fp16" and args.execution_provider == "cpu" and not args.yes:
        print("fp16 on the CPU provider can fail with shape mismatch errors. Use fp32, int4 or int8 for CPU.")
        if input("Continue anyway? (y/N): ").strip().lower() != "y":
            return 1

    output_dir = Path(args.output_dir)
    if (output_dir / "model.onnx").exists():
        print(f"{output_dir / 'model.onnx'} already exists. Choose an empty output folder.")
        return 1
    build_dir = output_dir if args.keep_fused_mlp else output_dir.with_name(output_dir.name + "-fused")
    run_builder(args.model_path, build_dir, args.precision, args.execution_provider, args.cache_dir)
    if not args.keep_fused_mlp:
        sys.path.insert(0, str(VALIDATION_DIR))
        from unfuse_gate_up import unfuse
        print(f"Split {unfuse(build_dir, output_dir)} fused gate_up projections")
        for f in build_dir.iterdir():
            f.unlink()
        build_dir.rmdir()
    patch_config(output_dir)
    if not args.skip_test and not smoke_test(output_dir):
        print("The smoke test failed. Check the export with ../validation/validate_genai_llm.py.")
        return 1
    print(f"Done: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
