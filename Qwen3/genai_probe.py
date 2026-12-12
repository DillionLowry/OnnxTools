"""Makes a genai_config.json for the talker of a Qwen3-TTS export and checks whether
onnxruntime-genai can run it.

The config comes from the ONNX Runtime GenAI Model Builder (onnxruntime_genai.models.builder)
with config_only=true, which writes the config without building a model, and exclude_embeds=true,
which gives the decoder an inputs_embeds input like talker.onnx. The builder reads a Hugging Face
config, and has no Qwen3-TTS architecture, so it is given a Qwen3ForCausalLM config made from the
talker settings. The result is then fitted to talker.onnx:
  - filename talker.onnx in place of model.onnx
  - seqlens_k and total_sequence_length in place of attention_mask
  - past_present_share_buffer from the export, since each KV buffer is both input and output
  - only the codec end token as eos_token_id, without the text tokenizer's ids

GenAI only loads graphs inside the folder of genai_config.json, so this links (or copies, across
drives) talker.onnx and its weights into a temporary folder under --work. The export folder is not
changed. It then loads the talker with onnxruntime_genai and tries one generation step. Each step
prints whether it worked and the error if not. --output also keeps the builder's config and the
fitted config.

    python genai_probe.py exports/Qwen3-TTS-12Hz-0.6B-Base-ONNX/cpu_fp32
    python genai_probe.py path/to/cuda_fp16 --provider cuda --work scratch --output scratch/genai
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import onnxruntime_genai as og
from qwen3_config import (GRAPH_FILES, PAST_KEY_NAMES, PAST_VALUE_NAMES, PRESENT_KEY_NAMES,
                          PRESENT_VALUE_NAMES)

TOKENIZER_FILES = ("vocab.json", "merges.txt", "tokenizer_config.json")


def causal_lm_config(export_config):
    """A Hugging Face Qwen3ForCausalLM config with the talker's settings, which the builder reads."""
    talker = export_config["talker_config"]
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": talker["hidden_size"],
        "intermediate_size": talker["intermediate_size"],
        "num_hidden_layers": talker["num_hidden_layers"],
        "num_attention_heads": talker["num_attention_heads"],
        "num_key_value_heads": talker["num_key_value_heads"],
        "head_dim": talker["head_dim"],
        "vocab_size": talker["vocab_size"],
        "max_position_embeddings": talker["max_position_embeddings"],
        "rms_norm_eps": talker["rms_norm_eps"],
        "rope_theta": talker["rope_theta"],
        "hidden_act": talker["hidden_act"],
        "tie_word_embeddings": False,
        "bos_token_id": talker["codec_bos_id"],
        "eos_token_id": talker["codec_eos_token_id"],
        "pad_token_id": talker["codec_pad_id"],
        "torch_dtype": "float32",
    }


def build_config(export, export_config, provider, folder):
    """Runs the Model Builder with config_only and exclude_embeds and returns its genai_config.json."""
    source, output = folder / "hf", folder / "builder"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(causal_lm_config(export_config), indent=2), encoding="utf-8")
    for name in TOKENIZER_FILES:
        shutil.copyfile(export / name, source / name)
    precision = "fp16" if export_config.get("precision") == "fp16" else "fp32"
    command = [sys.executable, "-m", "onnxruntime_genai.models.builder", "-i", str(source), "-o", str(output),
               "-p", precision, "-e", provider, "--extra_options", "config_only=true", "exclude_embeds=true"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"The Model Builder failed:\n{result.stdout}\n{result.stderr}")
    return json.loads((output / "genai_config.json").read_text(encoding="utf-8"))


def fit_to_talker(config, export_config):
    """The builder's config with the file name, inputs, buffer sharing and end token of talker.onnx."""
    fitted = json.loads(json.dumps(config))
    model = fitted["model"]
    decoder = model["decoder"]
    decoder["filename"] = GRAPH_FILES["talker"]
    decoder["inputs"] = {
        "inputs_embeds": "inputs_embeds",
        "past_key_names": PAST_KEY_NAMES,
        "past_value_names": PAST_VALUE_NAMES,
        "past_sequence_length": "seqlens_k",
        "total_sequence_length": "total_sequence_length",
    }
    decoder["outputs"] = {
        "logits": "logits",
        "present_key_names": PRESENT_KEY_NAMES,
        "present_value_names": PRESENT_VALUE_NAMES,
    }
    model["eos_token_id"] = export_config["talker_config"]["codec_eos_token_id"]
    for key in ("bot_token_id", "eot_token_id", "bor_token_id", "eor_token_id"):
        model.pop(key, None)  # Text tokenizer ids, outside the codec vocabulary.
    fitted["search"]["past_present_share_buffer"] = True  # talker.onnx writes in place
    return fitted


def attempt(name, action):
    try:
        result = action()
        print(f"OK    {name}")
        return result
    except Exception as error:  # Every failure is a finding, so report it and go on.
        print(f"FAIL  {name}: {type(error).__name__}: {str(error).strip().splitlines()[0]}")
        if args.verbose:
            traceback.print_exc()
        return None


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("export", type=Path, help="export variant folder with its config.json")
parser.add_argument("--provider", default="cpu", choices=["cpu", "cuda"])
parser.add_argument("--work", type=Path, default=None,
                    help="folder for the temporary model folder, ideally on the export's drive so files can be linked")
parser.add_argument("--output", type=Path, default=None,
                    help="new folder for builder_genai_config.json and genai_config.json")
parser.add_argument("--verbose", action="store_true", help="print full tracebacks")
args = parser.parse_args()

export_config = json.loads((args.export / "config.json").read_text(encoding="utf-8"))
hidden = export_config["talker_config"]["hidden_size"]
dtype = np.float16 if export_config.get("precision") == "fp16" else np.float32

with tempfile.TemporaryDirectory(dir=args.work) as temp:
    temp = Path(temp)
    built = build_config(args.export, export_config, args.provider, temp)
    fitted = fit_to_talker(built, export_config)
    print(f"onnxruntime-genai {og.__version__}, {args.export}")
    print("OK    Model Builder wrote genai_config.json (config_only, exclude_embeds)")
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "builder_genai_config.json").write_text(json.dumps(built, indent=4), encoding="utf-8")
        (args.output / "genai_config.json").write_text(json.dumps(fitted, indent=4), encoding="utf-8")
        print(f"      wrote {args.output}")

    model_folder = temp / "model"
    model_folder.mkdir()
    for source in args.export.glob(GRAPH_FILES["talker"] + "*"):
        link_or_copy(source, model_folder / source.name)
    (model_folder / "genai_config.json").write_text(json.dumps(fitted, indent=4), encoding="utf-8")

    model = attempt("load the talker as a genai decoder", lambda: og.Model(str(model_folder)))
    if model is None:
        raise SystemExit(1)
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=64)
    generator = attempt("create a generator", lambda: og.Generator(model, params))
    if generator is None:
        del model
        raise SystemExit(1)

    # The talker has no input_ids input. Its input is a sum of embeddings made outside the graph.
    embeds = np.random.default_rng(0).standard_normal((1, 8, hidden)).astype(dtype) * 0.02
    attempt("feed inputs_embeds with set_model_input",
            lambda: generator.set_model_input("inputs_embeds", embeds))
    attempt("append token ids", lambda: generator.append_tokens(np.array([[1, 2, 3]], dtype=np.int32)))
    attempt("run one step", lambda: generator.generate_next_token())
    logits = attempt("read logits", lambda: generator.get_output("logits"))
    if logits is not None:
        print(f"      logits shape {np.asarray(logits).shape}")
    del generator, model
